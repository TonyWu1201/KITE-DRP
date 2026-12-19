"""Stage 4 M0.3A: 24-fold, CPU-only evaluation of the incremental Bulk-RNA FM view."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.distill.assets import (
    META,
    Experiment,
    digest,
    load_experiment,
    publish,
    restore,
    score_matrix,
    verified_fm,
    verify_stage3_oof,
    write_arrays,
)
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.student_inputs import _fit_standardize, fit_fold_svd
from kite_drp.v2.teachers.data_bridge import FoldSplit, Stage3Assets
from kite_drp.v2.teachers.oof_cache import _check_split

# Fixed Stage 3 T-Tab view weights, CNV rank, regularization grid and sparse-drug
# fallback. Alpha selection here uses the same grouped folds for all four arms.
WEIGHTS = {
    "GE": 1.0,
    "CNV_PCA64": 0.25,
    "MUT": 0.25,
    "LIN": 0.40,
    "Hallmark": 0.35,
    "BulkFM": 0.45,
}
ARMS = {key: list(WEIGHTS)[:n] for key, n in zip("ABCD", (1, 4, 5, 6), strict=True)}
ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
N_INNER = 5
MIN_FIT = 15


def _kernels(
    assets: Stage3Assets, bulk: np.ndarray, fit: np.ndarray, query: np.ndarray
) -> dict[str, np.ndarray]:
    """Construct train/query-by-train Grams with every transform fit on fit only."""
    if len(fit) < 2 or np.intersect1d(fit, query).size:
        raise ValueError("Expected disjoint training and evaluation cells")
    if assets.hallmark_weights is None:
        raise ValueError("Hallmark weights required for C and D")
    b = assets.bundle
    rows = np.r_[fit, query]
    local = np.arange(len(fit))

    def standardized(x: np.ndarray) -> np.ndarray:
        return _fit_standardize(x, local)[0]

    def gram(x: np.ndarray, name: str) -> np.ndarray:
        block = (x * (WEIGHTS[name] / math.sqrt(x.shape[1]))).astype(np.float64)
        block -= block[: len(fit)].mean(axis=0)
        return block @ block[: len(fit)].T

    ge = standardized(b.ge[rows])
    a = gram(ge, "GE")
    pathways = standardized(ge @ assets.hallmark_weights.T)
    del ge
    cnv, _ = fit_fold_svd(standardized(b.cnv[rows]), local, 64)
    multi = a + gram(cnv, "CNV_PCA64") + gram(b.panel_mu[rows], "MUT")
    multi += gram(b.lineage_onehot[rows], "LIN")
    c = multi + gram(pathways, "Hallmark")
    d = c + gram(standardized(bulk[rows]), "BulkFM")
    if not np.isfinite(d).all():
        raise ValueError("Non-finite Ridge Gram matrix")
    return {"A": a, "B": multi, "C": c, "D": d}


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cho_solve(cho_factor(a, check_finite=False), b, check_finite=False)


def _ridge_grid(kernel: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exact masked dual Ridge for every alpha and drug.

    Share one inverse M = (K + alpha I)^-1 across drugs. For missing rows S,
    subtract M[:,S] solve(M[S,S], (M y)[S]) from M y. This zeros coefficients
    at S and exactly solves the system for observed labels. For sparse drugs
    it is cheaper to solve directly on their observed subset.
    """
    n, drugs = mask.shape
    if kernel.shape[1] != n or not np.isfinite(y[mask]).all():
        raise ValueError("Invalid kernel size or observed responses")
    counts = mask.sum(axis=0)
    observed = np.where(mask, y, 0).astype(np.float64)
    means = observed.sum(axis=0) / np.maximum(counts, 1)
    targets = np.where(mask, observed - means, 0)
    targets[:, counts < MIN_FIT] = 0
    direct = [
        (j, np.flatnonzero(mask[:, j]))
        for j in np.flatnonzero((counts >= MIN_FIT) & (counts < n / 2))
    ]
    missing = [
        (j, np.flatnonzero(~mask[:, j]))
        for j in np.flatnonzero((counts >= max(MIN_FIT, n / 2)) & (counts < n))
    ]
    train, cross = kernel[:n], kernel[n:]
    result = np.empty((len(ALPHAS), len(cross), drugs), dtype=np.float32)
    eye = np.eye(n)
    for i, alpha in enumerate(ALPHAS):
        penalized = train + alpha * eye
        inv = _solve(penalized, eye)
        dual = inv @ targets
        adjustment = np.zeros_like(dual)
        for j, idx in missing:
            adjustment[idx, j] = _solve(inv[np.ix_(idx, idx)], dual[idx, j])
        dual -= inv @ adjustment
        for j, idx in direct:
            dual[idx, j] = _solve(penalized[np.ix_(idx, idx)], targets[idx, j])
        dual[~mask] = 0
        result[i] = means + cross @ dual
    if not np.isfinite(result).all():
        raise ValueError("Non-finite Ridge response")
    return result


def _select_alphas(
    assets: Stage3Assets, bulk: np.ndarray, train: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Minimize observed inner OOF MSE per arm and drug before outer evaluation."""
    b = assets.bundle
    groups = np.asarray(assets.canonical_source_groups)[train]
    error = {key: np.zeros((len(ALPHAS), len(b.drug_ids))) for key in ARMS}
    ids = np.full(len(train), -1, dtype=np.int32)
    split = GroupKFold(n_splits=N_INNER)
    for i, (fit, held) in enumerate(split.split(train, groups=groups)):
        if np.intersect1d(groups[fit], groups[held]).size or np.any(ids[held] >= 0):
            raise ValueError("Invalid grouped inner split")
        ids[held] = i
        fit_rows, query = train[fit], train[held]
        y, mask = b.y_matrix[fit_rows], b.obs_mask[fit_rows]
        target, valid = b.y_matrix[query], b.obs_mask[query]
        for arm, kernel in _kernels(assets, bulk, fit_rows, query).items():
            predictions = _ridge_grid(kernel, y, mask)
            residual = np.where(valid, predictions.astype(np.float64) - target, 0.0)
            error[arm] += np.square(residual).sum(axis=1)
    if np.any(ids < 0) or any(not np.isfinite(e).all() for e in error.values()):
        raise ValueError("Missing inner predictions or invalid validation losses")
    return {key: values.argmin(axis=0) for key, values in error.items()}, ids


def _run_fold(
    assets: Stage3Assets, bulk: np.ndarray, fold: FoldSplit, path: Path, contract: str
) -> dict[str, Any]:
    """Publish arrays first and a checksummed completion marker last."""
    _check_split(assets, fold)
    if path.is_file():
        return restore(path, contract)
    started = perf_counter()
    b = assets.bundle
    train, test = fold.train_idx, fold.test_idx
    choices, ids = _select_alphas(assets, bulk, train)
    refs = _drug_stats(b.y_matrix, b.obs_mask, train)
    arrays = {
        "train_idx": train,
        "test_idx": test,
        "inner_fold_id": ids,
        "drug_ids": np.asarray(b.drug_ids),
        "test_cell_ids": np.asarray(b.cell_ids)[test],
        "drug_ref_mean": refs[0],
        "drug_ref_std": refs[1],
    }
    scores, hist = {}, {}
    for arm, kernel in _kernels(assets, bulk, train, test).items():
        grid = _ridge_grid(kernel, b.y_matrix[train], b.obs_mask[train])
        pred = grid[choices[arm], :, np.arange(len(b.drug_ids))].T
        arrays[f"pred_{arm}"] = pred
        arrays[f"alpha_{arm}"] = np.asarray(ALPHAS)[choices[arm]]
        hist[arm] = np.bincount(choices[arm], minlength=len(ALPHAS)).tolist()
        scores[arm] = score_matrix(b.y_matrix[test], b.obs_mask[test], pred, refs)
        if scores[arm]["per_drug_scc"] is None:
            raise ValueError(f"No evaluable drug correlation for {fold.fold_name}/{arm}")
    output = path.with_suffix(".pred.npz")
    write_arrays(output, **arrays)
    record = {
        "contract": contract,
        "protocol": fold.protocol,
        "seed": fold.seed,
        "fold": fold.fold_id,
        "fold_name": fold.fold_name,
        "n_train": len(train),
        "n_test": len(test),
        "inner_fold_counts": np.bincount(ids).tolist(),
        "alpha_counts": hist,
        "arms": scores,
        "elapsed_seconds": perf_counter() - started,
    }
    return publish(path, record, [output])


def _stats(values: list[float]) -> dict[str, float | None]:
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "sd": stdev(values) if len(values) > 1 else None,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize within-protocol fold means and paired increments, including D-C."""
    protocols = {}
    for protocol, n_folds in (("p1_lco", 15), ("p4_lto", 9)):
        subset = [r["arms"] for r in rows if r["protocol"] == protocol]
        if len(subset) != n_folds:
            raise ValueError(f"Incomplete FM ablation for {protocol}")
        metrics = [
            key
            for key, val in subset[0]["A"].items()
            if isinstance(val, (int, float)) or val is None
        ]
        arms = {
            arm: {
                key: _stats([s[arm][key] for s in subset if s[arm][key] is not None])
                for key in metrics
            }
            for arm in ARMS
        }
        summary = {"n_folds": n_folds, "arms": arms}
        for upper, lower in (("B", "A"), ("C", "B"), ("D", "C")):
            summary[f"delta_{upper}_{lower}"] = {
                key: _stats(
                    [
                        s[upper][key] - s[lower][key]
                        for s in subset
                        if s[upper][key] is not None and s[lower][key] is not None
                    ]
                )
                for key in metrics
            }
        protocols[protocol] = summary
    return protocols


def ridge_inputs(exp: Experiment) -> dict[str, str]:
    """Pin the same Ridge dependencies for the FM-only and full Stage 4 entry points."""
    required = {
        "teacher_inputs.npz",
        "teacher_pairs.parquet",
        "drug_features.npz",
        "student_inputs/panel_mutations_A.npz",
        "hallmark_pathways.npz",
        "holdout",
        "groups",
        *(f"{fold.protocol}_s{fold.seed}.json" for fold in exp.folds),
    }
    if missing := required.difference(exp.signatures):
        raise ValueError(f"Missing Ridge input signatures: {sorted(missing)}")
    return {name: exp.signatures[name] for name in sorted(required)}


def run(exp: Experiment, fm: dict[str, Any], out: Path) -> dict[str, Any]:
    spec = {
        "schema": "stage4_fm_ablation_v1",
        "commit": exp.code,
        "script_sha256": sha256_file(__file__),
        "dataset": ridge_inputs(exp),
        "bulk_fm_sha256": fm["bulk_sha"],
        "arms": ARMS,
        "weights": WEIGHTS,
        "alpha_grid": list(ALPHAS),
        "minimum_training_labels": MIN_FIT,
        "n_inner": N_INNER,
        "selection": "Per-drug MSE from training-only grouped OOF predictions",
        "label": "1 - AUC",
        "device": "cpu",
    }
    contract = digest(spec)
    paths, records = [], []
    for fold in exp.folds:
        path = out / "fm_ablation" / f"{fold.fold_name}.json"
        rows = [arr.tolist() for arr in (fold.train_idx, fold.val_idx, fold.test_idx)]
        signature = digest([contract, fold.fold_name, fold.split_sha256, rows])
        action = "resume" if path.is_file() else "fit"
        print(f"[M0.3A] {fold.fold_name} {action}", flush=True)
        record = _run_fold(exp.assets, fm["bulk"], fold, path, signature)
        paths.append(path)
        records.append(record)
    if len(records) != 24 or len({row["fold_name"] for row in records}) != 24:
        raise ValueError("Expected 24 distinct folds")
    summary = {
        "contract": contract,
        "spec": spec,
        "n_folds": len(records),
        "n_configurations": len(records) * len(ARMS),
        "protocols": _summarize(records),
        "folds": records,
    }
    return publish(out / "fm_ablation_ridge.json", summary, paths)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--v2-data-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=META)
    parser.add_argument("--fm-dir", type=Path, default=Path("experiments/v2/stage3/fm"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/v2/stage3"))
    parser.add_argument("--oof-dir", type=Path, help="Optional locked Stage 3 preflight only")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.oof_dir is not None:
        verify_stage3_oof(args.oof_dir)
    exp = load_experiment(args.data_dir, args.v2_data_dir, args.splits_dir, fm_only=True)
    fm = verified_fm(args.fm_dir, exp.assets, bulk_only=True)
    with threadpool_limits(limits=args.threads, user_api="blas"):
        result = run(exp, fm, args.out_dir)
    for protocol, info in result["protocols"].items():
        print(f"{protocol} D-C per-drug SCC: {info['delta_D_C']['per_drug_scc']}")


if __name__ == "__main__":
    main()
