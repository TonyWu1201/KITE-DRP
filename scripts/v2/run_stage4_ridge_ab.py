"""Local CPU A/B-only Stage 4 Ridge evidence. Cannot satisfy the four-arm FM ablation."""

from __future__ import annotations

import argparse
import hashlib
import math
import platform
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from scripts.v2 import run_stage3_fm_ablation as fm
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from kite_drp.v2.contracts import assert_holdout_untouched, sha256_file, sha256_strings
from kite_drp.v2.distill.assets import (
    INPUT_FILES,
    META,
    ROOT,
    digest,
    publish,
    restore,
    score_matrix,
    write_arrays,
)
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.student_inputs import (
    V2DatasetBundle,
    _fit_standardize,
    fit_fold_svd,
    load_v2_bundle,
)
from kite_drp.v2.teachers.data_bridge import (
    FoldSplit,
    _canonical_groups,
    _load_lock,
    load_all_stage3_folds,
)
from kite_drp.v2.teachers.oof_cache import _check_split

BASE = "9fba74fc79e67c188a83bb63d929d0ad51097e33"
OUT = ROOT / ".cache/stage4-ab"
SUMMARY = "fm_ablation_ridge_ab_partial.json"
ARMS = {k: fm.ARMS[k] for k in ("A", "B")}
# SHA-256 of the six LF-normalized Git blobs at BASE.
MIRRORS = {
    "external_holdout_lock.json": (
        "d1363dc5bbe46755efa46832ed403f5655356a967e86876a33f4296b519b33c8"
    ),
    "gdsc2_canonical_groups.json": (
        "33a7f773d057acf825346c82f866533af27e3b67ab101c9f100c35b5f9520daf"
    ),
    "p1_lco_s0.json": "a3c23ed9c55709567396d238cdedaf04d32903090cadd2e5da2aa62229fb7da7",
    "p1_lco_s1.json": "8b5ada524a0f564f621aa14ba64d2059b9c099ad6da4234a6d82b408d76cedcc",
    "p1_lco_s2.json": "a1b2ade2d8bc022fd2af75095e273e3b46e70ccd961ed5e35bd67c354f8bb571",
    "p4_lto_s0.json": "4b35bfd4143455e799c11170ea737963735cb47747dacfcb6dccf97261e2c271",
}


@dataclass(frozen=True)
class RidgeInputs:
    bundle: V2DatasetBundle
    canonical_source_groups: list[str]
    holdout_lock: dict


def _check(path: Path, expected: str, *, normalize: bool = False) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlink outside the frozen input contract: {path.name}")
    checksum = (
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if normalize
        else sha256_file(path)
    )
    if checksum != expected:
        raise ValueError(f"Input SHA-256 mismatch: {path.name}")


def load_inputs() -> tuple[RidgeInputs, list[FoldSplit]]:
    """Read the five pinned data files plus exactly six tracked, pinned metadata mirrors."""
    data = ROOT / "data/processed"
    stage3 = META.parent / "stage3_meta"
    groups_file = "gdsc2_canonical_groups.json"
    for name, sha in INPUT_FILES.items():
        _check(data / name, sha)
    for name, sha in MIRRORS.items():
        _check((stage3 if name == groups_file else META) / name, sha, normalize=True)
    lock = _load_lock(META / "external_holdout_lock.json")
    b = load_v2_bundle(data)
    if (len(b.cell_ids), len(b.drug_ids), int(b.obs_mask.sum())) != (715, 286, 176217):
        raise ValueError("Development cohort mismatch")
    groups = _canonical_groups(stage3 / groups_file, b)
    if len(lock["holdout_cell_ids"]) != 229 or (
        "gdsc2_source_groups_hash" in lock
        and sha256_strings(groups) != lock["gdsc2_source_groups_hash"]
    ):
        raise ValueError("External lock mismatch")
    assert_holdout_untouched(b.cell_ids, groups, lock)
    assets = RidgeInputs(replace(b, cell_source_groups=groups), groups, lock)
    folds = load_all_stage3_folds(META, assets.bundle)
    expected = {f"p1_lco_s{s}_f{i}" for s in range(3) for i in range(5)}
    expected.update(f"p4_lto_s0_f{i}" for i in range(9))
    if len(folds) != 24 or {f.fold_name for f in folds} != expected:
        raise ValueError("Expected all 15 LCO and 9 LTO folds")
    for fold in folds:
        _check_split(assets, fold)
    return assets, folds


def _kernels(assets: RidgeInputs, fit: np.ndarray, query: np.ndarray) -> dict[str, np.ndarray]:
    """First two Gram matrices of fm._kernels, without loading either additional view."""
    if len(fit) < 2 or np.intersect1d(fit, query).size:
        raise ValueError("Expected disjoint training and evaluation cells")
    b = assets.bundle
    rows = np.r_[fit, query]
    local = np.arange(len(fit))

    def gram(x: np.ndarray, name: str) -> np.ndarray:
        block = (x * (fm.WEIGHTS[name] / math.sqrt(x.shape[1]))).astype(np.float64)
        block -= block[: len(fit)].mean(axis=0)
        return block @ block[: len(fit)].T

    a = gram(_fit_standardize(b.ge[rows], local)[0], "GE")
    cnv, _ = fit_fold_svd(_fit_standardize(b.cnv[rows], local)[0], local, 64)
    multi = a + gram(cnv, "CNV_PCA64") + gram(b.panel_mu[rows], "MUT")
    multi += gram(b.lineage_onehot[rows], "LIN")
    if not np.isfinite(multi).all():
        raise ValueError("Non-finite Ridge Gram matrix")
    return {"A": a, "B": multi}


def _select_alphas(assets: RidgeInputs, train: np.ndarray) -> tuple[dict, np.ndarray]:
    """Identical grouped OOF MSE selection for A and B as in fm._select_alphas."""
    b = assets.bundle
    groups = np.asarray(assets.canonical_source_groups)[train]
    error = {k: np.zeros((len(fm.ALPHAS), len(b.drug_ids))) for k in ARMS}
    ids = np.full(len(train), -1, dtype=np.int32)
    split = GroupKFold(n_splits=fm.N_INNER)
    for i, (fit, held) in enumerate(split.split(train, groups=groups)):
        if np.intersect1d(groups[fit], groups[held]).size or np.any(ids[held] >= 0):
            raise ValueError("Invalid grouped inner split")
        ids[held] = i
        fit_rows, query = train[fit], train[held]
        y, mask = b.y_matrix[fit_rows], b.obs_mask[fit_rows]
        target, valid = b.y_matrix[query], b.obs_mask[query]
        for arm, kernel in _kernels(assets, fit_rows, query).items():
            predictions = fm._ridge_grid(kernel, y, mask)
            residual = np.where(valid, predictions.astype(np.float64) - target, 0.0)
            error[arm] += np.square(residual).sum(axis=1)
    if np.any(ids < 0) or any(not np.isfinite(e).all() for e in error.values()):
        raise ValueError("Missing inner predictions or invalid validation losses")
    return {key: values.argmin(axis=0) for key, values in error.items()}, ids


def _fold(assets: RidgeInputs, f: FoldSplit, path: Path, contract: str) -> dict:
    _check_split(assets, f)
    if path.is_file():
        return restore(path, contract)
    started = perf_counter()
    b, train, test = assets.bundle, f.train_idx, f.test_idx
    choices, ids = _select_alphas(assets, train)
    refs = _drug_stats(b.y_matrix, b.obs_mask, train)
    arrays = {"inner_fold_id": ids}
    scores, hist = {}, {}
    for arm, kernel in _kernels(assets, train, test).items():
        grid = fm._ridge_grid(kernel, b.y_matrix[train], b.obs_mask[train])
        pred = grid[choices[arm], :, np.arange(len(b.drug_ids))].T
        arrays[f"pred_{arm}"] = pred
        arrays[f"alpha_{arm}"] = np.asarray(fm.ALPHAS)[choices[arm]]
        hist[arm] = np.bincount(choices[arm], minlength=len(fm.ALPHAS)).tolist()
        scores[arm] = score_matrix(b.y_matrix[test], b.obs_mask[test], pred, refs)
        if scores[arm]["per_drug_scc"] is None:
            raise ValueError(f"No evaluable drug correlation for {f.fold_name}/{arm}")
    output = path.with_suffix(".pred.npz")
    write_arrays(output, **arrays)
    return publish(
        path,
        {
            "contract": contract,
            "fold_name": f.fold_name,
            "fold": f.fold_id,
            "protocol": f.protocol,
            "seed": f.seed,
            "n_train": len(train),
            "n_test": len(test),
            "n_val": len(f.val_idx),
            "inner_fold_counts": np.bincount(ids).tolist(),
            "alpha_counts": hist,
            "arms": scores,
            "elapsed_seconds": perf_counter() - started,
            "finished_utc": datetime.now(UTC).isoformat(),
        },
        [output],
    )


def _summarize(records: list[dict]) -> dict:
    result = {}
    for protocol, count in (("p1_lco", 15), ("p4_lto", 9)):
        rows = [r["arms"] for r in records if r["protocol"] == protocol]
        if len(rows) != count or any(set(r) != set(ARMS) for r in rows):
            raise ValueError(f"Incomplete A/B results for {protocol}")
        keys = [k for k, v in rows[0]["A"].items() if isinstance(v, (int, float)) or v is None]
        result[protocol] = {
            "n_folds": count,
            "arms": {
                arm: {
                    k: fm._stats([r[arm][k] for r in rows if r[arm][k] is not None]) for k in keys
                }
                for arm in ARMS
            },
            "delta_B_A": {
                k: fm._stats(
                    [
                        r["B"][k] - r["A"][k]
                        for r in rows
                        if r["A"][k] is not None and r["B"][k] is not None
                    ]
                )
                for k in keys
            },
        }
    return result


def run(assets: RidgeInputs, folds: list[FoldSplit], out: Path, threads: int) -> dict:
    provenance = {
        "schema": "stage4_ridge_ab_partial_v1",
        "reference_commit": BASE,
        "script_sha256": sha256_file(__file__),
        "four_arm_script_sha256": sha256_file(fm.__file__),
        "input_sha256": INPUT_FILES,
        "mirror_sha256_lf": MIRRORS,
        "canonical_group_sha256": digest(assets.canonical_source_groups),
        "n_external_locked": len(assets.holdout_lock["holdout_cell_ids"]),
        "n_cells": len(assets.bundle.cell_ids),
        "n_drugs": len(assets.bundle.drug_ids),
        "n_observations": int(assets.bundle.obs_mask.sum()),
        "arms": ARMS,
        "weights": {k: fm.WEIGHTS[k] for k in ARMS["B"]},
        "alpha_grid": list(fm.ALPHAS),
        "minimum_training_labels": fm.MIN_FIT,
        "n_inner": fm.N_INNER,
        "selection": "Training-only GroupKFold per-drug OOF MSE",
        "label": "1 - AUC",
        "device": "cpu",
        "blas_threads": threads,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    key = digest(provenance)
    records = []
    for f in folds:
        marker = out / "folds" / f"{f.fold_name}.json"
        action = "resume" if marker.is_file() else "fit"
        rows = [a.tolist() for a in (f.train_idx, f.val_idx, f.test_idx)]
        signature = digest([key, f.fold_name, f.split_sha256, rows])
        record = _fold(assets, f, marker, signature)
        if record["fold_name"] != f.fold_name:
            raise ValueError("Incorrect resumed fold")
        records.append(record)
        print(
            f"[A/B only] {len(records)}/24 {f.fold_name} {action} {record['elapsed_seconds']:.2f}s",
            flush=True,
        )
    if len(records) != 24 or len({r["fold_name"] for r in records}) != 24:
        raise ValueError("Expected 24 distinct A/B folds")
    summary = {
        "partial": True,
        "fm_ablation_complete": False,
        "blocked_arms": ["C", "D"],
        "scope": "CPU A/B only. No Hallmark, BulkFM or D-C estimate.",
        "n_folds": len(records),
        "n_configurations": len(records) * len(ARMS),
        "contract": key,
        "provenance": provenance,
        "protocols": _summarize(records),
        "fold_compute_seconds": sum(r["elapsed_seconds"] for r in records),
        "folds": records,
    }
    # Standalone anonymized digest. Raw predictions remain in the private fold cache.
    return publish(out / SUMMARY, summary, [])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if OUT.resolve() != OUT:
        raise ValueError("Use only the isolated A/B cache directory")
    start = perf_counter()
    print(f"[A/B only] start={datetime.now(UTC).isoformat()}", flush=True)
    assets, folds = load_inputs()
    print("[A/B only] verified 5 inputs, 6 mirrors, 229 external lock, 24 folds", flush=True)
    with threadpool_limits(limits=args.threads, user_api="blas"):
        summary = run(assets, folds, OUT, args.threads)
    for name, result in summary["protocols"].items():
        print(
            name,
            {arm: result["arms"][arm]["per_drug_scc"] for arm in ARMS},
            result["delta_B_A"]["per_drug_scc"],
        )
    print(
        f"[A/B only] end={datetime.now(UTC).isoformat()} wall={perf_counter() - start:.2f}s "
        f"sha256={sha256_file(OUT / SUMMARY)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
