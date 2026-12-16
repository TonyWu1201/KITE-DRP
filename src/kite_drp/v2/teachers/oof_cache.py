"""Grouped inner OOF teachers, training-only stacking and Stage 4 cache export."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from itertools import chain, combinations
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from kite_drp.v2.contracts import (
    RunContract,
    assert_disjoint_sets,
    assert_holdout_untouched,
    sha256_file,
    sha256_strings,
    verify_contract_match,
)
from kite_drp.v2.metrics import evaluate_predictions
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.student_inputs import _fit_standardize
from kite_drp.v2.teachers import atomic_output, write_summary
from kite_drp.v2.teachers.data_bridge import (
    FoldSplit,
    Stage3Assets,
    filter_cross_screen_for_train_groups,
)
from kite_drp.v2.teachers.t_fm_priv import (
    NeuralTeacherConfig,
    ScreenData,
    TeacherMode,
    fit_predict_neural_fm_teacher,
)
from kite_drp.v2.teachers.t_tab import (
    _tabular_features,
    build_inner_fold_views,
    fit_predict_multiview_ridge,
    fit_predict_per_drug_catboost,
    fit_predict_per_drug_elasticnet,
    fit_predict_per_drug_lgbm,
)

type Arrays = dict[str, np.ndarray]


@dataclass(frozen=True)
class OOFRunConfig:
    n_inner_folds: int = 5
    neural_mode: TeacherMode = "t_priv_full"
    include_catboost: bool = False
    gbdt_backend: str = "auto"
    gbdt_max_bin: int = 63
    gbdt_n_jobs: int = -1
    gbdt_prefer: str = "threads"
    neural_config: NeuralTeacherConfig = field(default_factory=NeuralTeacherConfig)
    device: str = "auto"
    seed_base: int = 42


def align_latent_procrustes(
    ref_drug: np.ndarray, cur_drug: np.ndarray, cur_cells: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit the orthogonal map on drug anchors alone, allowing reflections."""
    if cur_drug.ndim != 2 or ref_drug.shape != cur_drug.shape:
        raise ValueError("Drug lookup shapes must match")
    u, _, vt = np.linalg.svd(cur_drug.astype(np.float64).T @ ref_drug)
    rotation = u @ vt
    return cur_drug @ rotation, [cell @ rotation for cell in cur_cells]


def fit_simplex_stacking_weights(
    oof_preds: list[np.ndarray],
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    drug_stds: np.ndarray,
    l2_reg: float = 1e-4,
) -> np.ndarray:
    """Solve the masked, drug-scaled quadratic on the probability simplex."""
    if not oof_preds or not m_tr.any() or m_tr.shape != y_tr.shape or l2_reg < 0:
        raise ValueError("Need OOF predictions, observed training pairs and nonnegative L2")
    rows, cols = np.nonzero(m_tr)
    scale = drug_stds[cols].astype(np.float64)
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Invalid training drug standard deviation")
    # sum(w)=1 makes the weighted residual a linear combination of pillar errors.
    residual = np.column_stack([pred[rows, cols] for pred in oof_preds]).astype(np.float64)
    residual -= y_tr[rows, cols, None]
    residual /= scale[:, None]
    if not np.isfinite(residual).all():
        raise ValueError("Non-finite observed OOF residual")
    gram = residual.T @ residual / len(rows)
    count = len(oof_preds)
    uniform = np.full(count, 1.0 / count)

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        delta = w - uniform
        return float(w @ gram @ w + l2_reg * (delta @ delta)), 2 * (gram @ w + l2_reg * delta)

    result = minimize(
        objective,
        uniform,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise ValueError(f"Simplex optimization failed: {result.message}")
    weights = np.maximum(result.x, 0)
    return weights / weights.sum()


def _parts(fold: FoldSplit) -> Arrays:
    return {"train": fold.train_idx, "val": fold.val_idx, "test": fold.test_idx}


def _check_split(assets: Stage3Assets, fold: FoldSplit) -> None:
    cells = np.asarray(assets.bundle.cell_ids)
    groups = np.asarray(assets.canonical_source_groups)
    if groups.shape != cells.shape or any(not group for group in assets.canonical_source_groups):
        raise ValueError("Missing canonical source groups")
    parts = _parts(fold)
    for name, idx in parts.items():
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or not len(idx)
            or np.any((idx < 0) | (idx >= len(cells)))
            or len(np.unique(idx)) != len(idx)
        ):
            raise ValueError(f"Invalid or duplicate {name} indices")
    for a, b in combinations(parts, 2):
        for axis in (cells, groups):
            assert_disjoint_sets(a, axis[parts[a]], b, axis[parts[b]])
    assert_holdout_untouched(cells[fold.train_idx], groups[fold.train_idx], assets.holdout_lock)


def make_fold_contract(
    assets: Stage3Assets,
    fold: FoldSplit,
    drug_fm_sha256: str,
    bulk_fm_sha256: str,
    config: OOFRunConfig,
) -> RunContract:
    """Bind both set membership and row order, including the auxiliary inputs."""
    b = assets.bundle
    cells = np.asarray(b.cell_ids)
    spec = {
        "drug_fm_sha256": drug_fm_sha256,
        "bulk_fm_sha256": bulk_fm_sha256,
        "config": asdict(config),
        "split_sha256": fold.split_sha256,
        "indices": {name: idx.tolist() for name, idx in _parts(fold).items()},
        "cell_ids": b.cell_ids,
        "groups": assets.canonical_source_groups,
        "drug_ids": b.drug_ids,
        "hallmark_names": assets.hallmark_names,
        "crispr_genes": assets.crispr_genes,
    }
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    for arr in (
        b.y_matrix,
        b.obs_mask,
        b.ge,
        b.cnv,
        b.panel_mu,
        b.panel_cna,
        b.mut_burden,
        b.lineage_onehot,
        b.drug_targets,
        assets.hallmark_weights,
        assets.crispr_scores,
        assets.crispr_mask,
    ):
        if arr is None:
            digest.update(b"absent")
        else:
            digest.update(str((arr.shape, arr.dtype)).encode())
            digest.update(np.ascontiguousarray(arr))
    for df in (assets.ctrp_augment, assets.prism_augment):
        digest.update(b"absent" if df is None else pd.util.hash_pandas_object(df).values)
    return RunContract(
        protocol=fold.protocol,
        seed=fold.seed,
        fold=fold.fold_id,
        label_column="y_auc",
        train_cells_hash=sha256_strings(cells[fold.train_idx]),
        val_cells_hash=sha256_strings(cells[fold.val_idx]),
        test_cells_hash=sha256_strings(cells[fold.test_idx]),
        drug_ids_hash=sha256_strings(b.drug_ids),
        feature_spec_hash=digest.hexdigest(),
        external_holdout_hash=assets.holdout_lock.get("holdout_source_groups_hash", ""),
    )


def _training_screens(assets: Stage3Assets, train: np.ndarray) -> ScreenData:
    b = assets.bundle
    groups = np.asarray(assets.canonical_source_groups)[train]
    cells = {b.cell_ids[i]: int(i) for i in train}
    drugs = {name: i for i, name in enumerate(b.drug_ids)}
    screens = {}
    for name, df in (("ctrpv2", assets.ctrp_augment), ("prism", assets.prism_augment)):
        if df is not None:
            (rows, cols, labels), _ = filter_cross_screen_for_train_groups(
                df, groups, assets.holdout_lock, cells, drugs
            )
            # Pandas may return read-only views, incompatible with torch.as_tensor.
            screens[name] = (rows.copy(), cols.copy(), labels.copy())
    return screens


def _tab_predictions(
    assets: Stage3Assets,
    views: Arrays,
    train: np.ndarray,
    evaluate: np.ndarray,
    config: OOFRunConfig,
    seed: int,
) -> tuple[Arrays, str]:
    b = assets.bundle
    labels = (b.y_matrix, b.obs_mask, train)
    targets = views["target_drug_feats"]
    parallel: dict[str, Any] = {"n_jobs": config.gbdt_n_jobs, "prefer": config.gbdt_prefer}
    ridge = fit_predict_multiview_ridge(views, *labels, evaluate)
    trees, backend = fit_predict_per_drug_lgbm(
        views,
        targets,
        *labels,
        evaluate,
        seed=seed,
        backend=config.gbdt_backend,
        max_bin=config.gbdt_max_bin,
        **parallel,
    )
    # Disable M2's evaluation-set variance guard via _per_drug's None sentinel.
    # One ElasticNet fit supplies both in-sample and all held-out predictions.
    raw, _ = fit_predict_per_drug_elasticnet(
        views,
        targets,
        *labels,
        np.r_[train, evaluate],
        ridge_fallback_alpha=None,  # type: ignore[arg-type]
        **parallel,
    )
    elastic = raw[len(train) :]
    base = _tabular_features(views, trees=False)
    for d in range(elastic.shape[1]):
        valid = b.obs_mask[train, d]
        rows = train[valid]
        y = b.y_matrix[rows, d]
        if len(y) < 2 or np.ptp(y) == 0:
            continue
        if np.std(raw[: len(train), d][valid], dtype=np.float64) < 1e-7:
            x = np.column_stack((base, targets[:, d]))
            elastic[:, d] = Ridge(alpha=30.0).fit(x[rows], y).predict(x[evaluate])
    preds = {
        "T_Tab_MultiViewRidge": ridge,
        "T_Tab_PerDrugLGBM": trees,
        "T_Tab_PerDrugElasticNet": elastic,
    }
    if config.include_catboost:
        preds["T_Tab_PerDrugCatBoost"] = fit_predict_per_drug_catboost(
            views, targets, *labels, evaluate, seed=seed, **parallel
        )
    return preds, backend


def _run_inner_folds(
    assets: Stage3Assets,
    fold: FoldSplit,
    drug_fused: np.ndarray,
    bulk: np.ndarray,
    config: OOFRunConfig,
    tab: dict[str, Any],
) -> tuple[Arrays, Arrays, list[int]]:
    """Accumulate predictions on the global cell axis, then slice in split order."""
    b = assets.bundle
    train = fold.train_idx
    groups = np.asarray(assets.canonical_source_groups)
    splitter = GroupKFold(n_splits=config.n_inner_folds)
    coverage = np.zeros(len(train), dtype=np.int32)
    reuse_tab = "predictions" in tab
    buffers: Arrays = {}
    best_epochs = []
    lookups = []
    for i, (fit, held) in enumerate(splitter.split(train, groups=groups[train])):
        in_tr, oof = train[fit], train[held]
        seed = config.seed_base + 1000 * fold.seed + 10 * fold.fold_id + i
        parts = [oof, fold.val_idx, fold.test_idx]
        evaluate = np.concatenate(parts)
        # OOF targets cannot choose their own checkpoint. Reserve 10% of the
        # remaining groups for early stopping, separate from all prediction rows.
        stop_split = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
        fit_rel, stop_rel = next(stop_split.split(in_tr, groups=groups[in_tr]))
        nn_train, stop = in_tr[fit_rel], in_tr[stop_rel]
        outputs: Arrays = {}
        if not reuse_tab:
            views = build_inner_fold_views(assets, bulk, in_tr, evaluate, seed=seed)
            outputs, tab["backend"] = _tab_predictions(assets, views, in_tr, evaluate, config, seed)
            del views
        views = build_inner_fold_views(assets, bulk, nn_train, np.r_[stop, evaluate], seed=seed)
        result = fit_predict_neural_fm_teacher(
            views,
            drug_fused,
            b.y_matrix,
            b.obs_mask,
            nn_train,
            stop,
            parts,
            cross_screen_data=(
                _training_screens(assets, nn_train) if config.neural_mode != "t_fm" else None
            ),
            crispr_scores=assets.crispr_scores if config.neural_mode == "t_priv_full" else None,
            crispr_mask=assets.crispr_mask if config.neural_mode == "t_priv_full" else None,
            mode=config.neural_mode,
            config=config.neural_config,
            device=config.device,
            seed=seed,
        )
        del views
        best_epochs.append(result["best_epoch"])
        drug, cells = result["drug_lookup"], result["eval_latent"]
        if i:
            drug, cells = align_latent_procrustes(lookups[0], drug, cells)
        lookups.append(drug)
        outputs["cell_latent"] = np.concatenate(cells)
        outputs["neural_var"] = np.square(np.concatenate(result["eval_std"]))
        outputs["neural"] = np.concatenate(result["eval_mu"])
        for key, values in outputs.items():
            if key not in buffers:
                buffers[key] = np.zeros((len(b.cell_ids), values.shape[1]), dtype=np.float64)
            buffers[key][evaluate] += values
        np.add.at(coverage, held, 1)

    external = np.r_[fold.val_idx, fold.test_idx]
    for key, values in buffers.items():
        values[external] /= config.n_inner_folds
        buffers[key] = values.astype(np.float32)
    extra = {
        "oof_coverage": coverage,
        "drug_lookup_table": np.mean(lookups, axis=0, dtype=np.float64).astype(np.float32),
        "cell_latent": buffers.pop("cell_latent"),
        "neural_var": buffers.pop("neural_var"),
    }
    neural = buffers.pop("neural")
    if not reuse_tab:
        tab["predictions"] = buffers
    pillars = {**tab["predictions"], f"T_Neural_{config.neural_mode}": neural}
    return pillars, extra, best_epochs


def _biological_targets(assets: Stage3Assets, fold: FoldSplit) -> Arrays:
    """Fit Hallmark activity and per-gene CRISPR scaling on outer train only."""
    train = fold.train_idx
    empty = np.empty((len(assets.bundle.cell_ids), 0), dtype=np.float32)
    hallmark = crispr = empty
    mask = empty.astype(bool)
    if assets.hallmark_weights is not None:
        ge = _fit_standardize(assets.bundle.ge, train)[0]
        hallmark = _fit_standardize(ge @ assets.hallmark_weights.T, train)[0]
    scores = assets.crispr_scores
    if scores is not None:
        if assets.crispr_mask is None:
            raise ValueError("Missing CRISPR observation mask")
        observed = assets.crispr_mask
        if observed.ndim == 1:
            observed = observed[:, None]
        mask = observed & np.isfinite(scores)
        # Exclude missing entries from both moments. A gene with fewer than two
        # observations or no training variation has no usable standardized target.
        valid = mask[train]
        count = valid.sum(axis=0)
        mean = np.where(valid, scores[train], 0).sum(0, dtype=np.float64) / count.clip(1)
        centered = np.where(mask, scores - mean, 0)
        sd = np.sqrt((centered[train] ** 2).sum(0) / (count - 1).clip(1))
        mask &= sd > 1e-6
        crispr = np.divide(centered, sd, out=np.zeros_like(centered), where=mask).astype(np.float32)
    return {
        f"{name}_{part}": values[idx]
        for name, values in (("hallmark", hallmark), ("crispr", crispr), ("crispr_mask", mask))
        for part, idx in _parts(fold).items()
    }


def _assemble_payload(
    assets: Stage3Assets, fold: FoldSplit, pillars: Arrays, extra: Arrays
) -> Arrays:
    b = assets.bundle
    train = fold.train_idx
    preds = np.stack(list(pillars.values()))
    means, stds = _drug_stats(b.y_matrix, b.obs_mask, train)
    weights = fit_simplex_stacking_weights(
        [pred[train] for pred in preds], b.y_matrix[train], b.obs_mask[train], stds
    )
    mu = np.average(preds, axis=0, weights=weights)
    spread = np.average((preds - mu) ** 2, axis=0, weights=weights)
    std = np.sqrt(spread + extra["neural_var"])
    payload = {
        "pillar_names": np.asarray(list(pillars)),
        "pillar_weights": weights,
        "drug_ids": np.asarray(b.drug_ids),
        "drug_ref_mean": means,
        "drug_ref_std": stds,
        "drug_lookup_table": extra["drug_lookup_table"],
        "oof_coverage": extra["oof_coverage"],
        **_biological_targets(assets, fold),
    }
    for part, idx in _parts(fold).items():
        prefix = "oof" if part == "train" else part
        payload[f"{part}_idx"] = idx
        payload[f"{part}_cell_ids"] = np.asarray(b.cell_ids)[idx]
        payload[f"{prefix}_pred_super"] = mu[idx].astype(np.float32)
        payload[f"{prefix}_std_super"] = std[idx].astype(np.float32)
        payload[f"{prefix}_cell_latent"] = extra["cell_latent"][idx]
    return payload


def _evaluate(
    assets: Stage3Assets,
    idx: np.ndarray,
    pred: np.ndarray,
    std: np.ndarray,
    refs: dict[str, float],
) -> dict[str, Any]:
    """Evaluate observed pairs. y_std_col also invokes regression_calibration_metrics."""
    b = assets.bundle
    rows, cols = np.nonzero(b.obs_mask[idx])
    frame = pd.DataFrame(
        {
            "cell_line_uid": np.asarray(b.cell_ids)[idx[rows]],
            "compound_uid": np.asarray(b.drug_ids)[cols],
            "y_true": b.y_matrix[idx[rows], cols],
            "y_pred": pred[rows, cols],
            "y_std": std[rows, cols],
        }
    )
    metrics = evaluate_predictions(
        frame,
        drug_ref_mean=refs,
        y_std_col="y_std",
        min_cells_per_drug=10 if len(idx) >= 10 else 2,
        min_drugs_per_cell=10 if len(b.drug_ids) >= 10 else 2,
    )
    metrics.update(metrics.pop("calibration"))
    return {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in metrics.items()
        if not key.endswith("_detail")
    }


def _evaluate_fold(
    assets: Stage3Assets, fold: FoldSplit, payload: Arrays, pillars: Arrays, extra: Arrays
) -> dict[str, Any]:
    b = assets.bundle
    train, val, test = fold.train_idx, fold.val_idx, fold.test_idx
    refs = dict(zip(b.drug_ids, payload["drug_ref_mean"].tolist(), strict=True))
    neural_std = np.sqrt(extra["neural_var"])
    metrics = {}
    for name, pred in pillars.items():
        if name.startswith("T_Neural_"):
            std = neural_std[test]
        else:
            # Deterministic pillars have no variance head. Use per-drug OOF RMSE
            # estimated from observed outer-train responses for calibration only.
            mask = b.obs_mask[train]
            error = np.where(mask, pred[train] - b.y_matrix[train], 0.0)
            rmse = np.sqrt(np.square(error).sum(0) / mask.sum(0).clip(1))
            scale = np.where(mask.any(0), rmse, payload["drug_ref_std"])
            std = np.broadcast_to(np.maximum(scale, 1e-6), (len(test), len(scale)))
        metrics[name] = _evaluate(assets, test, pred[test], std, refs)

    def evaluate_super(part: str, idx: np.ndarray) -> dict[str, Any]:
        return _evaluate(
            assets, idx, payload[f"{part}_pred_super"], payload[f"{part}_std_super"], refs
        )

    neural = next(pred for name, pred in pillars.items() if name.startswith("T_Neural_"))
    return {
        "super_test_metrics": evaluate_super("test", test),
        "pillar_test_metrics": metrics,
        "super_val_metrics": evaluate_super("val", val),
        "neural_val_metrics": _evaluate(assets, val, neural[val], neural_std[val], refs),
    }


def audit_oof_cache_payload(
    assets: Stage3Assets, fold: FoldSplit, payload: Arrays, pillars: Arrays, extra: Arrays
) -> dict[str, Any]:
    """Fail closed on any of six checks before publishing either artifact."""
    _check_split(assets, fold)
    for name, values in chain(payload.items(), pillars.items(), extra.items()):
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in {name}")
        if name.endswith("_std_super") and (values <= 0).any():
            raise ValueError(f"Non-positive uncertainty in {name}")
    weights = payload["pillar_weights"]
    if weights.shape != (len(pillars),) or (weights < 0).any() or abs(weights.sum() - 1) > 1e-5:
        raise ValueError("Invalid simplex weights")
    coverage = payload["oof_coverage"]
    if coverage.shape != fold.train_idx.shape or not np.all(coverage == 1):
        raise ValueError("Expected exactly one OOF prediction per training cell")
    b = assets.bundle
    expected = _drug_stats(b.y_matrix, b.obs_mask, fold.train_idx)[0]
    if not np.array_equal(payload["drug_ref_mean"], expected):
        raise ValueError("Drug reference must come from the training fold")
    metrics = _evaluate_fold(assets, fold, payload, pillars, extra)
    for row in (metrics["super_test_metrics"], *metrics["pillar_test_metrics"].values()):
        if row["centered_ref_source"] != "train_fold" or "gaussian_nll" not in row:
            raise ValueError("Test evaluation lacks training reference or calibration")
    return {
        "leakage_audit_passed": True,
        "leakage_audit": {
            "disjoint_cells_and_groups": True,
            "external_holdout_untouched": True,
            "finite_outputs_positive_std": True,
            "simplex_weights": True,
            "exact_oof_coverage": True,
            "test_metrics_train_reference": True,
        },
        **metrics,
    }


def _resume(npz_path: Path, meta_path: Path, contract: RunContract) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    verify_contract_match(contract, json.loads(meta["run_contract_json"]))
    if (
        meta.get("leakage_audit_passed") is not True
        or len(meta.get("leakage_audit", {})) != 6
        or not all(value is True for value in meta["leakage_audit"].values())
    ):
        raise ValueError(f"Failed leakage audit: {meta_path}")
    if sha256_file(npz_path) != meta.get("oof_npz_sha256"):
        raise ValueError(f"OOF SHA-256 mismatch: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as cache:
        verify_contract_match(contract, json.loads(cache["run_contract_json"].item()))
        if cache["leakage_audit_passed"].item() is not True:
            raise ValueError(f"Failed leakage audit: {npz_path}")
    return meta


def build_or_load_fold_oof_cache(
    assets: Stage3Assets,
    fold: FoldSplit,
    drug_fused: np.ndarray,
    gdsc2_bulk_fm: np.ndarray,
    drug_fm_sha256: str,
    bulk_fm_sha256: str,
    out_dir: str | Path,
    *,
    config: OOFRunConfig = OOFRunConfig(),
    resume: bool = True,
    precomputed_tab: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Use an empty dict per ablation fold for lazy T-Tab reuse across modes."""
    start = perf_counter()
    npz_path = Path(out_dir) / "oof" / f"{fold.fold_name}.npz"
    meta_path = Path(out_dir) / "metrics" / f"{fold.fold_name}.json"
    _check_split(assets, fold)
    contract = make_fold_contract(assets, fold, drug_fm_sha256, bulk_fm_sha256, config)
    if resume and npz_path.is_file() and meta_path.is_file():
        return _resume(npz_path, meta_path, contract)

    tab = {} if precomputed_tab is None else precomputed_tab
    if precomputed_tab is not None:
        tab_key = make_fold_contract(
            assets, fold, drug_fm_sha256, bulk_fm_sha256, replace(config, neural_mode="t_fm")
        ).digest()
        if tab and tab.get("key") != tab_key:
            raise ValueError("Precomputed T-Tab contract mismatch")
        tab["key"] = tab_key
    pillars, extra, best_epochs = _run_inner_folds(
        assets, fold, drug_fused, gdsc2_bulk_fm, config, tab
    )
    payload = _assemble_payload(assets, fold, pillars, extra)
    audit = audit_oof_cache_payload(assets, fold, payload, pillars, extra)
    signature = json.dumps(contract.to_dict(), sort_keys=True)
    with atomic_output(npz_path) as stream:
        np.savez_compressed(
            stream, **payload, run_contract_json=signature, leakage_audit_passed=True
        )
    summary = {
        "fold_name": fold.fold_name,
        "protocol": fold.protocol,
        "seed": fold.seed,
        "fold": fold.fold_id,
        "neural_mode": config.neural_mode,
        "config": asdict(config),
        "gbdt_backend": tab["backend"],
        "best_epochs": best_epochs,
        "run_contract_json": signature,
        "oof_npz_sha256": sha256_file(npz_path),
        "pillar_weights": dict(zip(pillars, payload["pillar_weights"].tolist(), strict=True)),
        "elapsed_seconds": perf_counter() - start,
        **audit,
    }
    write_summary(meta_path, summary)
    return summary


def select_ablation_winner(
    ablation_results: dict[TeacherMode, dict[str, Any]], *, max_neg_transfer: float = 0.003
) -> dict[str, Any]:
    """Apply R3 to the five-fold mean validation metrics for each mode."""
    modes: tuple[TeacherMode, ...] = ("t_fm", "t_priv_cross", "t_priv_full")
    if (
        set(ablation_results) != set(modes)
        or not math.isfinite(max_neg_transfer)
        or max_neg_transfer < 0
    ):
        raise ValueError("Expected all three modes and a finite nonnegative R3 tolerance")

    def rank(mode: TeacherMode) -> tuple[float, float]:
        row = ablation_results[mode]
        scores = (float(row["super_scc"]), float(row["super_centered_ndcg5"]))
        if not all(map(math.isfinite, scores)):
            raise ValueError(f"Non-finite validation metrics for {mode}")
        return scores

    best = max(modes, key=rank)
    full_scc = rank("t_priv_full")[0]
    threshold = max(rank(best)[0], rank("t_fm")[0]) - max_neg_transfer
    fallback = full_scc < threshold
    winner = best if fallback else "t_priv_full"
    rationale = (
        f"Full SCC {full_scc:.6f} below R3 threshold {threshold:.6f}. "
        f"Selected {winner} by Super-Teacher SCC then centered NDCG@5."
        if fallback
        else f"Full SCC {full_scc:.6f} meets R3 threshold {threshold:.6f}. "
        "Retained the full mode for CRISPR supervision when available."
    )
    return {
        "winner": winner,
        "r3_fallback_triggered": fallback,
        "rationale": rationale,
        "max_neg_transfer": max_neg_transfer,
        "ablation_results": ablation_results,
    }
