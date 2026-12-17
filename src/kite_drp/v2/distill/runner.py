"""Stage 4 fold orchestration: panels, negative controls, training, metrics and views."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from kite_drp.v2.distill.data import (
    BlockInputs,
    OFFFoldCache,
    build_fold_block_inputs,
    oof_targets_at,
    split_internal_calibration,
)
from kite_drp.v2.distill.losses import DistillLossConfig
from kite_drp.v2.distill.trainer import (
    TrainConfig,
    predict_student,
    train_student_fold,
)
from kite_drp.v2.metrics import evaluate_predictions
from kite_drp.v2.models.sentinel import (
    ConcreteTopKSelector,
    aggregate_seed_panels,
    attribution_scores_multi_subsample,
    greedy_diverse_topk,
    select_hvg_panel,
    select_prior_panel,
    select_random_panel,
)
from kite_drp.v2.models.student import make_student_config
from kite_drp.v2.student_inputs import V2DatasetBundle
from kite_drp.v2.teachers.data_bridge import FoldSplit


@dataclass(frozen=True)
class VariantSpec:
    """Registry entry describing one clinical student tier."""

    name: str
    tier: str
    rna_mode: str  # "none" | "sentinel" | "l1000"
    rna_k: int = 0
    modality_dropout: bool = False


DEFAULT_VARIANTS: dict[str, VariantSpec] = {
    "S0_Lite": VariantSpec("S0_Lite", "lite", "none"),
    "S1_32_Lite": VariantSpec("S1_32_Lite", "lite", "sentinel", 32),
    "S1_64_Lite": VariantSpec("S1_64_Lite", "lite", "sentinel", 64),
    "S1_128_Lite": VariantSpec("S1_128_Lite", "lite", "sentinel", 128),
    "S1_256_Lite": VariantSpec("S1_256_Lite", "lite", "sentinel", 256),
    "S2_256_Lite": VariantSpec("S2_256_Lite", "lite", "sentinel", 256),
    "S0_Standard": VariantSpec("S0_Standard", "standard", "none"),
    "S1_128_Standard": VariantSpec("S1_128_Standard", "standard", "sentinel", 128),
    "S1_256_Standard": VariantSpec("S1_256_Standard", "standard", "sentinel", 256),
    "S2_256_Standard": VariantSpec("S2_256_Standard", "standard", "sentinel", 256),
    "S2_L1000_Standard": VariantSpec("S2_L1000_Standard", "standard", "l1000"),
    "S3_AnyModal_64_Lite": VariantSpec(
        "S3_AnyModal_64_Lite", "lite", "sentinel", 64, modality_dropout=True
    ),
    "S3_AnyModal_128_Lite": VariantSpec(
        "S3_AnyModal_128_Lite", "lite", "sentinel", 128, modality_dropout=True
    ),
    "S3_AnyModal_128_Standard": VariantSpec(
        "S3_AnyModal_128_Standard", "standard", "sentinel", 128, modality_dropout=True
    ),
}

PRIMARY_VARIANTS: tuple[str, ...] = (
    "S0_Lite",
    "S1_64_Lite",
    "S1_128_Lite",
    "S2_256_Lite",
    "S0_Standard",
    "S1_128_Standard",
    "S2_256_Standard",
    "S2_L1000_Standard",
    "S3_AnyModal_128_Lite",
)
CONTROL_MODES: tuple[str, ...] = ("none", "scratch", "self_kd", "shuffled")


def get_variant(name: str) -> VariantSpec:
    if name in DEFAULT_VARIANTS:
        return DEFAULT_VARIANTS[name]
    raise ValueError(f"Unknown Stage 4 variant {name!r}; choose from {sorted(DEFAULT_VARIANTS)}")


def load_panel_catalog(path: str | Path | None) -> dict[str, Any]:
    """Load sentinel panel JSON created by Stage 4 selection."""
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Panel catalog must be a JSON object")
    folds = payload.get("folds", payload)
    if not isinstance(folds, dict):
        raise ValueError("Panel catalog 'folds' must be an object")
    return folds


def load_panel_indices(catalog: dict[str, Any], fold_name: str, k: int) -> np.ndarray:
    fold_entry = catalog.get(fold_name)
    if not isinstance(fold_entry, dict):
        raise KeyError(f"No sentinel panel for fold {fold_name}")
    entry = fold_entry.get(str(k), fold_entry.get(k))
    if not isinstance(entry, dict) or "indices" not in entry:
        raise KeyError(f"No sentinel panel for {fold_name} K={k}")
    indices = np.asarray(entry["indices"], dtype=np.int64)
    if indices.ndim != 1 or len(indices) != k or len(np.unique(indices)) != k:
        raise ValueError(f"Invalid panel indices for {fold_name} K={k}")
    return np.sort(indices)


def reference_panel_indices(ge_genes: list[str], panels_json: str | Path, key: str) -> np.ndarray:
    """Return GE-column indices for a Stage 2 reference panel (l1000/oncokb/...)."""
    payload = json.loads(Path(panels_json).read_text(encoding="utf-8"))
    genes = payload.get(key, {}).get("genes", [])
    wanted = {str(g).upper() for g in genes}
    return np.asarray(
        [i for i, g in enumerate(ge_genes) if str(g).upper() in wanted], dtype=np.int64
    )


def resolve_panel_indices(
    variant: VariantSpec,
    *,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    fold: FoldSplit,
    panel_catalog: dict[str, Any],
    panel_source: str,
    l1000_indices: np.ndarray | None,
    prior_indices: np.ndarray | None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Resolve fold-safe RNA columns for one variant; sentinel panels come from catalog."""
    if variant.rna_mode == "none":
        return None, {"panel_source": "none"}
    if variant.rna_mode == "l1000":
        if l1000_indices is None or len(l1000_indices) == 0:
            raise FileNotFoundError(
                "L1000 panel unavailable; supply data/processed/v2/reference_gene_panels.json"
            )
        return np.sort(l1000_indices), {"panel_source": "l1000_full"}
    k = int(variant.rna_k)
    if panel_source == "sentinel":
        indices = load_panel_indices(panel_catalog, fold.fold_name, k)
        return indices, {"panel_source": "sentinel"}
    if panel_source == "hvg":
        return select_hvg_panel(bundle.ge, train_idx, k), {"panel_source": "hvg"}
    if panel_source == "random":
        seed = 100_000 + int(fold.seed) * 1000 + int(fold.fold_id) * 31 + k
        return select_random_panel(len(bundle.ge_genes), k, seed=seed), {"panel_source": "random"}
    if panel_source == "l1000_topk":
        if l1000_indices is None:
            raise FileNotFoundError("L1000 panel unavailable for l1000_topk control")
        indices = select_prior_panel(
            l1000_indices, len(bundle.ge_genes), k, ge=bundle.ge, train_idx=train_idx
        )
        return indices, {"panel_source": "l1000_topk"}
    if panel_source in {"oncokb_topk", "cosmic_topk"}:
        if prior_indices is None:
            raise FileNotFoundError(
                f"{panel_source} requires reference_gene_panels.json oncokb genes"
            )
        indices = select_prior_panel(
            prior_indices, len(bundle.ge_genes), k, ge=bundle.ge, train_idx=train_idx
        )
        return indices, {"panel_source": panel_source}
    raise ValueError(f"Unknown panel_source: {panel_source}")


def load_gene_groups(hallmark_path: str | Path | None, ge_genes: list[str]) -> np.ndarray | None:
    """Use max-weight Hallmark/curated pathway membership as sentinel diversity groups."""
    if hallmark_path is None:
        return None
    path = Path(hallmark_path)
    if not path.is_file():
        return None
    with np.load(path) as data:
        weights = np.asarray(data["weights"], dtype=np.float32)
        if "genes" in data:
            genes = [str(g) for g in data["genes"].tolist()]
            if genes != list(ge_genes):
                raise ValueError("Hallmark gene order mismatch in Stage 4 runner")
    if weights.ndim != 2 or weights.shape[1] != len(ge_genes):
        raise ValueError("Invalid Hallmark weights shape")
    return weights.argmax(axis=0).astype(np.int64)


def prepare_blocks_for_variant(
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    variant: VariantSpec,
    panel_indices: np.ndarray | None,
) -> BlockInputs:
    if variant.rna_mode == "none":
        if panel_indices is not None:
            raise ValueError("RNA panel supplied for RNA-free variant")
        return build_fold_block_inputs(bundle, train_idx, rna_gene_indices=None)
    if panel_indices is None:
        raise ValueError("RNA panel is required for RNA-using variant")
    if variant.rna_mode == "sentinel" and len(panel_indices) != variant.rna_k:
        raise ValueError(f"Panel length {len(panel_indices)} != variant k={variant.rna_k}")
    return build_fold_block_inputs(bundle, train_idx, rna_gene_indices=panel_indices)


def _strip_eval_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    calibration = metrics.get("calibration")
    for key, value in metrics.items():
        if key in {"per_drug_detail", "per_cell_detail", "calibration"}:
            continue
        if isinstance(value, (int, float, bool, str)) or value is None:
            if isinstance(value, float) and not math.isfinite(value):
                out[key] = None
            else:
                out[key] = value
    if isinstance(calibration, dict):
        for key, value in calibration.items():
            if isinstance(value, float) and not math.isfinite(value):
                out[key] = None
            else:
                out[key] = value
    return out


def evaluate_prediction_matrix(
    mu: np.ndarray,
    sigma: np.ndarray,
    indices: np.ndarray,
    bundle: V2DatasetBundle,
    cache: OFFFoldCache,
) -> dict[str, Any]:
    """Evaluate observed outer test/val pairs with both Mean- and Z-centered metrics."""
    rows: list[dict[str, Any]] = []
    for local_i, global_i in enumerate(np.asarray(indices, dtype=np.int64).tolist()):
        for d in np.flatnonzero(bundle.obs_mask[global_i]).tolist():
            rows.append(
                {
                    "cell_line_uid": bundle.cell_ids[global_i],
                    "compound_uid": bundle.drug_ids[d],
                    "y_true": float(bundle.y_matrix[global_i, d]),
                    "y_pred": float(mu[local_i, d]),
                    "y_std": float(max(sigma[local_i, d], 1e-6)),
                }
            )
    if not rows:
        return {}
    frame = pd.DataFrame(rows)
    mean_map = dict(zip(cache.drug_ids, cache.drug_ref_mean.tolist(), strict=True))
    std_map = dict(zip(cache.drug_ids, cache.drug_ref_std.tolist(), strict=True))
    n_cells = len(indices)
    min_cells = min(10, max(2, n_cells // 2))
    min_drugs = min(10, max(2, len(cache.drug_ids) // 2))
    mean_centered = evaluate_predictions(
        frame,
        drug_ref_mean=mean_map,
        y_std_col="y_std",
        min_cells_per_drug=min_cells,
        min_drugs_per_cell=min_drugs,
    )
    z_centered = evaluate_predictions(
        frame,
        drug_ref_mean=mean_map,
        drug_ref_std=std_map,
        y_std_col="y_std",
        min_cells_per_drug=min_cells,
        min_drugs_per_cell=min_drugs,
    )
    return {
        "mean_centered": _strip_eval_metrics(mean_centered),
        "z_centered": _strip_eval_metrics(z_centered),
    }


def _targets_for_indices(
    cache: OFFFoldCache, indices: np.ndarray, *, include_bio: bool = True
) -> dict[str, np.ndarray]:
    targets = oof_targets_at(cache, indices)
    if not include_bio:
        return {k: targets[k] for k in ("teacher_mu", "teacher_std", "teacher_latent")}
    return targets


def _shuffle_targets(targets: dict[str, np.ndarray], *, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(next(iter(targets.values())))
    perm = rng.permutation(n)
    return {key: value[perm] for key, value in targets.items()}


def _slice_targets_by_global(
    targets_all: dict[str, np.ndarray],
    all_indices: np.ndarray,
    wanted: np.ndarray,
) -> dict[str, np.ndarray]:
    lookup = {int(g): pos for pos, g in enumerate(all_indices.tolist())}
    pos = np.asarray([lookup[int(g)] for g in wanted.tolist()], dtype=np.int64)
    return {key: value[pos] for key, value in targets_all.items()}


def generate_self_kd_targets(
    *,
    student_config: Any,
    blocks: BlockInputs,
    train_idx: np.ndarray,
    groups: np.ndarray | list[str],
    y_matrix: np.ndarray,
    obs_mask: np.ndarray,
    drug_ref_mean: np.ndarray,
    drug_ref_std: np.ndarray,
    train_config: TrainConfig,
    loss_config: DistillLossConfig,
    self_kd_folds: int = 3,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Same-input Self-KD: OOF predictions of a scratch student on the outer-train fold."""
    train_sorted = np.sort(np.asarray(train_idx, dtype=np.int64))
    group_arr = np.asarray(groups, dtype=object)
    uniq = np.unique(group_arr[train_sorted])
    n_folds = min(int(self_kd_folds), len(uniq))
    if n_folds < 2:
        raise ValueError("Self-KD requires at least two source groups in outer train")
    splitter = GroupKFold(n_splits=n_folds)
    n_drugs = y_matrix.shape[1]
    hidden = student_config.hidden_dim
    mu = np.zeros((len(train_sorted), n_drugs), dtype=np.float32)
    std = np.zeros_like(mu)
    latent = np.zeros((len(train_sorted), hidden), dtype=np.float32)
    covered = np.zeros(len(train_sorted), dtype=bool)
    folds_used: list[str] = []
    for i, (rel_fit, rel_held) in enumerate(
        splitter.split(train_sorted, groups=group_arr[train_sorted])
    ):
        inner_train = train_sorted[rel_fit]
        held = train_sorted[rel_held]
        inner_fit, inner_cal = split_internal_calibration(
            inner_train, group_arr, cal_fraction=0.15, seed=train_config.seed + 101 * i
        )
        inner_cfg = replace(
            train_config,
            seed=train_config.seed + 1000 + i,
            suppress_kd=True,
            warmup_epochs=0,
        )
        result = train_student_fold(
            student_config=student_config,
            blocks=blocks,
            fit_idx=inner_fit,
            cal_idx=inner_cal,
            y_matrix=y_matrix,
            obs_mask=obs_mask,
            drug_ref_mean=drug_ref_mean,
            drug_ref_std=drug_ref_std,
            fit_targets=None,
            loss_config=loss_config,
            train_config=inner_cfg,
            init_teacher_lookup=None,
        )
        pred = predict_student(result.model, blocks, held, device=train_config.device)
        pos = np.searchsorted(train_sorted, held)
        mu[pos] = pred["mu"]
        std[pos] = pred["sigma"]
        latent[pos] = pred["cell_latent"]
        covered[pos] = True
        folds_used.append(f"self_kd_inner_{i}")
    if not bool(covered.all()):
        raise RuntimeError("Self-KD inner folds did not cover the whole outer training set")
    return {
        "teacher_mu": mu,
        "teacher_std": std,
        "teacher_latent": latent,
    }, folds_used


def missing_view_drop_masks(blocks: BlockInputs, n_rows: int) -> dict[str, np.ndarray]:
    """Deterministic missing-modality test views for S-AnyModal."""
    names = list(blocks.block_names)

    def mask_for(dropped: set[str]) -> np.ndarray:
        mask = np.zeros((n_rows, blocks.n_blocks), dtype=bool)
        for col, name in enumerate(names):
            if name in dropped:
                mask[:, col] = True
        return mask

    views = {
        "complete": mask_for(set()),
        "no_rna": mask_for({"rna"}),
        "no_dna_panel": mask_for({"mut", "cna"}),
        "rna_only": mask_for({"mut", "cna", "tmb", "lineage"}),
        "all_missing": mask_for(set(names)),
    }
    return views


def train_and_evaluate_fold(
    *,
    fold: FoldSplit,
    cache: OFFFoldCache,
    bundle: V2DatasetBundle,
    variant: VariantSpec,
    blocks: BlockInputs,
    train_config: TrainConfig,
    loss_config: DistillLossConfig,
    control: str = "none",
    cal_fraction: float = 0.15,
    self_kd_folds: int = 3,
    loss_ramp_override: dict[str, float] | None = None,
    evaluate_views: bool = True,
    student_config_override: Any | None = None,
    cal_from_val: bool = False,
) -> dict[str, Any]:
    """Run one outer fold end-to-end without touching outer val/test for fitting."""
    if control not in CONTROL_MODES:
        raise ValueError(f"Unknown control mode: {control}")
    groups = np.asarray(bundle.cell_source_groups, dtype=object)
    if cal_from_val:
        # Model selection/calibration may use outer-val labels but never outer-val teacher
        # predictions or any outer-test information; teacher targets remain outer-train OOF.
        fit_idx = np.asarray(cache.train_idx, dtype=np.int64)
        cal_idx = np.asarray(cache.val_idx, dtype=np.int64)
    else:
        fit_idx, cal_idx = split_internal_calibration(
            cache.train_idx, groups, cal_fraction=cal_fraction, seed=train_config.seed
        )
    rna_dim = (
        blocks.slices["rna"].stop - blocks.slices["rna"].start if "rna" in blocks.slices else 0
    )
    if variant.rna_mode == "none" and rna_dim != 0:
        raise ValueError("RNA-free variant received RNA blocks")
    if variant.rna_mode != "none" and rna_dim == 0:
        raise ValueError("RNA-using variant received no RNA block")
    student_config = student_config_override or make_student_config(variant.tier, rna_dim=rna_dim)
    fit_targets: dict[str, np.ndarray] | None = None
    init_lookup: np.ndarray | None = None
    self_kd_used = False
    if control == "none":
        fit_targets = _targets_for_indices(cache, fit_idx)
        init_lookup = cache.drug_lookup_table
    elif control == "scratch":
        fit_targets = None
        init_lookup = None
    elif control == "shuffled":
        fit_targets = _shuffle_targets(
            _targets_for_indices(cache, fit_idx),
            seed=train_config.seed + 7000 * fold.seed + 17 * fold.fold_id,
        )
        init_lookup = None
    elif control == "self_kd":
        self_kd_train_config = replace(
            train_config,
            modality_dropout=bool(variant.modality_dropout or train_config.modality_dropout),
        )
        self_targets_all, _ = generate_self_kd_targets(
            student_config=student_config,
            blocks=blocks,
            train_idx=cache.train_idx,
            groups=groups,
            y_matrix=bundle.y_matrix,
            obs_mask=bundle.obs_mask,
            drug_ref_mean=cache.drug_ref_mean,
            drug_ref_std=cache.drug_ref_std,
            train_config=self_kd_train_config,
            loss_config=loss_config,
            self_kd_folds=self_kd_folds,
        )
        self_targets_all = _slice_all_self_targets(cache, self_targets_all)
        fit_targets = _slice_targets_by_global(self_targets_all, cache.train_idx, fit_idx)
        init_lookup = None
        self_kd_used = True

    effective_train = replace(
        train_config,
        modality_dropout=bool(variant.modality_dropout or train_config.modality_dropout),
        suppress_kd=(control == "scratch"),
    )
    if loss_ramp_override:
        loss_config = replace(loss_config, **loss_ramp_override)
    result = train_student_fold(
        student_config=student_config,
        blocks=blocks,
        fit_idx=fit_idx,
        cal_idx=cal_idx,
        y_matrix=bundle.y_matrix,
        obs_mask=bundle.obs_mask,
        drug_ref_mean=cache.drug_ref_mean,
        drug_ref_std=cache.drug_ref_std,
        fit_targets=fit_targets,
        loss_config=loss_config,
        train_config=effective_train,
        init_teacher_lookup=init_lookup,
    )
    scale = result.calibration_scale
    pred_cal = predict_student(result.model, blocks, cal_idx, device=effective_train.device)
    pred_val = predict_student(result.model, blocks, cache.val_idx, device=effective_train.device)
    pred_test = predict_student(result.model, blocks, cache.test_idx, device=effective_train.device)
    for pred in (pred_cal, pred_val, pred_test):
        pred["sigma"] = pred["sigma"] * float(scale)
    metrics = {
        "cal": evaluate_prediction_matrix(
            pred_cal["mu"], pred_cal["sigma"], cal_idx, bundle, cache
        ),
        "val": evaluate_prediction_matrix(
            pred_val["mu"], pred_val["sigma"], cache.val_idx, bundle, cache
        ),
        "test": evaluate_prediction_matrix(
            pred_test["mu"], pred_test["sigma"], cache.test_idx, bundle, cache
        ),
    }
    views: dict[str, Any] = {}
    if variant.modality_dropout and evaluate_views:
        for view_name, drop in missing_view_drop_masks(blocks, len(cache.test_idx)).items():
            pred_view = predict_student(
                result.model, blocks, cache.test_idx, device=effective_train.device, drop_mask=drop
            )
            pred_view["sigma"] = pred_view["sigma"] * float(scale)
            views[view_name] = {
                "mean_missing_blocks": float(drop.sum(axis=1).mean()),
                "mean_sigma": float(np.mean(pred_view["sigma"])),
                "metrics": evaluate_prediction_matrix(
                    pred_view["mu"], pred_view["sigma"], cache.test_idx, bundle, cache
                ),
            }
    return {
        "fold_name": fold.fold_name,
        "protocol": fold.protocol,
        "seed": fold.seed,
        "fold_id": fold.fold_id,
        "variant": variant.name,
        "control": control,
        "tier": variant.tier,
        "rna_mode": variant.rna_mode,
        "rna_dim": rna_dim,
        "parameter_count": result.parameter_count,
        "best_epoch": result.best_epoch,
        "best_cal_score": result.best_cal_score,
        "calibration_scale": float(scale),
        "cal_fraction": cal_fraction,
        "fit_idx": fit_idx.tolist(),
        "cal_idx": cal_idx.tolist(),
        "history": result.history,
        "metrics": metrics,
        "missing_views": views,
        "self_kd_used": self_kd_used,
        "cache_sha256": cache.sha256,
        "result": result,
        "predictions": {"cal": pred_cal, "val": pred_val, "test": pred_test},
    }


def _slice_all_self_targets(
    cache: OFFFoldCache, self_targets: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Re-order self-KD OOF targets from sorted outer-train to cache.train_idx order."""
    sorted_train = np.sort(cache.train_idx)
    lookup = {int(g): pos for pos, g in enumerate(sorted_train.tolist())}
    order = np.asarray([lookup[int(g)] for g in cache.train_idx.tolist()], dtype=np.int64)
    return {key: value[order] for key, value in self_targets.items()}


def select_sentinel_panels_for_fold(
    *,
    fold: FoldSplit,
    cache: OFFFoldCache,
    bundle: V2DatasetBundle,
    k_values: tuple[int, ...],
    selector_tier: str,
    train_config: TrainConfig,
    loss_config: DistillLossConfig,
    selector_seeds: int = 2,
    selector_temperature: float = 1.0,
    gene_groups: np.ndarray | None = None,
    cal_fraction: float = 0.15,
    student_config_override: Any | None = None,
) -> dict[str, Any]:
    """Stage 4a: differentiable Concrete-TopK selection driven by OOF-PKD gradients."""
    if selector_seeds < 1:
        raise ValueError("selector_seeds must be >= 1")
    n_genes = len(bundle.ge_genes)
    blocks = build_fold_block_inputs(bundle, cache.train_idx, rna_gene_indices=np.arange(n_genes))
    groups = np.asarray(bundle.cell_source_groups, dtype=object)
    fit_idx, cal_idx = split_internal_calibration(
        cache.train_idx, groups, cal_fraction=cal_fraction, seed=train_config.seed
    )
    fit_targets = oof_targets_at(cache, fit_idx)
    out_by_k: dict[str, Any] = {}
    for k in k_values:
        logits_list: list[np.ndarray] = []
        per_seed_runs: list[dict[str, float]] = []
        for seed_i in range(selector_seeds):
            selector = ConcreteTopKSelector(n_genes, int(k), temperature=selector_temperature)
            config = student_config_override or make_student_config(selector_tier, rna_dim=n_genes)
            cfg = replace(
                train_config,
                seed=train_config.seed + 1009 * seed_i,
                modality_dropout=False,
                suppress_kd=False,
            )
            result = train_student_fold(
                student_config=config,
                blocks=blocks,
                fit_idx=fit_idx,
                cal_idx=cal_idx,
                y_matrix=bundle.y_matrix,
                obs_mask=bundle.obs_mask,
                drug_ref_mean=cache.drug_ref_mean,
                drug_ref_std=cache.drug_ref_std,
                fit_targets=fit_targets,
                loss_config=loss_config,
                train_config=cfg,
                init_teacher_lookup=cache.drug_lookup_table,
                rna_gate=selector,
                gene_groups=gene_groups,
            )
            logits = result.model.rna_gate.logits.detach().cpu().numpy()
            logits_list.append(logits)
            per_seed_runs.append(
                {
                    "seed": int(cfg.seed),
                    "best_epoch": int(result.best_epoch),
                    "best_cal_score": float(result.best_cal_score),
                }
            )
        agg = aggregate_seed_panels(logits_list, int(k), temperature=selector_temperature)
        indices = np.asarray(agg["indices"], dtype=np.int64)
        out_by_k[str(k)] = {
            "indices": indices.tolist(),
            "genes": [bundle.ge_genes[i] for i in indices.tolist()],
            "seed_mean_jaccard": float(agg["seed_mean_jaccard"]),
            "seed_min_jaccard": float(agg["seed_min_jaccard"]),
            "selection_frequency": {
                str(int(i)): float(agg["selection_frequency"][int(i)]) for i in indices.tolist()
            },
            "runs": per_seed_runs,
        }
    return {"fold_name": fold.fold_name, "panels": out_by_k}


def select_attribution_panels_for_fold(
    *,
    fold: FoldSplit,
    cache: OFFFoldCache,
    bundle: V2DatasetBundle,
    k_values: tuple[int, ...],
    ridge_lambda_factor: float = 10.0,
    n_subsamples: int = 5,
    subsample_fraction: float = 0.8,
    seed: int = 42,
    max_abs_corr: float = 0.9,
    diversity: bool = True,
    hvg_pool_multiplier: float | None = None,
    min_hvg_pool: int = 256,
) -> dict[str, Any]:
    """R4 backup selection: distillation-guided dual-ridge attribution, strictly fold-internal.

    A wide multi-output ridge is fitted from fold-standardized full GE to dense OOF teacher
    profiles across source-group subsamples; genes are ranked by coefficient L2 norm and a
    greedy correlation filter removes redundant co-expressed picks. This avoids the high
    variance observed with direct Concrete/Gumbel gates on 375-cell outer folds.
    """
    n_genes = len(bundle.ge_genes)
    blocks = build_fold_block_inputs(bundle, cache.train_idx, rna_gene_indices=np.arange(n_genes))
    rna_slice = blocks.slices["rna"]
    ge_z = blocks.x[cache.train_idx, rna_slice].astype(np.float64)
    teacher = cache.oof_pred_super.astype(np.float64)
    groups = np.asarray(bundle.cell_source_groups, dtype=object)[cache.train_idx]
    hvg_order = np.argsort(
        -np.asarray(bundle.ge[cache.train_idx], dtype=np.float64).var(axis=0, ddof=1),
        kind="mergesort",
    )
    out_by_k: dict[str, Any] = {}
    for k in k_values:
        k = int(k)
        scores, mean_jaccard, min_jaccard, frequency = attribution_scores_multi_subsample(
            ge_z,
            teacher,
            groups=groups,
            ridge_lambda_factor=ridge_lambda_factor,
            n_subsamples=n_subsamples,
            subsample_fraction=subsample_fraction,
            seed=seed + k,
            topk_for_stability=k,
        )
        pool_size: int | None = None
        if hvg_pool_multiplier is not None:
            pool_size = min(n_genes, max(int(min_hvg_pool), int(round(hvg_pool_multiplier * k))))
            pool = np.sort(hvg_order[:pool_size].astype(np.int64))
            indices = np.sort(
                pool[np.argsort(-scores[pool], kind="mergesort")[:k]].astype(np.int64)
            )
            method = "hybrid_hvg_attribution"
        elif diversity:
            indices = greedy_diverse_topk(
                scores, ge_z, k, max_abs_corr=max_abs_corr, candidate_multiplier=12
            )
            method = "attribution_ridge"
        else:
            indices = np.sort(np.argsort(-scores, kind="mergesort")[:k].astype(np.int64))
            method = "attribution_ridge"
        run_info: dict[str, Any] = {
            "method": method,
            "ridge_lambda_factor": float(ridge_lambda_factor),
            "n_subsamples": int(n_subsamples),
            "subsample_fraction": float(subsample_fraction),
            "diversity": bool(diversity) if hvg_pool_multiplier is None else False,
            "max_abs_corr": float(max_abs_corr),
        }
        if pool_size is not None:
            run_info["hvg_pool_size"] = int(pool_size)
            run_info["hvg_pool_multiplier"] = float(hvg_pool_multiplier or 0.0)
        out_by_k[str(k)] = {
            "indices": [int(i) for i in indices.tolist()],
            "genes": [bundle.ge_genes[int(i)] for i in indices.tolist()],
            "seed_mean_jaccard": float(mean_jaccard),
            "seed_min_jaccard": float(min_jaccard),
            "selection_frequency": {
                str(int(i)): float(frequency[int(i)]) for i in indices.tolist()
            },
            "runs": [run_info],
        }
    return {"fold_name": fold.fold_name, "panels": out_by_k}
