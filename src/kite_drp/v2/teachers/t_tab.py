"""Fold-local cell views and per-drug tabular teachers for Stage 3."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import ElasticNet, Ridge

from kite_drp.v2.phase0_probe import fit_predict_dual_ridge
from kite_drp.v2.student_inputs import _fit_standardize, fit_fold_svd
from kite_drp.v2.teachers.data_bridge import Stage3Assets


def _target_features(assets: Stage3Assets) -> np.ndarray:
    """Raw direct-target GE mean/max, CNV mean, and panel mutation count."""
    bundle = assets.bundle
    targets = assets.drug_target_gene_indices
    result = np.zeros((len(bundle.ge), len(targets), 4), dtype=np.float32)
    panel = {gene: i for i, gene in enumerate(bundle.panel_genes)}
    for d, genes in enumerate(targets):
        if not genes.size:
            continue
        expr = bundle.ge[:, genes]
        result[:, d, 0] = expr.mean(axis=1)
        result[:, d, 1] = expr.max(axis=1)
        result[:, d, 2] = bundle.cnv[:, genes].mean(axis=1)
        names = (bundle.ge_genes[i] for i in genes)
        cols = [panel[name] for name in names if name in panel]
        if cols:
            result[:, d, 3] = bundle.panel_mu[:, cols].sum(axis=1)
    return result


def build_inner_fold_views(
    assets: Stage3Assets,
    bulk_fm_emb: np.ndarray,
    in_tr: np.ndarray,
    eval_idx: np.ndarray,
    *,
    n_hvg_lgbm: int = 256,
    n_hvg_en: int = 512,
    n_hvg_nn: int = 1024,
    n_pca_ge: int = 32,
    n_pca_cnv: int = 64,
    n_pca_fm: int = 32,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit on in_tr, preserving the bundle's global cell axis for all views.

    target_drug_feats has shape (cells, drugs, 4). The exact fold SVD is
    deterministic and needs no random seed.
    """
    b = assets.bundle
    for idx in (in_tr, eval_idx):
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or np.any((idx < 0) | (idx >= len(b.ge))):
            raise ValueError("Invalid inner-fold cell index")
    if len(in_tr) < 2 or np.intersect1d(in_tr, eval_idx).size:
        raise ValueError("Need at least two training cells disjoint from eval_idx")
    if bulk_fm_emb.ndim != 2 or len(bulk_fm_emb) != len(b.ge):
        raise ValueError("Expected one Bulk-RNA FM embedding per cell")
    ge, _, ge_sd = _fit_standardize(b.ge, in_tr)
    cnv, _, _ = _fit_standardize(b.cnv, in_tr)
    fm, _, _ = _fit_standardize(bulk_fm_emb, in_tr)
    cna, _, _ = _fit_standardize(b.panel_cna, in_tr)
    burden, _, _ = _fit_standardize(b.mut_burden, in_tr)
    # Rank before standardization, reusing the raw training-fold standard deviations.
    hvg = np.argsort(-ge_sd, kind="stable")
    views = {
        "ge_std": ge,
        "bulk_fm_std": fm,
        "top_hvg_lgbm": ge[:, hvg[:n_hvg_lgbm]],
        "top_hvg_en": ge[:, hvg[:n_hvg_en]],
        "top_hvg_nn": ge[:, hvg[:n_hvg_nn]],
        "ge_pca": fit_fold_svd(ge, in_tr, n_pca_ge)[0],
        "cnv_pca": fit_fold_svd(cnv, in_tr, n_pca_cnv)[0],
        "fm_pca": fit_fold_svd(fm, in_tr, n_pca_fm)[0],
        "panel_mu": b.panel_mu,
        "panel_dna": np.column_stack((b.panel_mu, cna, burden)),
        "lineage": np.where((b.lineage_onehot[in_tr] != 0).any(axis=0), b.lineage_onehot, 0.0),
        "target_drug_feats": _target_features(assets),
    }
    if assets.hallmark_weights is not None:
        activity = ge @ assets.hallmark_weights.T
        views["hallmark_std"] = _fit_standardize(activity, in_tr)[0]
    return views


def fit_predict_multiview_ridge(
    views: dict[str, np.ndarray],
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    in_tr: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alphas: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> np.ndarray:
    """Balance views by width and select the penalty per drug by exact LOO."""
    weights = {
        "ge_std": 1.0,
        "hallmark_std": 0.35,
        "bulk_fm_std": 0.45,
        "cnv_pca": 0.25,
        "panel_mu": 0.25,
        "lineage": 0.40,
    }
    blocks = []
    for name, weight in weights.items():
        if name == "hallmark_std" and name not in views:
            continue
        x = views[name]
        blocks.append(x * (weight / math.sqrt(max(1, x.shape[1]))))
    return fit_predict_dual_ridge(
        np.column_stack(blocks), y_mat, obs_mask, in_tr, eval_idx, alphas=alphas
    )


def _tabular_features(views: dict[str, np.ndarray], *, trees: bool) -> np.ndarray:
    blocks = [views["top_hvg_lgbm" if trees else "top_hvg_en"]]
    if "hallmark_std" in views:
        blocks.append(views["hallmark_std"])
    if trees:
        blocks.extend((views["ge_pca"], views["cnv_pca"][:, :32]))
    blocks.extend((views["fm_pca"], views["lineage"]))
    return np.column_stack(blocks)


def _per_drug(
    base: np.ndarray,
    target_drug_feats: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    in_tr: np.ndarray,
    eval_idx: np.ndarray,
    make_model: Callable[[int, np.ndarray], Any],
    n_jobs: int,
    prefer: str,
    ridge_fallback_alpha: float | None = None,
) -> tuple[np.ndarray, int]:
    """Share one worker pool, fitting each drug on its own observed training rows."""
    if target_drug_feats.shape != (*y_mat.shape, 4):
        raise ValueError("target_drug_feats must have shape (cells, drugs, 4)")
    x_tr, x_ev = base[in_tr], base[eval_idx]
    feature_warning = "X does not have valid feature names"

    def worker(d: int) -> tuple[np.ndarray, bool]:
        valid = obs_mask[in_tr, d]
        rows = in_tr[valid]
        y = y_mat[rows, d]
        if not y.size or np.ptp(y) == 0:
            return np.full(len(eval_idx), y[0] if y.size else 0, dtype=np.float32), False
        train = np.column_stack((x_tr[valid], target_drug_feats[rows, d]))
        test = np.column_stack((x_ev, target_drug_feats[eval_idx, d]))
        model = make_model(d, y)
        if prefer == "processes":
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", feature_warning, UserWarning)
                pred = model.fit(train, y).predict(test)
        else:
            pred = model.fit(train, y).predict(test)
        if ridge_fallback_alpha is not None and np.std(pred, dtype=np.float64) < 1e-7:
            return Ridge(alpha=ridge_fallback_alpha).fit(train, y).predict(test), True
        return pred, False

    # Threads share the warning filter on Python 3.12. Scope it once around the
    # whole pool to avoid one worker restoring filters while another predicts.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", feature_warning, UserWarning)
        results = Parallel(n_jobs=n_jobs, prefer=prefer)(
            delayed(worker)(d) for d in range(y_mat.shape[1])
        )
    columns, fallback = zip(*results, strict=True)
    return np.column_stack(columns).astype(np.float32), sum(fallback)


def fit_predict_per_drug_lgbm(
    views: dict[str, np.ndarray],
    target_drug_feats: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    in_tr: np.ndarray,
    eval_idx: np.ndarray,
    *,
    seed: int = 42,
    backend: str = "auto",
    n_jobs: int = -1,
    max_bin: int = 63,
    n_estimators: int = 160,
    prefer: str = "threads",
) -> tuple[np.ndarray, str]:
    """Use LightGBM when available, otherwise XGBoost histogram trees."""
    if backend not in {"auto", "lightgbm", "xgboost"}:
        raise ValueError(f"Unknown GBDT backend: {backend}")
    if backend != "xgboost":
        try:
            from lightgbm import LGBMRegressor

            backend = "lightgbm"
        except ImportError:
            backend = "xgboost"
    if backend == "xgboost":
        from xgboost import XGBRegressor

    def make_model(d: int, y: np.ndarray) -> Any:
        common = {
            "subsample": 0.8,
            "colsample_bytree": 0.4,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "max_bin": max_bin,
            "n_jobs": 1,
            "random_state": seed + d,
        }
        if backend == "lightgbm":
            return LGBMRegressor(
                n_estimators=n_estimators,
                learning_rate=0.035,
                num_leaves=15,
                max_depth=5,
                min_child_samples=15,
                subsample_freq=1,
                verbose=-1,
                **common,
            )
        return XGBRegressor(
            n_estimators=120 if n_estimators == 160 else n_estimators,
            learning_rate=0.04,
            max_depth=4,
            min_child_weight=10,
            tree_method="hist",
            verbosity=0,
            **common,
        )

    predictions, _ = _per_drug(
        _tabular_features(views, trees=True),
        target_drug_feats,
        y_mat,
        obs_mask,
        in_tr,
        eval_idx,
        make_model,
        n_jobs,
        prefer,
    )
    return predictions, backend


def fit_predict_per_drug_elasticnet(
    views: dict[str, np.ndarray],
    target_drug_feats: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    in_tr: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alpha_scale: float = 0.008,
    l1_ratio: float = 0.25,
    ridge_fallback_alpha: float = 30.0,
    n_jobs: int = -1,
    prefer: str = "threads",
) -> tuple[np.ndarray, dict[str, int]]:
    """Adapt shrinkage to each drug and refit collapsed predictions with Ridge."""

    def make_model(d: int, y: np.ndarray) -> ElasticNet:
        alpha = max(alpha_scale * float(np.std(y)), 1e-4)
        return ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)

    predictions, count = _per_drug(
        _tabular_features(views, trees=False),
        target_drug_feats,
        y_mat,
        obs_mask,
        in_tr,
        eval_idx,
        make_model,
        n_jobs,
        prefer,
        ridge_fallback_alpha,
    )
    return predictions, {"n_ridge_fallback": count}


def fit_predict_per_drug_catboost(
    views: dict[str, np.ndarray],
    target_drug_feats: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    in_tr: np.ndarray,
    eval_idx: np.ndarray,
    *,
    seed: int = 42,
    n_jobs: int = -1,
    n_estimators: int = 160,
    prefer: str = "threads",
) -> np.ndarray:
    """Optional per-drug CatBoost estimator with no on-disk training artifacts."""
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise ImportError("Install catboost to use fit_predict_per_drug_catboost") from exc

    def make_model(d: int, y: np.ndarray) -> CatBoostRegressor:
        return CatBoostRegressor(
            iterations=n_estimators,
            learning_rate=0.035,
            depth=5,
            thread_count=1,
            random_seed=seed + d,
            verbose=False,
            allow_writing_files=False,
        )

    predictions, _ = _per_drug(
        _tabular_features(views, trees=True),
        target_drug_feats,
        y_mat,
        obs_mask,
        in_tr,
        eval_idx,
        make_model,
        n_jobs,
        prefer,
    )
    return predictions
