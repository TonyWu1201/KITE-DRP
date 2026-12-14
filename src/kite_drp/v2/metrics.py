"""Shortcut-free evaluation metrics, uncertainty calibration, and paired tests for KITE-DRP v2.0.

Key guarantees:
1. Per-drug SCC/PCC NEVER silently drops drugs with constant predictions; constant
   predictions are scored 0.0 and counted in ``n_constant_pred_drugs``.
2. Non-finite predictions raise a ValueError when ``strict_finite=True``.
3. Per-cell ranking metrics report BOTH raw (``per_cell_ndcg5``, ``per_cell_hit5``)
   and **drug-centered personalized** ranking metrics (``centered_ndcg5``,
   ``centered_ndcg10``, ``personalized_hit5``, ``centered_cell_scc``) computed after
   subtracting fold-safe training drug means so pan-cytotoxic drug shortcuts are removed.
4. Regression calibration (Gaussian NLL, PICP@90, Error-Uncertainty Spearman),
   classification ECE, BH-FDR correction, and paired bootstrap/Wilcoxon tests.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, bool]:
    if y_true.size < 2 or np.std(y_true) == 0.0:
        return float("nan"), False
    if np.std(y_pred) == 0.0:
        return 0.0, True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        val = float(stats.pearsonr(y_true, y_pred).statistic)
    return (0.0 if not np.isfinite(val) else val), False


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, bool]:
    if y_true.size < 2 or len(np.unique(y_true)) < 2:
        return float("nan"), False
    if len(np.unique(y_pred)) < 2:
        return 0.0, True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        val = float(stats.spearmanr(y_true, y_pred).statistic)
    return (0.0 if not np.isfinite(val) else val), False


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 5) -> float:
    """Compute NDCG@k with non-negative relevance gains (shifted if needed).

    When ``y_pred`` is constant (all ties), returns the exact expected NDCG@k
    under a uniformly random tie-breaking permutation so constant predictors
    cannot benefit from arbitrary index ordering.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size < 2:
        return float("nan")
    k_eff = min(int(k), int(y_true.size))
    rel = y_true - min(0.0, float(np.min(y_true)))
    if float(np.max(rel)) <= 0.0:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2, dtype=np.float64))
    order_ideal = np.argsort(-rel, kind="mergesort")[:k_eff]
    idcg = float(np.sum(rel[order_ideal] * discounts))
    if idcg <= 0.0:
        return float("nan")
    if len(np.unique(y_pred)) < 2:
        # Exact expectation under random ranking: E[rel[pi(i)]] = mean(rel)
        expected_dcg = float(np.mean(rel) * np.sum(discounts))
        return expected_dcg / idcg
    order_pred = np.argsort(-y_pred, kind="mergesort")[:k_eff]
    dcg = float(np.sum(rel[order_pred] * discounts))
    return dcg / idcg


def topk_hit_rate(y_true: np.ndarray, y_pred: np.ndarray, k: int = 5) -> float:
    """Fraction of true top-k sensitive drugs captured in predicted top-k.

    When ``y_pred`` is constant (all ties), returns the exact random-selection
    expectation ``k / n`` to prevent index-order bias.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size < k:
        return float("nan")
    if len(np.unique(y_pred)) < 2:
        return float(k) / float(y_true.size)
    true_top = set(np.argsort(-y_true, kind="mergesort")[:k].tolist())
    pred_top = set(np.argsort(-y_pred, kind="mergesort")[:k].tolist())
    return float(len(true_top & pred_top)) / float(k)


def expected_calibration_error(
    y_true_binary: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Standard equal-width Expected Calibration Error (ECE) for binary outcomes."""
    yt = np.asarray(y_true_binary, dtype=np.float64)
    pr = np.asarray(probs, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(pr)
    yt, pr = yt[mask], np.clip(pr[mask], 0.0, 1.0)
    if yt.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (pr >= lo) & (pr <= hi if i == n_bins - 1 else pr < hi)
        if not np.any(in_bin):
            continue
        conf = float(np.mean(pr[in_bin]))
        acc = float(np.mean(yt[in_bin]))
        ece += float(np.mean(in_bin)) * abs(conf - acc)
    return float(ece)


def regression_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Calibration metrics for heteroscedastic regression predictions (mean, std)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ys = np.asarray(y_std, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(ys)
    yt, yp, ys = yt[mask], yp[mask], np.maximum(ys[mask], eps)
    if yt.size < 2:
        return {
            "gaussian_nll": float("nan"),
            "picp_90": float("nan"),
            "picp_95": float("nan"),
            "err_unc_spearman": float("nan"),
            "mean_std": float("nan"),
        }
    abs_err = np.abs(yt - yp)
    nll = float(np.mean(0.5 * np.log(2.0 * np.pi * ys**2) + 0.5 * ((yt - yp) / ys) ** 2))
    picp_90 = float(np.mean(abs_err <= 1.6448536 * ys))
    picp_95 = float(np.mean(abs_err <= 1.9599640 * ys))
    err_unc_scc, _ = _safe_spearman(abs_err, ys)
    return {
        "gaussian_nll": nll,
        "picp_90": picp_90,
        "picp_95": picp_95,
        "err_unc_spearman": err_unc_scc,
        "mean_std": float(np.mean(ys)),
    }


def benjamini_hochberg_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values (NaN-safe)."""
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    finite_idx = np.where(np.isfinite(p))[0]
    m = finite_idx.size
    if m == 0:
        return q
    pf = p[finite_idx]
    order = np.argsort(pf)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    ranked_q = pf[order] * (float(m) / ranks)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0.0, 1.0)
    out_f = np.empty(m, dtype=np.float64)
    out_f[order] = ranked_q
    q[finite_idx] = out_f
    return q


def evaluate_predictions(
    frame: pd.DataFrame,
    *,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    y_std_col: str | None = None,
    cell_col: str = "cell_line_uid",
    drug_col: str = "compound_uid",
    drug_ref_mean: Mapping[str, float] | None = None,
    drug_ref_std: Mapping[str, float] | None = None,
    min_cells_per_drug: int = 10,
    min_drugs_per_cell: int = 10,
    strict_finite: bool = True,
) -> dict[str, Any]:
    """Compute comprehensive shortcut-free DRP metrics on a pair prediction table.

    Parameters
    ----------
    drug_ref_mean:
        Optional fold-safe training-fold per-drug mean sensitivity. When provided,
        computes shortcut-free personalized per-cell ranking metrics
        (``centered_ndcg5``, ``centered_ndcg10``, ``personalized_hit5``,
        ``centered_cell_scc``) on ``y - mu_d`` (and optionally ``/ sd_d`` when
        ``drug_ref_std`` is given). If omitted, falls back to evaluating centered
        metrics using the empirical mean of ``y_true`` per drug in ``frame`` and
        flags ``centered_ref_source = "eval_empirical"`` vs ``"train_fold"``.
    """
    cols = [cell_col, drug_col, y_true_col, y_pred_col]
    if y_std_col is not None and y_std_col in frame.columns:
        cols.append(y_std_col)
    sub = frame[cols].copy()
    if strict_finite and len(sub):
        yp_raw = sub[y_pred_col].to_numpy(dtype=np.float64)
        if not np.isfinite(yp_raw).all():
            n_bad = int((~np.isfinite(yp_raw)).sum())
            raise ValueError(f"Non-finite predictions in evaluate_predictions: {n_bad} rows")
    valid = sub.dropna(subset=[cell_col, drug_col, y_true_col, y_pred_col]).copy()
    yt = valid[y_true_col].to_numpy(dtype=np.float64)
    yp = valid[y_pred_col].to_numpy(dtype=np.float64)

    residuals = yt - yp
    mse = float(np.mean(residuals**2)) if yt.size else float("nan")
    rmse = float(np.sqrt(mse)) if np.isfinite(mse) else float("nan")
    mae = float(np.mean(np.abs(residuals))) if yt.size else float("nan")
    ss_tot = float(np.sum((yt - yt.mean()) ** 2)) if yt.size else 0.0
    r2 = float(1.0 - np.sum(residuals**2) / ss_tot) if ss_tot > 0.0 else float("nan")
    global_pcc, _ = _safe_pearson(yt, yp)
    global_scc, _ = _safe_spearman(yt, yp)

    # Prepare drug-centered values to remove pan-cytotoxic drug mean shortcuts
    if drug_ref_mean is not None:
        ref_source = "train_fold"
        global_mu = float(np.mean(list(drug_ref_mean.values()))) if drug_ref_mean else 0.0
        mu_vec = (
            valid[drug_col]
            .astype(str)
            .map(lambda d: float(drug_ref_mean.get(d, global_mu)))
            .to_numpy(dtype=np.float64)
        )
    else:
        ref_source = "eval_empirical"
        emp_mu = valid.groupby(drug_col)[y_true_col].transform("mean").to_numpy(dtype=np.float64)
        mu_vec = emp_mu

    if drug_ref_std is not None:
        sd_vec = (
            valid[drug_col]
            .astype(str)
            .map(lambda d: max(float(drug_ref_std.get(d, 1.0)), 1e-6))
            .to_numpy(dtype=np.float64)
        )
    else:
        sd_vec = np.ones_like(mu_vec, dtype=np.float64)

    valid["_cy_true"] = (yt - mu_vec) / sd_vec
    valid["_cy_pred"] = (yp - mu_vec) / sd_vec

    # Per-drug metrics (no silent dropping of constant predictions)
    drug_sccs: list[float] = []
    drug_pccs: list[float] = []
    drug_rmses: list[float] = []
    n_const_drugs = 0
    per_drug_records: dict[str, dict[str, float]] = {}
    for drug_id, grp in valid.groupby(drug_col, sort=True):
        if len(grp) < min_cells_per_drug:
            continue
        gt = grp[y_true_col].to_numpy(dtype=np.float64)
        gp = grp[y_pred_col].to_numpy(dtype=np.float64)
        if np.std(gt) == 0.0 or len(np.unique(gt)) < 2:
            continue
        scc, const_s = _safe_spearman(gt, gp)
        pcc, const_p = _safe_pearson(gt, gp)
        if const_s or const_p:
            n_const_drugs += 1
        d_rmse = float(np.sqrt(np.mean((gt - gp) ** 2)))
        drug_sccs.append(scc)
        drug_pccs.append(pcc)
        drug_rmses.append(d_rmse)
        per_drug_records[str(drug_id)] = {
            "scc": scc,
            "pcc": pcc,
            "rmse": d_rmse,
            "n": int(len(grp)),
        }

    # Per-cell ranking metrics (both raw and drug-centered personalized)
    cell_ndcg5: list[float] = []
    cell_ndcg10: list[float] = []
    cell_hit5: list[float] = []
    cell_sccs: list[float] = []
    c_ndcg5_list: list[float] = []
    c_ndcg10_list: list[float] = []
    c_hit5_list: list[float] = []
    c_scc_list: list[float] = []
    per_cell_records: dict[str, dict[str, float]] = {}
    for cell_id, grp in valid.groupby(cell_col, sort=True):
        if len(grp) < min_drugs_per_cell:
            continue
        gt = grp[y_true_col].to_numpy(dtype=np.float64)
        gp = grp[y_pred_col].to_numpy(dtype=np.float64)
        cgt = grp["_cy_true"].to_numpy(dtype=np.float64)
        cgp = grp["_cy_pred"].to_numpy(dtype=np.float64)

        n5 = ndcg_at_k(gt, gp, k=5)
        n10 = ndcg_at_k(gt, gp, k=10)
        h5 = topk_hit_rate(gt, gp, k=5)
        cscc, _ = _safe_spearman(gt, gp)

        cn5 = ndcg_at_k(cgt, cgp, k=5)
        cn10 = ndcg_at_k(cgt, cgp, k=10)
        ch5 = topk_hit_rate(cgt, cgp, k=5)
        cc_scc, _ = _safe_spearman(cgt, cgp)

        if np.isfinite(n5):
            cell_ndcg5.append(n5)
        if np.isfinite(n10):
            cell_ndcg10.append(n10)
        if np.isfinite(h5):
            cell_hit5.append(h5)
        if np.isfinite(cscc):
            cell_sccs.append(cscc)
        if np.isfinite(cn5):
            c_ndcg5_list.append(cn5)
        if np.isfinite(cn10):
            c_ndcg10_list.append(cn10)
        if np.isfinite(ch5):
            c_hit5_list.append(ch5)
        if np.isfinite(cc_scc):
            c_scc_list.append(cc_scc)
        per_cell_records[str(cell_id)] = {
            "ndcg5": n5,
            "ndcg10": n10,
            "hit5": h5,
            "scc": cscc,
            "centered_ndcg5": cn5,
            "centered_ndcg10": cn10,
            "personalized_hit5": ch5,
            "centered_scc": cc_scc,
            "n": int(len(grp)),
        }

    result: dict[str, Any] = {
        "n_pairs": int(yt.size),
        "n_drugs_eval": int(len(drug_sccs)),
        "n_constant_pred_drugs": int(n_const_drugs),
        "n_cells_eval": int(len(per_cell_records)),
        "centered_ref_source": ref_source,
        "per_drug_scc": float(np.mean(drug_sccs)) if drug_sccs else float("nan"),
        "per_drug_pcc": float(np.mean(drug_pccs)) if drug_pccs else float("nan"),
        "per_drug_rmse": float(np.mean(drug_rmses)) if drug_rmses else float("nan"),
        "per_cell_ndcg5": float(np.mean(cell_ndcg5)) if cell_ndcg5 else float("nan"),
        "per_cell_ndcg10": float(np.mean(cell_ndcg10)) if cell_ndcg10 else float("nan"),
        "per_cell_hit5": float(np.mean(cell_hit5)) if cell_hit5 else float("nan"),
        "per_cell_scc": float(np.mean(cell_sccs)) if cell_sccs else float("nan"),
        "centered_ndcg5": float(np.mean(c_ndcg5_list)) if c_ndcg5_list else float("nan"),
        "centered_ndcg10": float(np.mean(c_ndcg10_list)) if c_ndcg10_list else float("nan"),
        "personalized_hit5": float(np.mean(c_hit5_list)) if c_hit5_list else float("nan"),
        "centered_cell_scc": float(np.mean(c_scc_list)) if c_scc_list else float("nan"),
        "global_rmse": rmse,
        "global_mae": mae,
        "global_r2": r2,
        "global_pcc": global_pcc,
        "global_scc": global_scc,
        "per_drug_detail": per_drug_records,
        "per_cell_detail": per_cell_records,
    }
    if y_std_col is not None and y_std_col in valid.columns:
        result["calibration"] = regression_calibration_metrics(
            yt, yp, valid[y_std_col].to_numpy(dtype=np.float64)
        )
    return result


def paired_comparison(
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    *,
    level: str = "drug",
    metric: str = "scc",
    group_map: Mapping[str, str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 20261214,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and Wilcoxon test for (eval_a - eval_b).

    When ``group_map`` is provided (e.g., ``cell_line_uid -> source_group``),
    differences are first averaged within each independent source group so
    related cell lines are never double-counted in statistical inference.
    """
    key = "per_drug_detail" if level == "drug" else "per_cell_detail"
    detail_a = eval_a[key]
    detail_b = eval_b[key]
    shared = sorted(set(detail_a.keys()) & set(detail_b.keys()))
    raw_pairs = [
        (k, detail_a[k][metric] - detail_b[k][metric])
        for k in shared
        if np.isfinite(detail_a[k].get(metric, np.nan))
        and np.isfinite(detail_b[k].get(metric, np.nan))
    ]
    if group_map is not None:
        grouped: dict[str, list[float]] = {}
        for unit_id, diff in raw_pairs:
            grp = str(group_map.get(unit_id, unit_id))
            grouped.setdefault(grp, []).append(float(diff))
        diffs = np.asarray([float(np.mean(vs)) for vs in grouped.values()], dtype=np.float64)
    else:
        diffs = np.asarray([d for _, d in raw_pairs], dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size < 2:
        return {
            "n_units": int(diffs.size),
            "delta_mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "wilcoxon_p": float("nan"),
            "win_rate": float("nan"),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_bootstrap, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    if np.allclose(diffs, 0.0):
        p_val = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_val = float(stats.wilcoxon(diffs, alternative="two-sided").pvalue)
    return {
        "n_units": int(diffs.size),
        "delta_mean": float(diffs.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "wilcoxon_p": p_val,
        "win_rate": float(np.mean(diffs > 0.0)),
    }
