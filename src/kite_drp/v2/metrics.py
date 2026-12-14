"""Shortcut-free evaluation metrics and paired statistical tests for KITE-DRP v2.0.

Key guarantees:
1. Per-drug SCC/PCC NEVER silently drops drugs with constant predictions; constant
   predictions are recorded as 0.0 and counted in ``n_constant_pred_drugs``.
2. Per-cell ranking metrics (NDCG@5, NDCG@10, Top-5 Hit Rate, Per-Cell SCC) measure
   clinical drug-prioritization accuracy for an unseen cell/patient.
3. Paired cell-level bootstrap CI and Wilcoxon signed-rank tests support rigorous
   teacher-vs-student and KD-vs-scratch comparisons.
"""

from __future__ import annotations

import warnings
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
    """Compute NDCG@k with non-negative relevance gains (shifted if needed)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size < 2:
        return float("nan")
    k_eff = min(int(k), int(y_true.size))
    rel = y_true - min(0.0, float(np.min(y_true)))
    if float(np.max(rel)) <= 0.0:
        return float("nan")
    # Stable descending sort; tie-break predictions deterministically by index
    order_pred = np.argsort(-y_pred, kind="mergesort")[:k_eff]
    order_ideal = np.argsort(-rel, kind="mergesort")[:k_eff]
    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2, dtype=np.float64))
    dcg = float(np.sum(rel[order_pred] * discounts))
    idcg = float(np.sum(rel[order_ideal] * discounts))
    return dcg / idcg if idcg > 0.0 else float("nan")


def topk_hit_rate(y_true: np.ndarray, y_pred: np.ndarray, k: int = 5) -> float:
    """Fraction of true top-k sensitive drugs captured in predicted top-k."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size < k:
        return float("nan")
    true_top = set(np.argsort(-y_true, kind="mergesort")[:k].tolist())
    pred_top = set(np.argsort(-y_pred, kind="mergesort")[:k].tolist())
    return float(len(true_top & pred_top)) / float(k)


def evaluate_predictions(
    frame: pd.DataFrame,
    *,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    cell_col: str = "cell_line_uid",
    drug_col: str = "compound_uid",
    min_cells_per_drug: int = 10,
    min_drugs_per_cell: int = 10,
) -> dict[str, Any]:
    """Compute comprehensive shortcut-free DRP metrics on a pair prediction table."""
    valid = frame[[cell_col, drug_col, y_true_col, y_pred_col]].dropna().copy()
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

    # Per-cell ranking metrics
    cell_ndcg5: list[float] = []
    cell_ndcg10: list[float] = []
    cell_hit5: list[float] = []
    cell_sccs: list[float] = []
    per_cell_records: dict[str, dict[str, float]] = {}
    for cell_id, grp in valid.groupby(cell_col, sort=True):
        if len(grp) < min_drugs_per_cell:
            continue
        gt = grp[y_true_col].to_numpy(dtype=np.float64)
        gp = grp[y_pred_col].to_numpy(dtype=np.float64)
        n5 = ndcg_at_k(gt, gp, k=5)
        n10 = ndcg_at_k(gt, gp, k=10)
        h5 = topk_hit_rate(gt, gp, k=5)
        cscc, _ = _safe_spearman(gt, gp)
        if np.isfinite(n5):
            cell_ndcg5.append(n5)
        if np.isfinite(n10):
            cell_ndcg10.append(n10)
        if np.isfinite(h5):
            cell_hit5.append(h5)
        if np.isfinite(cscc):
            cell_sccs.append(cscc)
        per_cell_records[str(cell_id)] = {
            "ndcg5": n5,
            "ndcg10": n10,
            "hit5": h5,
            "scc": cscc,
            "n": int(len(grp)),
        }

    return {
        "n_pairs": int(yt.size),
        "n_drugs_eval": int(len(drug_sccs)),
        "n_constant_pred_drugs": int(n_const_drugs),
        "n_cells_eval": int(len(per_cell_records)),
        "per_drug_scc": float(np.mean(drug_sccs)) if drug_sccs else float("nan"),
        "per_drug_pcc": float(np.mean(drug_pccs)) if drug_pccs else float("nan"),
        "per_drug_rmse": float(np.mean(drug_rmses)) if drug_rmses else float("nan"),
        "per_cell_ndcg5": float(np.mean(cell_ndcg5)) if cell_ndcg5 else float("nan"),
        "per_cell_ndcg10": float(np.mean(cell_ndcg10)) if cell_ndcg10 else float("nan"),
        "per_cell_hit5": float(np.mean(cell_hit5)) if cell_hit5 else float("nan"),
        "per_cell_scc": float(np.mean(cell_sccs)) if cell_sccs else float("nan"),
        "global_rmse": rmse,
        "global_mae": mae,
        "global_r2": r2,
        "global_pcc": global_pcc,
        "global_scc": global_scc,
        "per_drug_detail": per_drug_records,
        "per_cell_detail": per_cell_records,
    }


def paired_comparison(
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    *,
    level: str = "drug",
    metric: str = "scc",
    n_bootstrap: int = 2000,
    seed: int = 20261214,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and Wilcoxon test for (eval_a - eval_b)."""
    key = "per_drug_detail" if level == "drug" else "per_cell_detail"
    detail_a = eval_a[key]
    detail_b = eval_b[key]
    shared = sorted(set(detail_a.keys()) & set(detail_b.keys()))
    diffs = np.asarray(
        [detail_a[k][metric] - detail_b[k][metric] for k in shared], dtype=np.float64
    )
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
