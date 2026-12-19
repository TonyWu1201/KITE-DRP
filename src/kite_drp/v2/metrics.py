"""Shortcut-free evaluation metrics, uncertainty calibration, and paired tests for KITE-DRP v2.0.

Key guarantees:
1. Per-drug SCC/PCC NEVER silently drops drugs with constant predictions; constant
   predictions are scored 0.0 and counted in ``n_constant_pred_drugs``.
2. Non-finite predictions raise a ValueError when ``strict_finite=True``.
3. Per-cell ranking metrics cover raw responses, training mean residuals and
   training z-scores. Stage 4 callers set ``require_train_refs=True``.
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

from kite_drp.v2.distill.statistics import (
    source_group_paired_bootstrap as source_group_paired_bootstrap,
)
from kite_drp.v2.distill.statistics import (
    source_group_scc_comparisons as source_group_scc_comparisons,
)
from kite_drp.v2.distill.statistics import (
    source_group_scc_vs_constant as source_group_scc_vs_constant,
)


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


def _mean(values: np.ndarray) -> float:
    good = values[np.isfinite(values)]
    return float(good.mean()) if good.size else float("nan")


def _packed_rows(keys: np.ndarray, minimum: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack ragged groups into a masked matrix preserving row order within ties."""
    codes, labels = pd.factorize(keys, sort=True)
    if np.any(codes < 0):
        raise ValueError("Missing grouping ID")
    counts = np.bincount(codes)
    order = np.argsort(codes, kind="stable")
    width = int(counts.max(initial=0))
    indices = np.zeros((len(counts), width), dtype=int)
    columns = np.arange(len(keys)) - np.repeat(counts.cumsum() - counts, counts)
    indices[codes[order], columns] = order
    keep = counts >= minimum
    mask = np.arange(width) < counts[keep, None]
    return labels[keep], indices[keep], mask


def _row_corr(
    y: np.ndarray, pred: np.ndarray, mask: np.ndarray, *, rank: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise correlations with average ranks and zero scores for constant predictions."""
    n = mask.sum(axis=1, keepdims=True)

    def centered(x: np.ndarray) -> np.ndarray:
        if rank:
            # Missing entries sort last, so they do not affect any observed midrank.
            ranks = stats.rankdata(np.where(mask, x, np.inf), axis=1)
            return np.where(mask, ranks - (n + 1.0) / 2.0, 0.0)
        mean = np.where(mask, x, 0.0).sum(axis=1, keepdims=True) / n.clip(1)
        same = np.where(mask, x, np.inf).min(1) == np.where(mask, x, -np.inf).max(1)
        return np.where(mask & ~same[:, None], x - mean, 0.0)

    if not len(mask):
        return np.empty(0), np.empty(0, dtype=bool)
    a, b = centered(y), centered(pred)
    aa = np.einsum("ij,ij->i", a, a)
    bb = np.einsum("ij,ij->i", b, b)
    ab = np.einsum("ij,ij->i", a, b)
    corr = np.divide(ab, np.sqrt(aa * bb), out=np.zeros_like(ab), where=(aa > 0) & (bb > 0))
    corr[aa == 0] = np.nan
    return np.clip(corr, -1, 1), (bb == 0) & (aa > 0)


def _ranking_rows(y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Matrix version of ndcg_at_k and topk_hit_rate, with tie-averaged Top-1 utility."""
    if not len(mask):
        return {k: np.empty(0) for k in ("ndcg5", "ndcg10", "hit5", "scc", "regret1", "top1_acc")}
    n = mask.sum(1)
    min_y = np.where(mask, y, np.inf).min(1)
    max_y = np.where(mask, y, -np.inf).max(1)
    rel = np.where(mask, y - np.minimum(min_y, 0.0)[:, None], 0.0)
    true_order = np.argsort(np.where(mask, -y, np.inf), axis=1, kind="stable")[:, :10]
    pred_order = np.argsort(np.where(mask, -pred, np.inf), axis=1, kind="stable")[:, :10]
    chosen = mask & (pred == np.where(mask, pred, -np.inf).max(1)[:, None])
    tied = chosen.sum(1) == n
    ideal = np.take_along_axis(rel, true_order, axis=1)
    observed = np.take_along_axis(rel, pred_order, axis=1)
    observed[tied] = (rel.sum(1) / n)[tied, None] * (np.arange(observed.shape[1]) < n[tied, None])
    discounts = 1.0 / np.log2(np.arange(2, observed.shape[1] + 2))

    def ndcg(k: int) -> np.ndarray:
        denom = (ideal[:, :k] * discounts[:k]).sum(1)
        numer = (observed[:, :k] * discounts[:k]).sum(1)
        return np.divide(numer, denom, out=np.full(len(n), np.nan), where=denom > 0)

    hits = (true_order[:, :5, None] == pred_order[:, None, :5]).sum(axis=(1, 2)) / 5.0
    hits[tied] = 5.0 / n[tied]
    hits[n < 5] = np.nan
    return {
        "ndcg5": ndcg(5),
        "ndcg10": ndcg(10),
        "hit5": hits,
        "scc": _row_corr(y, pred, mask)[0],
        "regret1": np.where(chosen, max_y[:, None] - y, 0.0).sum(1) / chosen.sum(1),
        "top1_acc": (chosen & (y == max_y[:, None])).sum(1) / chosen.sum(1),
    }


class MatrixValidationScorer:
    """Cache fold-local validation targets for repeated early-stopping checks."""

    def __init__(
        self,
        y_true: np.ndarray,
        obs_mask: np.ndarray,
        drug_ref_mean: np.ndarray,
        drug_ref_std: np.ndarray,
        *,
        min_cells_per_drug: int = 10,
        min_drugs_per_cell: int = 10,
    ) -> None:
        y = np.asarray(y_true, dtype=float)
        mask = np.array(obs_mask, dtype=bool, copy=True)
        mean = np.array(drug_ref_mean, dtype=float, copy=True)
        sd = np.asarray(drug_ref_std, dtype=float)
        if y.ndim != 2 or mask.shape != y.shape or not y.shape[1]:
            raise ValueError("Expected aligned cell x drug matrices")
        if min_cells_per_drug < 2 or min_drugs_per_cell < 2:
            raise ValueError("Evaluation thresholds must be at least two")
        if (
            mean.shape != (y.shape[1],)
            or sd.shape != mean.shape
            or not np.isfinite(mean).all()
            or not np.isfinite(sd).all()
            or (sd <= 0).any()
        ):
            raise ValueError("Invalid training-fold drug references")
        if not np.isfinite(y[mask]).all():
            raise ValueError("Non-finite observed validation pair")
        self.mask = mask
        self.mean = mean
        self.scale = np.maximum(sd, 1e-6)

        # Sort predictions at each call. The sorted positions already have known
        # centered ranks, except for ties among observed predictions.
        self.drugs = mask.sum(0) >= min_cells_per_drug
        self.drug_mask = mask.T[self.drugs]
        n_obs = self.drug_mask.sum(1, keepdims=True)
        self.center = (n_obs + 1.0) / 2
        y_ranks = stats.rankdata(np.where(self.drug_mask, y.T[self.drugs], np.inf), axis=1)
        self.truth_ranks = np.where(self.drug_mask, y_ranks - self.center, 0.0)
        self.truth_ss = np.einsum("ij,ij->i", self.truth_ranks, self.truth_ranks)
        self.positions = np.arange(y.shape[0]) < n_obs
        self.ranks = np.where(self.positions, np.arange(1, y.shape[0] + 1) - self.center, 0.0)

        self.cells = mask.sum(1) >= min_drugs_per_cell
        self.cell_mask = mask[self.cells]
        z = (y[self.cells] - mean) / self.scale
        z_min = np.where(self.cell_mask, z, np.inf).min(1)
        self.rel = np.where(self.cell_mask, z - np.minimum(z_min, 0)[:, None], 0.0)
        k = min(5, y.shape[1])
        self.discount = 1.0 / np.log2(np.arange(2, k + 2))
        self.idcg = (np.sort(self.rel, axis=1)[:, ::-1][:, :k] * self.discount).sum(1)
        n = self.cell_mask.sum(1)
        self.random_dcg = self.rel.sum(1) / n * ((np.arange(k) < n[:, None]) * self.discount).sum(1)

    def __call__(self, y_pred: np.ndarray) -> dict[str, float]:
        pred = np.asarray(y_pred, dtype=float)
        if pred.shape != self.mask.shape or not np.isfinite(pred[self.mask]).all():
            raise ValueError("Misaligned or non-finite validation prediction")
        drugs = np.where(self.drug_mask, pred.T[self.drugs], np.inf)
        order = np.argsort(drugs, axis=1)
        sorted_pred = np.take_along_axis(drugs, order, axis=1)
        tied = ((sorted_pred[:, 1:] == sorted_pred[:, :-1]) & self.positions[:, 1:]).any(1)
        ranks = self.ranks
        if tied.any():
            ranks = ranks.copy()
            average = stats.rankdata(sorted_pred[tied], axis=1)
            ranks[tied] = np.where(self.positions[tied], average - self.center[tied], 0.0)
        truth = np.take_along_axis(self.truth_ranks, order, axis=1)
        denom = np.sqrt(self.truth_ss * np.einsum("ij,ij->i", ranks, ranks))
        numer = np.einsum("ij,ij->i", truth, ranks)
        corr = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
        corr[self.truth_ss == 0] = np.nan

        z = (pred[self.cells] - self.mean) / self.scale
        pred_order = np.argsort(np.where(self.cell_mask, -z, np.inf), axis=1, kind="stable")[:, :5]
        dcg = (np.take_along_axis(self.rel, pred_order, axis=1) * self.discount).sum(1)
        constant = np.where(self.cell_mask, z, np.inf).min(1) == np.where(
            self.cell_mask, z, -np.inf
        ).max(1)
        dcg[constant] = self.random_dcg[constant]
        ndcg = np.divide(dcg, self.idcg, out=np.full_like(dcg, np.nan), where=self.idcg > 0)
        return {"per_drug_scc": _mean(corr), "z_centered_ndcg5": _mean(ndcg)}


def matrix_validation_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    obs_mask: np.ndarray,
    drug_ref_mean: np.ndarray,
    drug_ref_std: np.ndarray,
    *,
    min_cells_per_drug: int = 10,
    min_drugs_per_cell: int = 10,
) -> dict[str, float]:
    """Fast epoch validation with the same rules as the final long-table evaluator."""
    scorer = MatrixValidationScorer(
        y_true,
        obs_mask,
        drug_ref_mean,
        drug_ref_std,
        min_cells_per_drug=min_cells_per_drug,
        min_drugs_per_cell=min_drugs_per_cell,
    )
    return scorer(y_pred)


def regression_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    drug_ids: np.ndarray | None = None,
    *,
    min_cells_per_drug: int = 10,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Calibration for aligned arrays. Matrix columns identify drugs by default.

    Within-drug Spearman is an unweighted mean across eligible drugs. Constant
    uncertainty receives zero and constant absolute error has undefined SCC.
    Flat arrays without IDs get a missing within-drug estimate, never a global proxy.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ys = np.asarray(y_std, dtype=np.float64)
    if yt.shape != yp.shape or yt.shape != ys.shape or yt.ndim not in (1, 2):
        raise ValueError("Expected aligned vector or matrix calibration inputs")
    if min_cells_per_drug < 2 or eps <= 0:
        raise ValueError("Invalid calibration threshold or numerical floor")
    if yt.ndim == 2 and drug_ids is None:
        drug_ids = np.arange(yt.shape[1])
    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(ys)
    if drug_ids is not None:
        drug_ids = np.asarray(drug_ids)
        if drug_ids.shape not in (yt.shape, (yt.shape[-1],)):
            raise ValueError("Drug IDs must align with observations or matrix columns")
        drug_ids = np.broadcast_to(drug_ids, yt.shape)[mask]
    yt, yp, ys = yt[mask], yp[mask], np.maximum(ys[mask], eps)
    abs_err = np.abs(yt - yp)
    within = np.empty(0)
    constant = np.empty(0, dtype=bool)
    if drug_ids is not None:
        _, idx, keep = _packed_rows(drug_ids, min_cells_per_drug)
        within, constant = _row_corr(abs_err[idx], ys[idx], keep)
    return {
        "gaussian_nll": _mean(0.5 * np.log(2.0 * np.pi * ys**2) + 0.5 * (abs_err / ys) ** 2),
        "picp_90": _mean(abs_err <= 1.6448536 * ys),
        "picp_95": _mean(abs_err <= 1.9599640 * ys),
        "err_unc_spearman": _safe_spearman(abs_err, ys)[0],
        "within_drug_err_unc_spearman": _mean(within),
        "n_within_drug_eval": int(np.isfinite(within).sum()),
        "n_constant_uncertainty_drugs": int(constant.sum()),
        "mean_std": _mean(ys),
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
    require_train_refs: bool = False,
) -> dict[str, Any]:
    """Evaluate one prediction table with matched mean-only and z-score rankings.

    Stage 4 sets require_train_refs=True, enforcing complete training references,
    positive drug scales and unique cell-drug pairs. For older exploratory callers
    only, a missing mean uses the flagged empirical mean. Without drug standard
    deviations the z-score metrics are undefined. Legacy centered keys select
    z-scores if supplied, otherwise mean residuals.
    """
    if min_cells_per_drug < 2 or min_drugs_per_cell < 2:
        raise ValueError("Evaluation thresholds must be at least two")
    if require_train_refs and (drug_ref_mean is None or drug_ref_std is None):
        raise ValueError("Stage 4 requires training-fold drug means and standard deviations")
    cols = [cell_col, drug_col, y_true_col, y_pred_col]
    if y_std_col is not None and (require_train_refs or y_std_col in frame.columns):
        cols.append(y_std_col)
    sub = frame[cols]
    if (strict_finite or require_train_refs) and not np.isfinite(
        sub[y_pred_col].to_numpy(float)
    ).all():
        raise ValueError("Non-finite predictions in evaluate_predictions")
    valid = sub.dropna(subset=[cell_col, drug_col, y_true_col, y_pred_col])
    if require_train_refs and valid.duplicated([cell_col, drug_col]).any():
        raise ValueError("Duplicate cell-drug pair in fold")
    if require_train_refs and y_std_col is not None:
        sigma = valid[y_std_col].to_numpy(float)
        if not np.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError("Non-finite or non-positive uncertainty")
    if not np.isfinite(valid[y_true_col].to_numpy(float)).all():
        raise ValueError("Non-finite observed responses")
    if not strict_finite:
        valid = valid[np.isfinite(valid[y_pred_col].to_numpy(float))]
    yt = valid[y_true_col].to_numpy(dtype=np.float64)
    yp = valid[y_pred_col].to_numpy(dtype=np.float64)
    drugs = valid[drug_col].astype(str)
    cells = valid[cell_col].astype(str)
    # Only legacy tiny fixtures get the automatic relaxation. Production is explicit.
    if not require_train_refs and min_cells_per_drug == 10 and cells.nunique() < 10:
        min_cells_per_drug = 2

    def reference(values: Mapping[str, float]) -> np.ndarray:
        ref = drugs.map({str(k): float(v) for k, v in values.items()}).to_numpy(float)
        if not np.isfinite(ref).all():
            raise ValueError("Missing or non-finite training-fold drug reference")
        return ref

    if drug_ref_mean is None:
        mu = valid.groupby(drug_col)[y_true_col].transform("mean").to_numpy(float)
    else:
        mu = reference(drug_ref_mean)
    sd = None if drug_ref_std is None else reference(drug_ref_std)
    if sd is not None and require_train_refs and (sd <= 0).any():
        raise ValueError("Non-positive training-fold drug standard deviation")

    err = yt - yp
    ss_tot = float(np.sum((yt - yt.mean()) ** 2)) if yt.size else 0.0
    result: dict[str, Any] = {
        "n_pairs": int(yt.size),
        "centered_ref_source": "train_fold" if drug_ref_mean is not None else "eval_empirical",
        "global_rmse": float(np.sqrt(_mean(err**2))),
        "global_mae": _mean(np.abs(err)),
        "global_r2": float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 0 else float("nan"),
        "global_pcc": _safe_pearson(yt, yp)[0],
        "global_scc": _safe_spearman(yt, yp)[0],
    }
    ids, idx, mask = _packed_rows(drugs.to_numpy(), min_cells_per_drug)
    scc, const = _row_corr(yt[idx], yp[idx], mask)
    pcc, _ = _row_corr(yt[idx], yp[idx], mask, rank=False)
    rmse = np.sqrt(np.where(mask, err[idx] ** 2, 0.0).sum(1) / mask.sum(1))
    ok = np.isfinite(scc)
    result.update(
        n_drugs_eval=int(ok.sum()),
        n_constant_pred_drugs=int(const.sum()),
        per_drug_scc=_mean(scc),
        per_drug_pcc=_mean(pcc[ok]),
        per_drug_rmse=_mean(rmse[ok]),
        per_drug_detail={
            str(ids[i]): {
                "scc": float(scc[i]),
                "pcc": float(pcc[i]),
                "rmse": float(rmse[i]),
                "n": int(mask[i].sum()),
            }
            for i in np.flatnonzero(ok)
        },
    )
    ids, idx, mask = _packed_rows(cells.to_numpy(), min_drugs_per_cell)
    raw = _ranking_rows(yt[idx], yp[idx], mask)
    mean = _ranking_rows((yt - mu)[idx], (yp - mu)[idx], mask)
    if sd is None:
        z = {k: np.full(len(ids), np.nan) for k in mean}
    else:
        scale = np.maximum(sd, 1e-6)
        z = _ranking_rows(((yt - mu) / scale)[idx], ((yp - mu) / scale)[idx], mask)

    def centered(data: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            "centered_ndcg5": data["ndcg5"],
            "centered_ndcg10": data["ndcg10"],
            "personalized_hit5": data["hit5"],
            "centered_cell_scc": data["scc"],
            "centered_regret1": data["regret1"],
        }

    legacy = z if sd is not None else mean
    personalized = {
        **centered(legacy),
        **{f"mean_{k}": v for k, v in centered(mean).items()},
        **{f"z_{k}": v for k, v in centered(z).items()},
    }
    result.update({k: _mean(v) for k, v in personalized.items()})
    result.update({f"per_cell_{k}": _mean(raw[k]) for k in ("ndcg5", "ndcg10", "hit5", "scc")})
    result["raw_regret1"] = _mean(raw["regret1"])
    result["raw_top1_acc"] = _mean(raw["top1_acc"])
    result["n_cells_eval"] = len(ids)
    detail = {**raw, **personalized, "centered_scc": legacy["scc"]}
    result["per_cell_detail"] = {
        str(cell_id): {**{k: float(v[i]) for k, v in detail.items()}, "n": int(mask[i].sum())}
        for i, cell_id in enumerate(ids)
    }
    if y_std_col is not None and y_std_col in valid.columns:
        result["calibration"] = regression_calibration_metrics(
            yt,
            yp,
            valid[y_std_col].to_numpy(float),
            drug_ids=drugs.to_numpy(),
            min_cells_per_drug=min_cells_per_drug,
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
