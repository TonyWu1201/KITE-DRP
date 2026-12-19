"""Validation-only scale calibration for the central 90% prediction interval.

The unshrunk single-view order statistic uses the split-conformal finite-sample
rank. Repeated views share one source group's mass. Pooling, shrinkage and
isotonic smoothing are empirical calibration steps, so the resulting per-drug
and per-view coverage must be measured on held-out data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import isotonic_regression

from kite_drp.v2.distill.statistics import _codes

_METHOD = "grouped_split_conformal_shrinkage_v1"
_Z90 = 1.6448536  # same central Gaussian interval as regression_calibration_metrics
_N_BUCKETS = 5
_PRIOR_GROUPS = 10


def validation_groups(
    val_idx: np.ndarray, canonical_source_groups: Sequence, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Divide validation groups into early stopping (~2/3) and calibration (~1/3)."""
    idx = np.asarray(val_idx)
    groups = np.asarray(canonical_source_groups, dtype=object)
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or groups.ndim != 1
        or (idx < 0).any()
        or (idx >= len(groups)).any()
        or np.unique(idx).size != idx.size
    ):
        raise ValueError("Invalid or duplicate validation indices")
    # Only read IDs belonging to this validation fold. Never draw from train or test.
    codes, n = _codes(groups[idx], len(idx), "canonical_source_group")
    if n < 2:
        raise ValueError("Early stopping and calibration need at least two validation groups")
    cal_groups = np.random.default_rng(seed).permutation(n)[: max(1, round(n / 3))]
    is_cal = np.isin(codes, cal_groups)
    return idx[~is_cal], idx[is_cal]


def _missing(values: int | np.ndarray, n: int) -> np.ndarray:
    counts = np.asarray(values)
    if counts.ndim == 0:
        counts = np.full(n, counts)
    if (
        counts.shape != (n,)
        or counts.dtype.kind not in "iu"
        or ((counts < 0) | (counts >= _N_BUCKETS)).any()
    ):
        raise ValueError("Missing-block counts must be integers in [0, 4] aligned with rows")
    return counts


def _quantile(scores: np.ndarray, groups: np.ndarray) -> tuple[float, int]:
    """Equal-mass cluster quantile with rank ceil(0.90 * (G+1)).

    For fewer than nine groups the corrected rank exceeds G. The finite fallback
    is the pooled maximum, explicitly indicated by the saved group counts.
    """
    _, index, size = np.unique(groups, return_inverse=True, return_counts=True)
    g = len(size)
    rank = min(g, (9 * (g + 1) + 9) // 10)
    if g == len(scores):
        return float(np.partition(scores, rank - 1)[rank - 1]), g
    # A group represented by k rows contributes k copies of weight 1/k, including
    # the two different three-missing-block views of the same cell.
    order = np.argsort(scores)
    cumulative = np.cumsum(1.0 / size[index[order]])
    pos = np.searchsorted(cumulative, rank - 1e-12 * g)
    return float(scores[order[min(pos, len(order) - 1)]]), g


@dataclass(frozen=True)
class Calibration:
    """Nondecreasing scale table indexed by missing count and drug position."""

    scales: np.ndarray
    group_counts: np.ndarray
    drug_group_counts: np.ndarray
    pool_scales: np.ndarray

    def __post_init__(self) -> None:
        scales = np.array(self.scales, dtype=np.float64, copy=True)
        counts = np.array(self.group_counts, copy=True)
        drug_counts = np.array(self.drug_group_counts, copy=True)
        pool = np.array(self.pool_scales, dtype=np.float64, copy=True)
        if (
            scales.ndim != 2
            or scales.shape[0] != _N_BUCKETS
            or scales.shape[1] == 0
            or not np.isfinite(scales).all()
            or np.any(scales <= 0)
            or np.any(np.diff(scales, axis=0) < 0)
        ):
            raise ValueError("Expected a positive, finite, nondecreasing 5 x drug scale table")
        if (
            counts.shape != (_N_BUCKETS,)
            or drug_counts.shape != scales.shape
            or pool.shape != counts.shape
            or counts.dtype.kind not in "iu"
            or drug_counts.dtype.kind not in "iu"
            or not np.any(counts)
            or np.any(counts < 0)
            or np.any(drug_counts < 0)
            or np.any(drug_counts > counts[:, None])
            or not np.isfinite(pool).all()
            or np.any(pool < 0)
            or np.any(pool[counts == 0] != 0.0)
        ):
            raise ValueError("Invalid calibration support counts or pooled scales")
        for name, arr in (
            ("scales", scales),
            ("group_counts", counts),
            ("drug_group_counts", drug_counts),
            ("pool_scales", pool),
        ):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    def apply(self, raw_sigma: np.ndarray, missing_count: int | np.ndarray = 0) -> np.ndarray:
        """Return a calibrated standard deviation, not the 90% interval half-width."""
        sigma = np.asarray(raw_sigma, dtype=np.float64)
        if sigma.ndim not in (1, 2) or sigma.shape[-1] != self.scales.shape[1]:
            raise ValueError("Sigma must match the calibrated drug order and width")
        if not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError("Expected finite positive raw standard deviations")
        n = len(sigma) if sigma.ndim == 2 else 1
        scale = self.scales[_missing(missing_count, n)]
        calibrated = sigma * scale.reshape(sigma.shape)
        if not np.isfinite(calibrated).all() or np.any(calibrated <= 0):
            raise ValueError("Invalid calibrated standard deviation")
        return calibrated

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": _METHOD,
            "coverage": 0.9,
            "z90": _Z90,
            "prior_groups": _PRIOR_GROUPS,
            "scales": self.scales.tolist(),
            "group_counts": self.group_counts.tolist(),
            "drug_group_counts": self.drug_group_counts.tolist(),
            "pool_scales": self.pool_scales.tolist(),
            "coverage_note": (
                "Equal source-group weights, rank ceil(0.90*(G+1)), pooled fallback "
                "for G<9, then drug shrinkage and isotonic smoothing. Coverage is "
                "empirical. Multiple views of a group do not increase G."
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Calibration:
        if (
            data.get("method") != _METHOD
            or data.get("coverage") != 0.9
            or data.get("z90") != _Z90
            or data.get("prior_groups") != _PRIOR_GROUPS
        ):
            raise ValueError("Incompatible calibration method or coverage settings")
        try:
            return cls(
                scales=data["scales"],
                group_counts=data["group_counts"],
                drug_group_counts=data["drug_group_counts"],
                pool_scales=data["pool_scales"],
            )
        except KeyError as exc:
            raise ValueError(f"Missing calibration field {exc}") from exc


def fit_calibration(
    y: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    raw_sigma: np.ndarray,
    groups: Sequence,
    *,
    missing_counts: np.ndarray | None = None,
) -> Calibration:
    """Fit exclusively on calibration rows. Concatenate repeated views along rows.

    A drug with insufficient independent support borrows its bucket's pooled
    quantile. Otherwise it borrows ten groups of prior strength. Weighted
    isotonic regression is followed by linear interpolation of missing buckets
    and constant extrapolation. A single observed bucket gives a fixed scale.
    """
    truth, mu, sigma = (np.asarray(a, dtype=np.float64) for a in (y, pred, raw_sigma))
    obs = np.asarray(mask)
    if (
        truth.ndim != 2
        or truth.shape != mu.shape
        or truth.shape != sigma.shape
        or obs.shape != truth.shape
    ):
        raise ValueError("Calibration requires aligned cell x drug arrays")
    if not np.isin(obs, (0, 1)).all() or not obs.any():
        raise ValueError("Expected a nonempty binary calibration observation mask")
    obs = obs.astype(bool)
    if not all(np.isfinite(a[obs]).all() for a in (truth, mu, sigma)) or (sigma[obs] <= 0).any():
        raise ValueError("Non-finite calibration pair or non-positive standard deviation")
    n, d = truth.shape
    source, _ = _codes(groups, n, "canonical_source_group")
    buckets = _missing(0 if missing_counts is None else missing_counts, n)
    scores = np.zeros_like(truth)
    scores[obs] = np.abs(truth[obs] - mu[obs]) / (_Z90 * sigma[obs])
    counts = np.zeros(_N_BUCKETS, dtype=int)
    support = np.zeros((_N_BUCKETS, d), dtype=int)
    pool = np.zeros(_N_BUCKETS)
    scales = np.zeros_like(support, dtype=float)
    for m in np.unique(buckets[obs.any(1)]):
        present = obs & (buckets == m)[:, None]
        i, j = np.nonzero(present)
        pool[m], counts[m] = _quantile(scores[i, j], source[i])
        scales[m] = pool[m]
        for drug in np.flatnonzero(present.any(0)):
            rows = present[:, drug]
            local, g = _quantile(scores[rows, drug], source[rows])
            support[m, drug] = g
            if g >= 9:
                scales[m, drug] = (g * local + _PRIOR_GROUPS * pool[m]) / (g + _PRIOR_GROUPS)
    seen = np.flatnonzero(counts)
    for drug in range(d):
        fitted = isotonic_regression(
            scales[seen, drug], weights=support[seen, drug] + _PRIOR_GROUPS
        ).x
        scales[:, drug] = np.interp(np.arange(_N_BUCKETS), seen, fitted)
    return Calibration(np.maximum(scales, 1e-6), counts, support, pool)
