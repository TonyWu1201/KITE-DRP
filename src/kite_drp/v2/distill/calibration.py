"""Fold-internal split-conformal uncertainty calibration for heteroscedastic students."""

from __future__ import annotations

import math

import numpy as np


def split_conformal_scale(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    coverage: float = 0.9,
) -> float:
    """Scalar normalized-residual quantile for ``mu ± scale * sigma`` intervals."""
    if not 0.5 <= coverage < 1.0:
        raise ValueError("coverage must be in [0.5, 1)")
    yt = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(mu, dtype=np.float64)
    sd = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    valid = np.isfinite(yt) & np.isfinite(pred) & np.isfinite(sd) & (sd > 0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    scores = np.abs(yt[valid] - pred[valid]) / sd[valid]
    n = scores.size
    if n < 2:
        return 1.0
    level = min(1.0, math.ceil((n + 1) * coverage) / n)
    q = float(np.quantile(scores, level, method="higher"))
    if not math.isfinite(q) or q <= 0.0:
        return 1.0
    return float(np.clip(q, 0.05, 100.0))


def fit_missing_bucket_scales(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    missing_count: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    coverage: float = 0.9,
    n_buckets: int = 3,
) -> list[float]:
    """Fit per-missing-block-count conformal multipliers and enforce non-decreasing scale."""
    if n_buckets < 1:
        raise ValueError("n_buckets must be >= 1")
    counts = np.asarray(missing_count, dtype=np.int64)
    if counts.ndim != 1 or counts.shape[0] != np.asarray(mu).shape[0]:
        raise ValueError("missing_count must have one entry per cell")
    buckets = np.clip(counts, 0, n_buckets - 1)
    global_scale = split_conformal_scale(y_true, mu, sigma, mask=mask, coverage=coverage)
    scales: list[float] = []
    for bucket in range(n_buckets):
        cell_rows = buckets == bucket
        if not np.any(cell_rows):
            scales.append(global_scale)
            continue
        bucket_mask = None if mask is None else np.asarray(mask, dtype=bool)[cell_rows]
        scales.append(
            split_conformal_scale(
                np.asarray(y_true)[cell_rows],
                np.asarray(mu)[cell_rows],
                np.asarray(sigma)[cell_rows],
                mask=bucket_mask,
                coverage=coverage,
            )
        )
    return np.maximum.accumulate(np.asarray(scales, dtype=np.float64)).astype(float).tolist()


def apply_calibration(sigma: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("scale must be finite and positive")
    return np.asarray(sigma, dtype=np.float64) * float(scale)


def apply_missing_bucket_scales(
    sigma: np.ndarray,
    missing_count: np.ndarray,
    scales: list[float] | tuple[float, ...],
) -> np.ndarray:
    """Apply cell-level multipliers (rows = cells, columns = drugs)."""
    if sigma.ndim != 2 or np.asarray(missing_count).shape[0] != sigma.shape[0]:
        raise ValueError("sigma must be (n_cells, n_drugs) and missing_count one per cell")
    scale_arr = np.asarray(scales, dtype=np.float64)
    if scale_arr.ndim != 1 or scale_arr.size < 1 or (scale_arr <= 0).any():
        raise ValueError("scales must be a non-empty positive vector")
    bucket = np.clip(np.asarray(missing_count, dtype=np.int64), 0, scale_arr.size - 1)
    return np.asarray(sigma, dtype=np.float64) * scale_arr[bucket][:, None]
