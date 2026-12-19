"""Training-fold Ridge imputation followed by the frozen Stage 2 FullGE predictor."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from kite_drp.v2.student_inputs import _fit_standardize


def _solve(kernel: np.ndarray, rhs: np.ndarray, alpha: float) -> np.ndarray:
    """Solve an independent positive-definite Ridge system in sample space."""
    kernel[np.diag_indices_from(kernel)] += alpha
    return cho_solve(cho_factor(kernel, check_finite=False), rhs, check_finite=False)


def _response_head(
    z: np.ndarray, y: np.ndarray, mask: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Match baselines._dual_kernel_ridge_predict, retaining fitted coefficients."""
    kernel = z @ z.T
    intercept = np.full(y.shape[1], 0.5, dtype=np.float64)
    dual = np.zeros(y.shape, dtype=np.float64)
    for d, observed in enumerate(mask.T):
        target = y[observed, d].astype(np.float64)
        if target.size:
            intercept[d] = target.mean()
        if target.size >= 5:
            dual[observed, d] = _solve(
                kernel[np.ix_(observed, observed)], target - intercept[d], alpha
            )
    return intercept, dual


@dataclass(frozen=True)
class ClassicalImputation:
    """Two frozen linear regressors with separate training-only standardizers.

    The first stage keeps its dual factorization. This avoids storing a dense
    low-cost-by-transcriptome coefficient matrix for every fold. The response
    head always fits true, observed training GE and observed drug labels.
    """

    low_mean: np.ndarray
    low_scale: np.ndarray
    low_train_z: np.ndarray
    low_inverse: np.ndarray
    ge_mean: np.ndarray
    ge_scale: np.ndarray
    ge_train_z: np.ndarray
    observed_gene_idx: np.ndarray
    response_intercept: np.ndarray
    response_dual: np.ndarray
    imputation_alpha: float
    response_alpha: float

    def state_dict(self) -> dict[str, np.ndarray]:
        """Expose all fitted quantities for numerical audits or NPZ persistence."""
        return {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}

    def impute(self, x_low: np.ndarray) -> np.ndarray:
        """Predict raw GE and copy the measured RNA channels without shrinkage."""
        x = np.asarray(x_low, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.low_mean.size or not np.isfinite(x).all():
            raise ValueError("Expected a finite low-cost matrix with the training feature order")
        z = (x - self.low_mean) / self.low_scale
        weights = (z @ self.low_train_z.T) @ self.low_inverse
        # Fit an unpenalized intercept for every output without forming G x G.
        weights += (1 - weights.sum(axis=1, keepdims=True)) / weights.shape[1]
        ge = (weights @ self.ge_train_z) * self.ge_scale + self.ge_mean
        if self.observed_gene_idx.size:
            ge[:, self.observed_gene_idx] = x[:, -self.observed_gene_idx.size :]
        return ge

    def predict_full_ge(self, ge: np.ndarray) -> np.ndarray:
        """Apply only the frozen response head, useful for Stage 2 parity checks."""
        ge = np.asarray(ge, dtype=np.float64)
        if ge.ndim != 2 or ge.shape[1] != self.ge_mean.size or not np.isfinite(ge).all():
            raise ValueError("Expected a finite GE matrix with the training gene order")
        z = np.divide(
            ge - self.ge_mean, self.ge_scale, out=np.zeros_like(ge), where=self.ge_scale > 1e-6
        )
        out = self.response_intercept + (z @ self.ge_train_z.T) @ self.response_dual
        return np.clip(out, 0, 1).astype(np.float32)

    def predict(self, x_low: np.ndarray) -> np.ndarray:
        """Use only low-cost inputs at inference."""
        return self.predict_full_ge(self.impute(x_low))


def fit_classical_imputation(
    x_low: np.ndarray,
    ge: np.ndarray,
    y: np.ndarray,
    obs_mask: np.ndarray,
    train_idx: np.ndarray,
    *,
    imputation_alpha: float = 100.0,
    response_alpha: float = 5000.0,
    observed_gene_idx: np.ndarray | None = None,
) -> ClassicalImputation:
    """Fit both stages strictly on train_idx of global-axis arrays.

    The final K columns of x_low, if present, must be the raw measured RNA
    channels in observed_gene_idx order. Pass no indices for DNA-only inputs.
    The default response regularization is Stage 2's Ridge_FullGE coefficient.
    """
    idx = np.asarray(train_idx)
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or idx.size < 2
        or np.unique(idx).size != idx.size
        or np.any(idx < 0)
        or np.any(idx >= len(ge))
    ):
        raise ValueError("Invalid train_idx for classical imputation")
    if (
        any(m.ndim != 2 or m.shape[0] != len(ge) or not m.shape[1] for m in (ge, x_low, y))
        or obs_mask.dtype.kind != "b"
        or obs_mask.shape != y.shape
    ):
        raise ValueError("Inconsistent input, label or observation mask shapes")
    if not all(np.isfinite(a) and a > 0 for a in (imputation_alpha, response_alpha)):
        raise ValueError("Ridge alphas must be finite and positive")
    x, g = x_low[idx].astype(np.float64), ge[idx]
    labels, mask = y[idx], obs_mask[idx]
    if not all(np.isfinite(m).all() for m in (x, g, labels[mask])):
        raise ValueError("Non-finite training data or observed labels")
    measured = (
        np.array([], dtype=np.int64) if observed_gene_idx is None else np.asarray(observed_gene_idx)
    )
    if measured.size and (
        measured.ndim != 1
        or measured.dtype.kind not in "iu"
        or np.unique(measured).size != measured.size
        or np.any(measured < 0)
        or np.any(measured >= g.shape[1])
        or measured.size > x.shape[1]
        or not np.array_equal(g[:, measured], x[:, -measured.size :])
    ):
        raise ValueError("Measured RNA columns do not match observed_gene_idx in raw GE order")

    mean = x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    scale = np.where(sd > 1e-6, sd, 1.0)
    low_z = (x - mean) / scale
    inverse = _solve(low_z @ low_z.T, np.eye(len(idx)), imputation_alpha)
    ge_z, ge_mean, ge_sd = _fit_standardize(g, np.arange(len(idx)))
    ge_z = ge_z.astype(np.float64)
    bias, dual = _response_head(ge_z, labels, mask, response_alpha)
    return ClassicalImputation(
        mean,
        scale,
        low_z,
        inverse,
        ge_mean,
        ge_sd,
        ge_z,
        measured.astype(np.int64),
        bias,
        dual,
        imputation_alpha,
        response_alpha,
    )
