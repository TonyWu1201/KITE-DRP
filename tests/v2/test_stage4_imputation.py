"""Tests for the two-stage low-cost -> FullGE -> drug response control."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from kite_drp.v2.baselines import _dual_kernel_ridge_predict
from kite_drp.v2.distill.imputation import ClassicalImputation, fit_classical_imputation
from kite_drp.v2.student_inputs import _fit_standardize


@pytest.fixture
def data() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(8)
    x = rng.normal(size=(26, 8)).astype(np.float32)
    x[:, -1] = 1
    ge = x @ rng.normal(size=(8, 84)).astype(np.float32)
    ge[:, 1] = 3
    y = rng.uniform(size=(len(x), 7)).astype(np.float32)
    mask = rng.uniform(size=y.shape) > 0.2
    idx = rng.permutation(len(x))[:18]
    mask[:, :2] = False
    mask[idx[:4], 1] = True
    y[~mask] = np.nan
    return x, ge, y, mask, idx


@pytest.mark.parametrize("genes", [[], [3, 5, 1]])
def test_matches_independent_ridge_and_preserves_observations(
    data: tuple[np.ndarray, ...], genes: list[int]
) -> None:
    x, ge, y, mask, train = data
    held = np.setdiff1d(np.arange(len(x)), train)
    x = np.column_stack([x, ge[:, genes]])
    m = fit_classical_imputation(
        x, ge, y, mask, train, observed_gene_idx=np.asarray(genes, dtype=np.int64)
    )
    x64 = x.astype(np.float64)
    x_scale = x64[train].std(axis=0, ddof=1)
    x_z = (x64 - x64[train].mean(axis=0)) / np.where(x_scale > 1e-6, x_scale, 1.0)
    ge_z, mean, sd = _fit_standardize(ge, train)
    pred_z = Ridge(alpha=100.0).fit(x_z[train], ge_z[train]).predict(x_z[held])
    pred_z[:, genes] = ge_z[held][:, genes]
    imputed = m.impute(x[held])
    np.testing.assert_allclose(imputed, pred_z * sd + mean, atol=2e-6)
    np.testing.assert_array_equal(imputed[:, genes], ge[held][:, genes])
    expected = _dual_kernel_ridge_predict(ge_z[train], y[train], mask[train], pred_z, alpha=5000.0)
    np.testing.assert_allclose(m.predict(x[held]), expected, atol=2e-7)
    full = _dual_kernel_ridge_predict(ge_z[train], y[train], mask[train], ge_z[held], alpha=5000.0)
    np.testing.assert_allclose(m.predict_full_ge(ge[held]), full, atol=2e-7)
    assert np.all(expected[:, 0] == 0.5)
    np.testing.assert_allclose(expected[:, 1], y[train[:4], 1].mean(), atol=1e-7)
    recovered = ClassicalImputation(**m.state_dict())
    np.testing.assert_array_equal(recovered.predict(x[held]), m.predict(x[held]))


def test_no_holdout_data_can_change_fitted_state(data: tuple[np.ndarray, ...]) -> None:
    x, ge, y, mask, train = data
    original = fit_classical_imputation(*data)
    held = np.setdiff1d(np.arange(len(x)), train)
    x[held], ge[held], y[held], mask[held] = np.nan, np.inf, -1.0, True
    changed = fit_classical_imputation(x, ge, y, mask, train)
    for name, value in original.state_dict().items():
        assert value.tobytes() == changed.state_dict()[name].tobytes()


def test_refuse_misalignment_and_invalid_training_input(data: tuple[np.ndarray, ...]) -> None:
    x, ge, y, mask, train = data
    with pytest.raises(ValueError, match="observed_gene_idx"):
        fit_classical_imputation(*data, observed_gene_idx=np.array([5, 4]))
    for invalid in (np.array([-1, 0]), train.astype(float), np.array([1, 1])):
        with pytest.raises(ValueError, match="train_idx"):
            fit_classical_imputation(x, ge, y, mask, invalid)
    with pytest.raises(ValueError, match="alphas"):
        fit_classical_imputation(*data, imputation_alpha=0)
    with pytest.raises(ValueError, match="shapes"):
        fit_classical_imputation(x, ge, y, mask[:, 1:], train)
    ge[train[0], 5] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        fit_classical_imputation(*data)
