"""Validation isolation, finite-sample scale and missing-view calibration contracts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from kite_drp.v2.distill.calibration import Calibration, fit_calibration, validation_groups
from kite_drp.v2.metrics import regression_calibration_metrics

Z90 = 1.6448536


def test_validation_groups_are_disjoint_repeatable_and_unaffected_by_other_folds() -> None:
    groups = np.repeat(np.arange(20), 2)
    val = np.arange(4, 34)
    stop, cal = validation_groups(val, groups, seed=17)
    assert np.unique(groups[cal]).size == 5
    assert np.unique(groups[stop]).size == 10
    assert set(groups[stop]).isdisjoint(groups[cal])
    np.testing.assert_array_equal(np.sort(np.r_[stop, cal]), val)
    groups[:4] = 88
    groups[34:] = 99
    stop2, cal2 = validation_groups(val[::-1], groups, seed=17)
    np.testing.assert_array_equal(stop2, stop[::-1])
    np.testing.assert_array_equal(cal2, cal[::-1])


@pytest.mark.parametrize("idx", [[0, 0], [0, 1], [0, 4], [-1, 1], [1, 2.5]])
def test_validation_requires_real_distinct_groups(idx: list) -> None:
    with pytest.raises(ValueError):
        validation_groups(np.asarray(idx), ["a", "a", "b"])


def _one_drug(scores: np.ndarray, groups: np.ndarray, missing=None) -> Calibration:
    y = np.asarray(scores)[:, None] * Z90
    return fit_calibration(
        y,
        np.ones_like(y, bool),
        np.zeros_like(y),
        np.ones_like(y),
        groups,
        missing_counts=missing,
    )


def test_finite_sample_order_statistic_and_cluster_weighting() -> None:
    scores = np.arange(1, 20)
    groups = np.arange(len(scores))
    cal = _one_drug(scores, groups)
    # ceil(0.90 * (19 + 1)) = 18. An interpolating sample percentile would differ.
    np.testing.assert_allclose(cal.scales, 18.0)
    np.testing.assert_array_equal(cal.group_counts, [19, 0, 0, 0, 0])
    expanded = np.r_[groups, np.full(40, 18)]
    duplicate = _one_drug(scores[expanded], groups[expanded])
    np.testing.assert_allclose(duplicate.scales, cal.scales)
    np.testing.assert_array_equal(duplicate.group_counts, cal.group_counts)
    sigma = cal.apply(np.ones((19, 1)))
    actual = regression_calibration_metrics(scores[:, None] * Z90, np.zeros_like(sigma), sigma)
    assert actual["picp_90"] == pytest.approx(18 / 19)


def test_shared_three_missing_bucket_isotonic_fit_and_missing_bin_interpolation() -> None:
    groups = np.tile(np.arange(19), 5)
    missing = np.repeat([0, 1, 3, 3, 4], 19)
    scores = np.repeat([1.0, 3.0, 1.0, 2.0, 4.0], 19)
    cal = _one_drug(scores, groups, missing)
    np.testing.assert_array_equal(cal.group_counts, [19, 19, 0, 19, 19])
    np.testing.assert_allclose(cal.pool_scales, [1.0, 3.0, 0.0, 2.0, 4.0])
    # Adjacent violators 3 and 2 pool to 2.5. Bucket 2 interpolates between them.
    np.testing.assert_allclose(cal.scales[:, 0], [1.0, 2.5, 2.5, 2.5, 4.0])
    sigma = np.arange(1, 6)[:, None]
    applied = cal.apply(sigma, missing_count=np.arange(5))
    assert (np.diff(applied, axis=0) > 0).all()
    for m in range(5):
        np.testing.assert_array_equal(applied[m], cal.apply(sigma[m], m))
    # Also check a genuinely unobserved bucket with distinct neighbor scales.
    monotone = _one_drug(np.repeat([1, 3], 19), groups[:38], np.repeat([1, 3], 19))
    np.testing.assert_allclose(monotone.scales[:, 0], [1, 1, 2, 3, 3])


def test_sparse_drugs_borrow_only_observed_bucket_and_masked_targets_are_ignored() -> None:
    y = np.ones((19, 3)) * Z90
    y[:, 1] *= 9
    obs = np.ones_like(y, dtype=bool)
    obs[2:, 1] = False
    obs[:, 2] = False
    pred, sigma = np.zeros_like(y), np.ones_like(y)
    a = fit_calibration(y, obs, pred, sigma, np.arange(19))
    y[~obs] = np.nan
    pred[~obs] = 1e20
    sigma[~obs] = 0.0
    b = fit_calibration(y, obs, pred, sigma, np.arange(19))
    assert a.to_dict() == b.to_dict()
    np.testing.assert_array_equal(a.drug_group_counts[0], [19, 2, 0])
    np.testing.assert_allclose(a.scales, 1.0)
    # Perfect calibration residuals can never yield a zero predictive scale.
    assert (_one_drug(np.zeros(3), np.arange(3)).scales > 0).all()


def test_json_round_trip_and_invalid_scale_rejection() -> None:
    cal = _one_drug(np.arange(1, 21), np.arange(20))
    state = json.loads(json.dumps(cal.to_dict(), allow_nan=False))
    restored = Calibration.from_dict(state)
    np.testing.assert_array_equal(restored.scales, cal.scales)
    with pytest.raises(ValueError):
        restored.scales[0, 0] = 2.0
    with pytest.raises(ValueError, match="Incompatible"):
        Calibration.from_dict({**state, "coverage": 0.95})
    with pytest.raises(ValueError, match="nondecreasing"):
        Calibration.from_dict({**state, "scales": [[2], [1], [2], [2], [3]]})
    with pytest.raises(ValueError, match="width"):
        cal.apply(np.ones((4, 3)))
    with pytest.raises(ValueError, match="positive"):
        cal.apply(np.zeros((4, 1)))
    for counts in (5, -1, 0.5, np.arange(3)):
        with pytest.raises(ValueError, match="integers"):
            cal.apply(np.ones((4, 1)), missing_count=counts)


def test_invalid_calibration_inputs_fail_closed() -> None:
    y = np.ones((3, 2))
    with pytest.raises(ValueError, match="observation mask"):
        fit_calibration(y, np.zeros_like(y), y, y, np.arange(3))
    with pytest.raises(ValueError, match="non-positive"):
        fit_calibration(y, y, y, -y, np.arange(3))
    with pytest.raises(ValueError, match="canonical_source_group"):
        fit_calibration(y, y, y, y, ["g1", np.nan, "g2"])
    with pytest.raises(ValueError, match="aligned"):
        fit_calibration(y, y, y, y[:2], np.arange(3))
