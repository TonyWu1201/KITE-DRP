"""Independent scalar checks for Stage 4's matrix metrics and grouped inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from kite_drp.v2.metrics import (
    MatrixValidationScorer,
    benjamini_hochberg_fdr,
    evaluate_predictions,
    matrix_validation_scores,
    ndcg_at_k,
    regression_calibration_metrics,
    source_group_paired_bootstrap,
    source_group_scc_comparisons,
    source_group_scc_vs_constant,
    topk_hit_rate,
)


def _pairs(yt: np.ndarray, yp: np.ndarray) -> pd.DataFrame:
    i, j = np.where(np.isfinite(yt))
    return pd.DataFrame(
        {"cell_line_uid": i, "compound_uid": j, "y_true": yt[i, j], "y_pred": yp[i, j]}
    )


def test_double_centering_matches_independent_row_scores_and_fast_validation() -> None:
    rng = np.random.default_rng(10)
    y = rng.random((16, 17))
    y[:7, 0] = np.nan  # nine cells, below the fixed drug eligibility threshold
    y[4, :8] = np.nan  # nine drugs, below the cell threshold
    y[:, 1] = 0.7
    y[4, 1] = np.nan
    pred = y * 0.2 + rng.normal(0, 0.15, y.shape)
    pred[:, 2] = 0.1
    means = rng.uniform(0.1, 0.9, y.shape[1])
    scales = rng.uniform(0.05, 0.3, y.shape[1])
    data = _pairs(y, pred)
    refs = {"drug_ref_mean": dict(enumerate(means)), "drug_ref_std": dict(enumerate(scales))}
    ev = evaluate_predictions(data, require_train_refs=True, **refs)
    fast = matrix_validation_scores(y, pred, np.isfinite(y), means, scales)
    assert ev["n_cells_eval"] == 15
    assert ev["n_drugs_eval"] == 15
    assert ev["n_constant_pred_drugs"] == 1
    assert ev["per_drug_detail"]["2"]["scc"] == 0
    assert ev["centered_ref_source"] == "train_fold"
    assert ev["centered_ndcg5"] == ev["z_centered_ndcg5"]
    assert ev["personalized_hit5"] == ev["z_personalized_hit5"]
    assert ev["z_centered_ndcg5"] != pytest.approx(ev["mean_centered_ndcg5"])
    for name in ("per_drug_scc", "z_centered_ndcg5"):
        assert fast[name] == pytest.approx(ev[name], abs=1e-12)
    for prefix, scale in (("mean", np.ones_like(scales)), ("z", scales)):
        expected = []
        for i, row in enumerate(y):
            keep = np.isfinite(row)
            if keep.sum() < 10:
                continue
            truth = ((row - means) / scale)[keep]
            output = ((pred[i] - means) / scale)[keep]
            expected.append(
                [
                    ndcg_at_k(truth, output),
                    ndcg_at_k(truth, output, 10),
                    topk_hit_rate(truth, output),
                    stats.spearmanr(truth, output).statistic,
                    truth.max() - truth[output.argmax()],
                ]
            )
        keys = [
            "centered_ndcg5",
            "centered_ndcg10",
            "personalized_hit5",
            "centered_cell_scc",
            "centered_regret1",
        ]
        np.testing.assert_allclose(
            [ev[f"{prefix}_{key}"] for key in keys], np.mean(expected, axis=0), atol=1e-12
        )
    legacy = evaluate_predictions(data, drug_ref_mean=refs["drug_ref_mean"])
    assert legacy["centered_ndcg5"] == ev["mean_centered_ndcg5"]
    assert np.isnan(legacy["z_centered_ndcg5"])


def test_tied_top1_and_tiny_fixture_cutoff() -> None:
    yt = np.array([[1.0, 0.5, 0.0], [0.25, 0.75, 0.5]])
    pred = np.full_like(yt, 0.2)
    frame = _pairs(yt, pred)
    tiny = evaluate_predictions(frame, min_drugs_per_cell=2)
    assert tiny["n_drugs_eval"] == 3
    assert tiny["raw_top1_acc"] == pytest.approx(1 / 3)
    assert tiny["raw_regret1"] == pytest.approx(0.375)
    assert np.isnan(tiny["per_cell_hit5"])
    mean, sd = dict.fromkeys(range(3), 0.2), dict.fromkeys(range(3), 0.4)
    strict = evaluate_predictions(
        frame, drug_ref_mean=mean, drug_ref_std=sd, min_drugs_per_cell=2, require_train_refs=True
    )
    assert strict["n_drugs_eval"] == 0
    assert strict["mean_centered_regret1"] == pytest.approx(0.375)
    assert strict["z_centered_regret1"] == pytest.approx(0.375 / 0.4)
    fast = matrix_validation_scores(
        yt, pred, np.ones_like(yt, bool), np.full(3, 0.2), np.full(3, 0.4), min_drugs_per_cell=2
    )
    assert np.isnan(fast["per_drug_scc"])
    assert fast["z_centered_ndcg5"] == pytest.approx(strict["z_centered_ndcg5"])


@pytest.mark.parametrize("n_cells,n_drugs", [(21, 23), (4, 3), (8, 17)])
def test_cached_scorer_matches_final_metric_with_missing_entries_and_ties(
    n_cells: int, n_drugs: int
) -> None:
    rng = np.random.default_rng(n_cells)
    y = rng.integers(0, 5, size=(n_cells, n_drugs)).astype(float)
    y[rng.random(y.shape) < 0.15] = np.nan
    mask = np.isfinite(y)
    mu, std = np.zeros(n_drugs), np.ones(n_drugs)
    thresholds = {"min_cells_per_drug": 2, "min_drugs_per_cell": 2}
    scorer = MatrixValidationScorer(y, mask, mu, std, **thresholds)
    for pred in (np.zeros_like(y), rng.integers(0, 4, size=y.shape), rng.normal(size=y.shape)):
        got = scorer(pred)
        expected = evaluate_predictions(
            _pairs(y, pred),
            drug_ref_mean=dict(enumerate(mu)),
            drug_ref_std=dict(enumerate(std)),
            require_train_refs=True,
            **thresholds,
        )
        for key in ("per_drug_scc", "z_centered_ndcg5"):
            assert got[key] == pytest.approx(expected[key], abs=1e-12, nan_ok=True)
    with pytest.raises(ValueError, match="non-finite"):
        scorer(np.full_like(y, np.nan))


def test_stage4_rejects_empirical_incomplete_and_invalid_training_references() -> None:
    df = _pairs(np.ones((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="training-fold"):
        evaluate_predictions(df, require_train_refs=True)
    refs = {"drug_ref_mean": {"0": 1.0, "1": 1.0}, "require_train_refs": True}
    for sd in ({"0": 1.0}, {"0": 1.0, "1": 0}, {"0": 1.0, "1": np.nan}):
        with pytest.raises(ValueError, match="training-fold"):
            evaluate_predictions(df, drug_ref_std=sd, **refs)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_predictions(pd.concat([df, df]), drug_ref_std=refs["drug_ref_mean"], **refs)
    with pytest.raises(ValueError, match="uncertainty"):
        evaluate_predictions(
            df.assign(sigma=0), y_std_col="sigma", drug_ref_std=refs["drug_ref_mean"], **refs
        )


def test_within_drug_spearman_removes_between_drug_confounding() -> None:
    errors = np.arange(1, 13, dtype=float)[:, None] + np.array([[0, 100]])
    std = errors[::-1].copy()
    yp = np.zeros_like(errors)
    direct = regression_calibration_metrics(errors, yp, std)
    assert direct["err_unc_spearman"] > 0
    assert direct["within_drug_err_unc_spearman"] == pytest.approx(-1)
    frame = _pairs(errors, yp).assign(sigma=std.ravel())
    metrics = evaluate_predictions(frame, y_std_col="sigma")["calibration"]
    assert metrics == pytest.approx(direct)
    assert np.isnan(
        regression_calibration_metrics(errors.ravel(), yp.ravel(), std.ravel())[
            "within_drug_err_unc_spearman"
        ]
    )
    std[:, 1] = 10.0
    constant = regression_calibration_metrics(errors, yp, std)
    assert constant["n_constant_uncertainty_drugs"] == 1
    assert constant["within_drug_err_unc_spearman"] == pytest.approx(-0.5)
    std[:3, 1] = np.nan
    masked = regression_calibration_metrics(errors, yp, std)
    assert masked["n_within_drug_eval"] == 1
    assert masked["within_drug_err_unc_spearman"] == pytest.approx(-1)


def test_grouped_mean_matches_uniform_cluster_sampling_and_bh() -> None:
    a = np.array([1.0, 0.4, 0.6, 0.5, 0.1])
    b = np.zeros_like(a)
    groups = ["a", "b", "b", "b", "c"]
    got = source_group_paired_bootstrap(a, b, groups)
    means = np.array([1.0, 0.5, 0.1])
    draws = np.random.default_rng(0).multinomial(3, np.full(3, 1 / 3), 5000)
    assert got["n_units"] == 3
    assert got["delta_mean"] == pytest.approx(means.mean())
    assert got["n_boot_valid"] == 5000
    np.testing.assert_allclose(
        [got["ci_low"], got["ci_high"]], np.quantile(draws @ means / 3, [0.025, 0.975])
    )
    assert source_group_paired_bootstrap(a, a, groups)["wilcoxon_p"] == 1.0
    q = benjamini_hochberg_fdr([0.01, 0.02, np.nan, 0.5, 0.04])
    np.testing.assert_allclose(q, [0.04, 0.04, np.nan, 0.5, 0.16 / 3], equal_nan=True)


def _brute_force_scc(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray, folds: np.ndarray, multiplicity: np.ndarray
) -> float:
    """Literal expansion of sampled source groups, including all repeated predictions."""
    means = []
    for fold in np.unique(folds):
        scores = []
        for d in range(y.shape[1]):
            rows = np.flatnonzero((folds == fold) & np.isfinite(y[:, d]))
            expanded = np.repeat(rows, multiplicity[groups[rows]])
            yt, yp = y[expanded, d], pred[expanded, d]
            if len(yt) < 2 or np.ptp(yt) == 0:
                continue
            scores.append(0.0 if np.ptp(yp) == 0 else stats.spearmanr(yt, yp).statistic)
        if not scores:
            return np.nan
        means.append(np.mean(scores))
    return float(np.mean(means))


def test_source_group_scc_recomputes_ranks_across_seeds_and_handles_ties() -> None:
    rng = np.random.default_rng(32)
    groups = np.tile([0, 1, 2, 2, 3, 4], 2)
    folds = np.repeat(["s0_f0", "s1_f3"], 6)
    y = np.tile(rng.integers(0, 8, size=(6, 4)).astype(float), (2, 1))
    y[[0, 6], 1] = np.nan
    a = rng.integers(0, 5, y.shape)
    b = rng.integers(0, 5, y.shape)
    b[:, 2] = 4
    kwargs = {"n_boot": 60, "seed": 5, "min_cells_per_drug": 2}
    paired = source_group_paired_bootstrap(a, b, groups, y_true=y, fold_ids=folds, **kwargs)
    batch = source_group_scc_comparisons(
        {"a": a, "b": b}, y, groups, folds, [("a", "b"), ("a", "a")], **kwargs
    )
    assert paired == batch[("a", "b")]
    assert paired["n_units"] == paired["n_source_groups"] == 5
    assert paired["fold_level"]["n_units"] == 2
    assert paired["drug_level"]["n_units"] == 4
    assert batch[("a", "a")]["wilcoxon_p"] == 1.0
    assert batch[("a", "a")]["ci_low"] == batch[("a", "a")]["ci_high"] == 0
    draws = np.random.default_rng(5).multinomial(5, np.full(5, 0.2), 60)
    weights = np.vstack([np.ones(5, dtype=int), draws, 1 - np.eye(5, dtype=int)])
    scc_a, scc_b = (
        np.array([_brute_force_scc(y, p, groups, folds, w) for w in weights]) for p in (a, b)
    )
    diff = scc_a - scc_b
    assert paired["delta_mean"] == pytest.approx(diff[0])
    assert paired["n_boot_valid"] == np.isfinite(diff[1:61]).sum()
    np.testing.assert_allclose(
        [paired["ci_low"], paired["ci_high"]], np.nanquantile(diff[1:61], [0.025, 0.975])
    )
    assert paired["wilcoxon_p"] == pytest.approx(stats.wilcoxon(5 * diff[0] - 4 * diff[61:]).pvalue)
    fixed = source_group_scc_vs_constant(a, y, groups, folds, constant=0.2179, **kwargs)
    assert fixed["comparison"] == "fixed_reference" and "wilcoxon_p" not in fixed
    assert fixed["delta_mean"] == pytest.approx(scc_a[0] - 0.2179)
    np.testing.assert_allclose(
        [fixed["ci_low"], fixed["ci_high"]], np.nanquantile(scc_a[1:61] - 0.2179, [0.025, 0.975])
    )


def test_m4_retains_original_draws_and_tops_up_only_inestimable_folds() -> None:
    groups = np.arange(10)
    folds = np.repeat(["small", "large"], [4, 6])
    y = np.arange(10.0)[:, None]
    a = np.array([2, 1, 3, 2, 4, 6, 4, 8, 7, 1])[:, None]
    b = np.ones_like(a)
    args = ({"a": a, "b": b}, y, groups, folds, [("a", "b"), ("b", "b")])
    options = {"n_boot": 80, "seed": 0, "min_cells_per_drug": 2}
    fixed = source_group_scc_comparisons(*args, **options)[("a", "b")]
    batch = source_group_scc_comparisons(*args, **options, complete_draws=True)
    result = batch[("a", "b")]
    weights = np.random.default_rng(0).multinomial(10, np.full(10, 0.1), 160)
    differences = np.array([_brute_force_scc(y, a, groups, folds, w) for w in weights])
    accepted = np.flatnonzero(np.isfinite(differences))[:80]
    assert len(accepted) == result["n_boot_valid"] == 80
    assert result["n_boot_attempted"] == accepted[-1] + 1 > 80
    assert result["n_boot_rejected"] == accepted[-1] + 1 - 80
    assert result["initial_fixed_draws"]["n_boot_valid"] == fixed["n_boot_valid"] < 80
    for field in ("ci_low", "ci_high"):
        assert result["initial_fixed_draws"][field] == pytest.approx(fixed[field])
    np.testing.assert_allclose(
        [result["ci_low"], result["ci_high"]],
        np.quantile(differences[accepted], [0.025, 0.975]),
    )
    assert result["wilcoxon_p"] == pytest.approx(fixed["wilcoxon_p"])
    assert result["delta_mean"] == pytest.approx(fixed["delta_mean"])
    constant = batch[("b", "b")]
    assert constant["n_boot_attempted"] == result["n_boot_attempted"]
    assert constant["ci_high"] == constant["ci_low"] == 0


def test_m4_bound_exhaustion_and_nonfinite_fail_closed() -> None:
    from kite_drp.v2.distill.statistics import _completed_interval

    values = np.array([0.2, np.nan, np.nan, np.nan, 0.3, np.nan])
    mask = np.isfinite(values)
    result = _completed_interval(values, mask, 3)
    assert result["n_boot_valid"] == 2 < result["n_boot"] == 3
    assert result["n_boot_attempted"] == 6 and result["n_boot_rejected"] == 4
    with pytest.raises(ValueError, match="non-finite"):
        _completed_interval(values, np.ones(6, dtype=bool), 3)


def test_bootstrap_rejects_unpaired_predictions_and_missing_groups() -> None:
    y = np.arange(12.0).reshape(6, 2)
    bad = y.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite prediction"):
        source_group_paired_bootstrap(y, bad, np.arange(6), y_true=y)
    with pytest.raises(ValueError, match="canonical_source_group"):
        source_group_paired_bootstrap([1, 2], [3, 4], ["a", ""])
    with pytest.raises(ValueError, match="two source groups"):
        source_group_paired_bootstrap([1, 2], [3, 4], ["a", "a"])
    with pytest.raises(ValueError, match="No eligible drugs"):
        source_group_paired_bootstrap(y, y, np.arange(6), y_true=y)
