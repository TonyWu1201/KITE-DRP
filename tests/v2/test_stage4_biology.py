"""Synthetic biological fidelity, clustered inference and panel aggregation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from kite_drp.v2.distill.biology import biological_summary

GENES = [f"G{i}" for i in range(12)]
NAMES = ["Signal", "Constitutive", "Mixed"]
WEIGHTS = np.zeros((3, len(GENES)))
WEIGHTS[0, :3], WEIGHTS[1, 5:8], WEIGHTS[2, 1:5] = 1 / 3, 1 / 3, 1 / 4
CRISPR = [f"C{i}" for i in range(4)]


def _summary(rows: list[dict]) -> dict:
    result = biological_summary(rows, GENES, NAMES, WEIGHTS, CRISPR, n_boot=64, seed=0)
    json.dumps(result, allow_nan=False)
    return result["protocols"]


def test_observation_mask_and_unsupported_correlations() -> None:
    x = np.arange(8, dtype=float)
    mask = np.ones((8, 4), dtype=bool)
    mask[2:, 1] = False
    mask[4:, 0] = False
    crispr = np.column_stack([x, x, np.ones_like(x), x])
    pred = np.column_stack([2 * x, x, x, np.full_like(x, 0.3)])
    pred[~mask] = np.nan
    row = {
        "fold": "p1_lco_s0_f0",
        "protocol": "p1_lco",
        "label": "main/S0_Lite",
        "hallmark_true": np.column_stack([x, x * 0 + 2, x]),
        "hallmark_pred": np.column_stack([-x, x, x * 0 + 1]),
        "crispr_true": crispr,
        "crispr_pred": pred,
        "crispr_mask": mask,
    }
    result = _summary([row])["p1_lco"]["biology"]["main/S0_Lite"]
    assert result["hallmark"]["mean_pcc"] == pytest.approx(-0.5)
    assert result["hallmark"]["mean_scc"] == pytest.approx(-0.5)
    assert result["hallmark"]["features"][1]["n_constant_target_folds"] == 1
    assert result["hallmark"]["features"][2]["n_constant_prediction_folds"] == 1
    detail = result["crispr"]
    assert detail["mean_pcc"] == pytest.approx(0.5)
    assert detail["features"][0]["observations_by_fold"] == [4]
    assert detail["features"][1]["n_insufficient_folds"] == 1
    assert detail["features"][1]["pcc"] is None
    assert detail["features"][2]["pcc"] is None
    assert detail["features"][3]["pcc"] == 0
    assert detail["folds"][0]["n_evaluable_features"] == 2
    with pytest.raises(ValueError, match="mandatory"):
        _summary([row | {"crispr_mask": None}])
    with pytest.raises(ValueError, match="Non-finite"):
        _summary([row | {"crispr_mask": np.ones_like(mask)}])
    empty = _summary([row | {"crispr_mask": np.zeros(len(x))}])
    assert empty["p1_lco"]["biology"]["main/S0_Lite"]["crispr"]["mean_pcc"] is None


def test_paired_bootstrap_matches_explicit_resampling_and_shares_repeats() -> None:
    rng = np.random.default_rng(43)
    groups = np.arange(8).repeat(2)
    truth = rng.normal(size=(len(groups), len(NAMES)))
    a = truth + rng.normal(size=truth.shape) * 0.2
    b = truth + rng.normal(size=truth.shape) * 1.4
    order = rng.permutation(len(groups))
    left = {
        "fold": "p1_lco_s0_f0",
        "protocol": "p1_lco",
        "label": "D5/S1_128_Lite/strict",
        "hallmark_true": truth,
        "hallmark_pred": a,
        "source_groups": groups,
        "cell_ids": np.arange(len(groups)),
    }
    right = left | {
        "label": "D5/S1_128_Lite/fm",
        "hallmark_true": truth[order],
        "hallmark_pred": b[order],
        "source_groups": groups[order],
        "cell_ids": order,
    }
    one = _summary([left, right])["p1_lco"]["contrasts"][0]
    repeated = _summary(
        [left, right, left | {"fold": "p1_lco_s1_f0"}, right | {"fold": "p1_lco_s1_f0"}]
    )["p1_lco"]["contrasts"][0]
    assert repeated == one
    assert one["n_source_groups"] == one["n_units"] == 8
    assert one["n_boot"] == one["n_boot_valid"] == 64
    assert one["q"] == one["wilcoxon_p"]
    assert one["target"] == "hallmark"

    def delta(idx: np.ndarray) -> float:
        return float(
            np.mean(
                [
                    np.corrcoef(truth[idx, i], a[idx, i])[0, 1]
                    - np.corrcoef(truth[idx, i], b[idx, i])[0, 1]
                    for i in range(len(NAMES))
                ]
            )
        )

    counts = np.random.default_rng(0).multinomial(8, np.full(8, 1 / 8), size=64)
    rows = np.arange(len(groups))
    samples = [delta(np.repeat(rows, draws[groups])) for draws in counts]
    lo, hi = np.quantile(samples, [0.025, 0.975])
    assert one["delta_pcc"] == pytest.approx(delta(rows))
    assert one["ci_low"] == pytest.approx(lo)
    assert one["ci_high"] == pytest.approx(hi)
    assert one["delta_scc"] > 0
    with pytest.raises(ValueError, match="Unpaired"):
        _summary([left, right | {"hallmark_true": truth[order] + 1}])


def test_paired_crispr_ignores_unobserved_groups_and_missing_ids() -> None:
    x = np.arange(8)[:, None] * np.ones((1, len(CRISPR)))
    mask = np.arange(8) < 6
    row = {
        "fold": "f0",
        "protocol": "p1_lco",
        "label": "D4/S0_Lite/hallmark",
        "crispr_true": x,
        "crispr_pred": -x,
        "crispr_mask": mask,
        "source_groups": np.arange(8),
    }
    bio = row | {"label": "D4/S0_Lite/bio", "crispr_pred": x}
    delta = _summary([row, bio])["p1_lco"]["contrasts"][0]
    assert delta["delta_pcc"] == pytest.approx(2)
    assert delta["n_source_groups"] == 6
    assert delta["ci_low"] == pytest.approx(2)
    assert delta["ci_high"] == pytest.approx(2)
    unpaired = _summary([r | {"source_groups": None} for r in (row, bio)])
    descriptive = unpaired["p1_lco"]["contrasts"][0]
    assert descriptive["status"] == "descriptive_only_no_source_groups"
    assert descriptive["q"] is None


def test_panels_do_not_cross_protocol_budget_or_seed_boundaries() -> None:
    def panel(indices: list[int], **kwargs) -> dict:
        return {"indices": indices, "genes": [GENES[i] for i in indices], **kwargs}

    rows = [
        {
            "fold": f"f{i}",
            "protocol": "p1_lco",
            "label": "panel/attr/2",
            "panel": panel([0, i + 1], pool_indices=[0, 1, 2, i + 3], pool_size=4),
        }
        for i in range(2)
    ]
    rows.extend(
        [
            {"fold": "f0", "protocol": "p4_lto", "label": "panel/attr/2", "panel": panel([2, 3])},
            {
                "fold": "f0",
                "protocol": "p1_lco",
                "label": "panel/attr/3",
                "panel": panel([1, 3, 5]),
            },
            {
                "fold": "f0",
                "protocol": "p1_lco",
                "label": "D3/stg/2/0",
                "panel": panel([0, 2], run_indices=[[0, 1], [0, 2]]),
            },
        ]
    )
    rows.extend(
        [
            {
                "fold": f"f{i}",
                "protocol": "p1_lco",
                "label": f"panel/random/2/{seed}",
                "panel": panel([seed, seed + 1]),
            }
            for i in range(2)
            for seed in range(3)
        ]
    )
    groups = _summary(rows)
    lco, lto = groups["p1_lco"]["panels"], groups["p4_lto"]["panels"]
    assert lto["panel/attr/2"]["n_panels"] == 1
    assert lco["panel/attr/3"]["k"] == 3
    assert lco["panel/attr/2"]["mean_jaccard"] == pytest.approx(1 / 3)
    assert lco["panel/attr/2"]["core_genes"] == ["G0", "G1"]
    assert lco["panel/attr/2"]["enrichment"][0]["universe_size"] == 5
    assert lco["D3/stg/2/0"]["proxy_stability"]["f0"]["mean_jaccard"] == pytest.approx(1 / 3)
    for seed in range(3):
        p = lco[f"panel/random/2/{seed}"]
        assert p["n_panels"] == 2 and p["fixed_random_control"]
    with pytest.raises(ValueError, match="Duplicate"):
        _summary([rows[0], rows[0]])
    with pytest.raises(ValueError, match="gene order"):
        _summary([rows[0] | {"panel": {"indices": [0, 1], "genes": ["G2", "G1"]}}])
