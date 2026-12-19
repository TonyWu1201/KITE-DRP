"""Fold-local sentinel selection, adverse inputs, STG stability and enrichment."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy.stats import fisher_exact
from sklearn.model_selection import GroupKFold

from kite_drp.v2.distill.losses import BatchLoss, recipe
from kite_drp.v2.models.sentinel import (
    SentinelConfig,
    hallmark_enrichment,
    pairwise_jaccard,
    panel_summary,
    reference_indices,
    select_sentinel,
)
from kite_drp.v2.models.student import StudentConfig
from kite_drp.v2.student_inputs import select_fold_hvg


@pytest.fixture
def data() -> dict[str, Any]:
    rng = np.random.default_rng(312)
    train = rng.permutation(24)
    ge = rng.uniform(0.3, 1, size=(30, 60)).astype(np.float32)
    ge[:, 3] = ge[:, 4] = rng.uniform(0.2, 8.0, size=30)
    ge[:, 5] = rng.uniform(0.2, 6.0, size=30)
    ge[:, -2:] = 0
    ge[train[0], -1] = 100
    pred = 0.5 + 0.04 * ge[train][:, [3, 5, 5, 3]]
    dna = rng.normal(size=(30, 7)).astype(np.float32)
    return {
        "ge": ge,
        "train_idx": train,
        "ge_genes": [f"G{i}" for i in range(ge.shape[1])],
        "panels": {
            "l1000": {"genes": [f"g{i}" for i in range(20)], "n_in_ge": 20},
            "oncokb": {"genes": [f"G{i}" for i in range(20, 40)], "n_in_ge": 20},
        },
        "source_groups": np.array([f"source{i // 2}" for i in range(len(ge))]),
        "dna": dna,
        "oof_pred_super": pred,
        "drug_ref_mean": np.full(4, 0.5),
        "drug_ref_std": np.full(4, 0.1),
        "student_config": StudentConfig(
            n_drugs=4,
            mut_dim=2,
            cna_dim=2,
            lin_dim=2,
            d=12,
            layers=1,
            n_hallmark=3,
            n_crispr=4,
            latent_dim=7,
        ),
        "config": SentinelConfig(pool_size=16, epochs=2, n_seeds=2, n_folds=3, batch_size=32),
        "device": "cpu",
    }


def test_reference_panels_and_hvg_match_stage2(data: dict[str, Any], tmp_path: Path) -> None:
    file = tmp_path / "reference_gene_panels.json"
    file.write_text(json.dumps(data["panels"]), encoding="utf-8")
    actual = select_sentinel(**data, k=10, method="HVG-K")
    np.testing.assert_array_equal(
        actual.indices, select_fold_hvg(data["ge"], data["train_idx"], 10)
    )
    data["panels"] = file
    for name, offset in [("L1000-Sub-K", 0), ("COSMIC-OncoKB-K", 20)]:
        eligible = reference_indices(data["ge_genes"], file, name)
        np.testing.assert_array_equal(eligible, np.arange(offset, offset + 20))
        result = select_sentinel(**data, k=8, method=name)
        expected = select_fold_hvg(data["ge"][:, eligible], data["train_idx"], 8)
        np.testing.assert_array_equal(result.indices, eligible[expected])
    with pytest.raises(ValueError, match="eligible"):
        select_sentinel(**data, k=21, method="cosmic")


def test_random_seeds_distinct_frozen_nested_panels(data: dict[str, Any]) -> None:
    p = [select_sentinel(**data, k=8, method="Random-K", seed=i) for i in range(3)]
    assert len({tuple(panel.indices) for panel in p}) == 3
    wider = select_sentinel(**data, k=15, method="random", seed=1)
    np.testing.assert_array_equal(wider.ranked_indices[:8], p[1].ranked_indices)
    assert p[1].to_dict() == select_sentinel(**data, k=8, method="random", seed=1).to_dict()


def test_distill_relevance_redundancy_and_frozen_budget(data: dict[str, Any]) -> None:
    result = select_sentinel(**data, k=2, method="Distill-Attr-mRMR")
    assert result.pool_size == 16
    assert not np.isin([58, 59], result.pool_indices).any()
    assert 5 in result.indices and len({3, 4}.intersection(result.indices)) == 1
    assert result.genes == [f"G{i}" for i in result.indices]
    assert result.scores.shape == (2,)
    wider = select_sentinel(**data, k=6, method="attr")
    np.testing.assert_array_equal(wider.ranked_indices[:2], result.ranked_indices)
    data["config"] = replace(data["config"], candidate_pool="l1000")
    restricted = select_sentinel(**data, k=6, method="attr")
    assert (restricted.indices < 20).all()
    assert (restricted.pool_indices < 20).all()


def test_nested_row_references_and_rank_deficient_candidates(data: dict[str, Any]) -> None:
    reference = select_sentinel(**data, k=8, method="attr")
    pred = data["oof_pred_super"].astype(np.float64)
    profile = (pred - data["drug_ref_mean"]) / data["drug_ref_std"]
    rng = np.random.default_rng(38)
    means = rng.uniform(0.1, 0.5, size=pred.shape)
    stds = rng.uniform(0.025, 0.2, size=pred.shape)
    data.update(oof_pred_super=means + stds * profile, drug_ref_mean=means, drug_ref_std=stds)
    nested = select_sentinel(**data, k=8, method="attr")
    np.testing.assert_array_equal(nested.indices, reference.indices)
    np.testing.assert_allclose(nested.scores, reference.scores, rtol=1e-7)
    data["ge"][:, :] = data["ge"][:, 3:4]
    data["ge"][:, 0] = 5.1
    collinear = select_sentinel(**data, k=8, method="attr")
    assert len(np.unique(collinear.indices)) == 8
    assert 0 not in collinear.pool_indices


@pytest.mark.parametrize("method", ["hvg", "cosmic", "l1000", "random", "attr", "surrogate", "stg"])
def test_training_isolation_and_anchor_reproducibility(data: dict[str, Any], method: str) -> None:
    targets = torch.tensor(data["oof_pred_super"])
    visited: list[np.ndarray] = []

    def loss(outputs: dict[str, torch.Tensor], rows: torch.Tensor, ramp: float) -> torch.Tensor:
        visited.append(np.sort(rows.numpy()))
        assert 0 < ramp <= 1
        return (outputs["mu"] - targets[rows]).square().mean() * ramp

    cpu_state = torch.random.get_rng_state()
    panel = select_sentinel(**data, k=4, method=method, proxy_loss=loss)
    assert torch.equal(torch.random.get_rng_state(), cpu_state)
    assert len(np.unique(panel.indices)) == 4
    assert np.isfinite(panel.scores).all()
    json.dumps(panel.to_dict(), allow_nan=False)
    if method == "stg":
        cfg = data["config"]
        assert panel.run_indices.shape == (cfg.n_folds * cfg.n_seeds, 4)
        assert np.isin(panel.run_indices, panel.pool_indices).all()
        actual = [np.mean(np.any(panel.run_indices == i, axis=1)) for i in panel.indices]
        np.testing.assert_allclose(panel.gate_frequency, actual)
        groups = data["source_groups"][data["train_idx"]]
        expected = [
            rows
            for rows, _ in GroupKFold(cfg.n_folds).split(groups, groups=groups)
            for _ in range(cfg.epochs * cfg.n_seeds)
        ]
        for got, want in zip(visited, expected, strict=True):
            np.testing.assert_array_equal(got, want)
    elif method == "surrogate":
        assert panel.run_indices.shape == (data["config"].n_seeds, 4)
        np.testing.assert_array_equal(np.unique(visited), np.arange(len(targets)))
    else:
        assert not visited
    data["ge"][24:] = np.inf
    data["dna"][24:] = np.nan
    data["source_groups"][24:] = ""
    again = select_sentinel(**data, k=4, method=method, proxy_loss=loss)
    assert panel.to_dict() == again.to_dict()


def test_reject_bad_inputs_and_incomplete_panels(data: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="limit 2000"):
        SentinelConfig(pool_size=18_396)
    for bad, method, pattern in [
        ({"oof_pred_super": np.zeros((30, 4))}, "attr", "train_idx"),
        ({"oof_pred_super": np.zeros((24, 4))}, "attr", "variation"),
        ({"train_idx": np.array([0, 2, 0])}, "hvg", "duplicate"),
        ({"drug_ref_std": np.zeros(4)}, "attr", "statistics"),
        ({"panels": {}}, "cosmic", "oncokb"),
        ({"panels": {"l1000": {"genes": ["Z1"]}}}, "l1000", "coverage"),
        ({"dna": None}, "surrogate", "DNA"),
        ({"source_groups": None, "proxy_loss": lambda *_: 0}, "stg", "source_groups"),
        ({}, "unknown", "Unknown"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            select_sentinel(**(data | bad), k=4, method=method)


@pytest.mark.parametrize("method", ["surrogate", "stg"])
def test_proxy_accepts_full_student_pkd_loss_with_sparse_observations(
    data: dict[str, Any], method: str
) -> None:
    rng = np.random.default_rng(991)
    pred = data["oof_pred_super"]
    n = len(pred)
    targets = {
        "oof_pred_super": pred,
        "profile_mean": rng.uniform(0.2, 0.6, size=pred.shape),
        "profile_std": rng.uniform(0.05, 0.15, size=pred.shape),
        "oof_cell_latent": rng.normal(size=(n, 7)),
        "hallmark_train": rng.normal(size=(n, 3)),
        "crispr_train": rng.normal(size=(n, 4)),
        "crispr_mask_train": rng.random((n, 4)) > 0.2,
    }
    valid = rng.random(pred.shape) > 0.1
    loss = BatchLoss(
        np.where(valid, pred, np.nan),
        valid,
        data["drug_ref_std"],
        targets,
        recipe("bio"),
        torch.device("cpu"),
    )
    data.update(
        config=replace(data["config"], n_seeds=1, n_folds=2, epochs=1),
        proxy_drug_mean=data["drug_ref_mean"],
        drug_ref_mean=targets["profile_mean"],
        drug_ref_std=targets["profile_std"],
    )
    result = select_sentinel(**data, k=5, method=method, proxy_loss=loss)
    assert len(result.indices) == 5 and np.isfinite(result.scores).all()


def test_stability_records_real_zeros_and_consensus() -> None:
    panels = [[3, 1], [1, 2], [2, 0]]
    names = ["A", "B", "C", "D"]
    matrix = pairwise_jaccard(panels)
    np.testing.assert_allclose(matrix, [[1, 1 / 3, 0], [1 / 3, 1, 1 / 3], [0, 1 / 3, 1]])
    summary = panel_summary(panels, names, 2)
    assert summary["mean_jaccard"] == pytest.approx(2 / 9)
    assert summary["min_jaccard"] == 0
    assert summary["zero_jaccard_pairs"] == 1
    assert summary["core_genes"] == ["B", "C"]
    assert summary["frequencies"]["C"] == pytest.approx(2 / 3)
    assert panel_summary([[1, 2]], names, 2)["mean_jaccard"] is None
    with pytest.raises(ValueError, match="duplicate"):
        pairwise_jaccard([[0, 0]])


def test_fisher_with_eligible_background_and_bh() -> None:
    weights = np.zeros((3, 100))
    weights[0, :5] = 0.2
    weights[1, 6:9] = 1 / 3
    weights[2, 30:] = 1 / 70
    names = ["pathway enriched", "null", "unmeasured"]
    rows = hallmark_enrichment([0, 1, 2, 3], weights, names, universe=np.arange(20))
    expected = fisher_exact([[4, 0], [1, 15]], alternative="greater").pvalue
    assert rows[0]["pathway"] == names[0]
    assert rows[0]["p"] == pytest.approx(expected)
    assert rows[0]["q"] == pytest.approx(3 * expected)
    assert rows[0]["overlap_indices"] == [0, 1, 2, 3]
    assert rows[-1]["q"] == 1.0
    json.dumps(rows, allow_nan=False)
    with pytest.raises(ValueError, match="outside"):
        hallmark_enrichment([1, 3], weights, names, universe=[0, 1, 2])
