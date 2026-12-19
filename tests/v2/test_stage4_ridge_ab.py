"""Synthetic tests for the isolated local Ridge A/B calculation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.v2 import run_stage3_fm_ablation as fm
from scripts.v2 import run_stage4_ridge_ab as ab
from threadpoolctl import threadpool_limits

from kite_drp.v2.teachers.data_bridge import FoldSplit


@pytest.fixture
def fixture():
    rng = np.random.default_rng(713)
    n, g, d = 76, 81, 9
    train, val, test = np.split(rng.permutation(n // 2).repeat(2) * 2 + np.arange(n) % 2, [50, 62])
    y = rng.random((n, d), dtype=np.float32)
    mask = rng.random((n, d)) > 0.24
    mask[test] = True
    mask[train, :3] = False
    mask[train[:14], 1] = True
    mask[train[:18], 2] = True
    y[~mask] = np.nan
    b = SimpleNamespace(
        cell_ids=[f"C{i}" for i in range(n)],
        drug_ids=[f"D{i}" for i in range(d)],
        ge=rng.normal(size=(n, g)).astype("f"),
        cnv=rng.normal(size=(n, g)).astype("f"),
        panel_mu=rng.integers(0, 2, (n, 12)).astype("f"),
        lineage_onehot=np.eye(6, dtype="f")[np.arange(n) % 6],
        y_matrix=y,
        obs_mask=mask,
    )
    groups = [f"T{i // 2}" for i in range(n)]
    lock = {"holdout_cell_ids": ["X"], "holdout_source_groups": ["outside"]}
    partial = ab.RidgeInputs(b, groups, lock)
    full = SimpleNamespace(
        bundle=b,
        canonical_source_groups=groups,
        holdout_lock=lock,
        hallmark_weights=rng.random((4, g), dtype=np.float32),
    )
    fold = FoldSplit("p1_lco", 0, 0, train, val, test, "p1_lco_s0_f0", "synthetic")
    return partial, full, fold, rng.random((n, 5), dtype=np.float32)


def test_exact_four_arm_equivalence_and_resume(fixture, tmp_path: Path) -> None:
    partial, full, fold, bulk = fixture
    tr, te = fold.train_idx, fold.test_idx
    with threadpool_limits(1):
        reference = fm._kernels(full, bulk, tr, te)
        for arm, matrix in ab._kernels(partial, tr, te).items():
            np.testing.assert_array_equal(matrix, reference[arm])
        expected = fm._run_fold(full, bulk, fold, tmp_path / "full.json", "reference")
        actual = ab._fold(partial, fold, tmp_path / "ab.json", "partial")
    assert set(actual["arms"]) == {"A", "B"}
    for key in ("arms", "alpha_counts"):
        for arm in ab.ARMS:
            assert actual[key][arm] == expected[key][arm]
    with np.load(tmp_path / "full.pred.npz") as ref, np.load(tmp_path / "ab.pred.npz") as a:
        assert set(a.files) == {"inner_fold_id", "alpha_A", "alpha_B", "pred_A", "pred_B"}
        for k in a.files:
            np.testing.assert_array_equal(a[k], ref[k])
    assert ab._fold(partial, fold, tmp_path / "ab.json", "partial") == actual
    with pytest.raises(ValueError, match="contract"):
        ab._fold(partial, fold, tmp_path / "ab.json", "changed")
    (tmp_path / "ab.pred.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        ab._fold(partial, fold, tmp_path / "ab.json", "partial")


def test_training_only_and_external_lock(fixture, tmp_path: Path) -> None:
    assets, _, fold, _ = fixture
    b = assets.bundle
    with threadpool_limits(1):
        choices, ids = ab._select_alphas(assets, fold.train_idx)
        held = np.r_[fold.val_idx, fold.test_idx]
        for x in (b.ge, b.cnv, b.lineage_onehot, b.panel_mu, b.y_matrix):
            x[held] = np.nan
        b.obs_mask[held] = False
        new, ids2 = ab._select_alphas(assets, fold.train_idx)
    np.testing.assert_array_equal(ids, ids2)
    for arm in ab.ARMS:
        np.testing.assert_array_equal(choices[arm], new[arm])
    assets.holdout_lock["holdout_source_groups"] = [assets.canonical_source_groups[0]]
    with pytest.raises(ValueError, match="external_holdout"):
        ab._fold(assets, fold, tmp_path / "locked.json", "contract")
    assert not (tmp_path / "locked.json").exists()


def test_partial_summary_and_frozen_inputs(
    fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "test.json"
    target.write_bytes(b"x\r\n")
    ab._check(target, ab.hashlib.sha256(b"x\n").hexdigest(), normalize=True)
    with pytest.raises(ValueError, match="SHA-256"):
        ab._check(target, "changed", normalize=True)
    with pytest.raises(SystemExit):
        ab.main([])
    assets, _, first, _ = fixture
    folds = [
        replace(first, protocol=p, seed=s, fold_id=i, fold_name=f"{p}_s{s}_f{i}")
        for p, seeds, count in (("p1_lco", 3, 5), ("p4_lto", 1, 9))
        for s in range(seeds)
        for i in range(count)
    ]

    def fake_fold(assets, fold, path, contract):
        return {
            "fold_name": fold.fold_name,
            "protocol": fold.protocol,
            "elapsed_seconds": 1,
            "arms": {"A": {"per_drug_scc": 0.1}, "B": {"per_drug_scc": 0.15}},
        }

    monkeypatch.setattr(ab, "_fold", fake_fold)
    result = ab.run(assets, folds, tmp_path, 1)
    assert result["partial"] and not result["fm_ablation_complete"]
    assert result["blocked_arms"] == ["C", "D"] and result["n_configurations"] == 48
    for row in result["protocols"].values():
        assert row["delta_B_A"]["per_drug_scc"]["mean"] == pytest.approx(0.05)
        assert "delta_D_C" not in row
    assert ab.restore(tmp_path / ab.SUMMARY) == result
