"""CPU-only, synthetic tests for the grouped four-arm BulkFM Ridge comparison."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scripts.v2 import run_stage3_fm_ablation as fm
from threadpoolctl import threadpool_limits

from kite_drp.v2.distill.assets import INPUT_FILES, Experiment, restore
from kite_drp.v2.teachers.data_bridge import FoldSplit
from kite_drp.v2.teachers.t_tab import build_inner_fold_views, fit_predict_multiview_ridge


@pytest.fixture
def fold_data() -> tuple[SimpleNamespace, np.ndarray, FoldSplit]:
    rng = np.random.default_rng(304)
    n, g, d = 64, 78, 12
    # Two cell aliases per source, with training order unrelated to the raw axis.
    idx = rng.permutation(n // 2).repeat(2) * 2 + np.arange(n) % 2
    train, val, test = np.split(idx, [40, 50])
    y = rng.random((n, d), dtype=np.float32)
    mask = rng.random((n, d)) < 0.8
    mask[test] = True
    for drug, count in enumerate((0, 14, 16, 20, 40)):
        mask[train, drug] = False
        mask[train[:count], drug] = True
    y[~mask] = np.nan
    b = SimpleNamespace(
        cell_ids=[f"C{i}" for i in range(n)],
        drug_ids=[f"D{i}" for i in range(d)],
        ge_genes=[f"G{i}" for i in range(g)],
        panel_genes=[f"G{i}" for i in range(7)],
        ge=rng.normal(size=(n, g)).astype(np.float32),
        cnv=rng.normal(size=(n, g)).astype(np.float32),
        panel_mu=rng.integers(0, 2, (n, 7)).astype(np.float32),
        panel_cna=rng.random((n, 7), dtype=np.float32),
        mut_burden=rng.random((n, 1), dtype=np.float32),
        lineage_onehot=np.eye(6, dtype=np.float32)[idx % 6],
        y_matrix=y,
        obs_mask=mask,
    )
    assets = SimpleNamespace(
        bundle=b,
        canonical_source_groups=[f"S{i // 2}" for i in range(n)],
        hallmark_weights=rng.random((5, g), dtype=np.float32),
        drug_target_gene_indices=[np.array([], dtype=int) for _ in range(d)],
        holdout_lock={"holdout_cell_ids": ["X"], "holdout_source_groups": ["external"]},
    )
    fold = FoldSplit("p1_lco", 0, 0, train, val, test, "p1_lco_s0_f0", "synthetic")
    return assets, rng.random((n, 9), dtype=np.float32), fold


def test_masked_solver_matches_original_ridge_with_all_fallbacks(fold_data: tuple) -> None:
    assets, bulk, fold = fold_data
    b = assets.bundle
    tr, te = fold.train_idx, fold.test_idx
    with threadpool_limits(1):
        views = build_inner_fold_views(assets, bulk, tr, te)
        kernel = fm._kernels(assets, bulk, tr, te)["D"]
        actual = fm._ridge_grid(kernel, b.y_matrix[tr], b.obs_mask[tr])
        for i, alpha in enumerate(fm.ALPHAS):
            expected = fit_predict_multiview_ridge(
                views, b.y_matrix, b.obs_mask, tr, te, alphas=(alpha,)
            )
            np.testing.assert_allclose(actual[i], expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(actual[:, :, 0], 0)
    np.testing.assert_allclose(actual[:, :, 1], np.nanmean(b.y_matrix[tr, 1]), atol=1e-7)


def test_controlled_view_additions_and_grouped_training_only(fold_data: tuple) -> None:
    assets, bulk, fold = fold_data
    b = assets.bundle
    tr, te = fold.train_idx, fold.test_idx
    original = fm._kernels(assets, bulk, tr, te)
    changed = fm._kernels(assets, bulk[::-1], tr, te)
    for key in "ABC":
        np.testing.assert_array_equal(original[key], changed[key])
    assert not np.array_equal(original["D"], changed["D"])
    chosen, ids = fm._select_alphas(assets, bulk, tr)
    groups = np.array(assets.canonical_source_groups)[tr]
    assert set(ids) == set(range(5))
    assert all(np.unique(ids[groups == group]).size == 1 for group in np.unique(groups))
    hold = np.r_[te, fold.val_idx]
    for x in (bulk, b.ge, b.cnv, b.panel_mu, b.lineage_onehot, b.y_matrix):
        x[hold] = np.nan
    b.obs_mask[hold] = False
    repeat, repeat_ids = fm._select_alphas(assets, bulk, tr)
    np.testing.assert_array_equal(ids, repeat_ids)
    for key in "ABCD":
        np.testing.assert_array_equal(chosen[key], repeat[key])


def test_resume_and_external_lock_precede_training(
    fold_data: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets, bulk, fold = fold_data
    marker = tmp_path / "fold.json"
    row = fm._run_fold(assets, bulk, fold, marker, "expected")
    assert set(row["arms"]) == set("ABCD")
    assert all(sum(v) == len(assets.bundle.drug_ids) for v in row["alpha_counts"].values())
    assert all(score["centered_ref_source"] == "train_fold" for score in row["arms"].values())
    pred_path = marker.with_suffix(".pred.npz")
    with np.load(pred_path, allow_pickle=False) as pred:
        np.testing.assert_array_equal(pred["test_idx"], fold.test_idx)
        assert pred["pred_D"].shape == (len(fold.test_idx), len(assets.bundle.drug_ids))
        assert np.isin(pred["alpha_B"], fm.ALPHAS).all()
    selector = Mock(side_effect=AssertionError("must not train"))
    monkeypatch.setattr(fm, "_select_alphas", selector)
    assert fm._run_fold(assets, bulk, fold, marker, "expected") == row
    with pytest.raises(ValueError, match="contract"):
        fm._run_fold(assets, bulk, fold, marker, "other")
    pred_path.write_bytes(b"simulated truncation")
    with pytest.raises(ValueError, match="SHA-256"):
        fm._run_fold(assets, bulk, fold, marker, "expected")
    assets.holdout_lock["holdout_source_groups"] = [
        assets.canonical_source_groups[fold.train_idx[0]]
    ]
    with pytest.raises(ValueError, match="external_holdout"):
        fm._run_fold(assets, bulk, fold, marker, "expected")
    selector.assert_not_called()


def test_cpu_cli_24_fold_matrix_and_summary(
    fold_data: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets, bulk, first = fold_data
    folds = [
        replace(first, protocol=p, seed=s, fold_id=i, fold_name=f"{p}_s{s}_f{i}")
        for p, seeds, count in (("p1_lco", 3, 5), ("p4_lto", 1, 9))
        for s in range(seeds)
        for i in range(count)
    ]
    signatures = {
        **dict.fromkeys(INPUT_FILES, "synthetic"),
        **{f"{f.protocol}_s{f.seed}.json": f.split_sha256 for f in folds},
        "groups": "synthetic-groups",
        "holdout": "synthetic-lock",
        "hallmark_pathways.npz": "synthetic-pathways",
    }
    exp = Experiment(assets, folds, signatures, tmp_path, "test-only")
    loader = Mock(return_value=exp)
    verified = Mock(return_value={"bulk": bulk, "bulk_sha": "test-only"})
    monkeypatch.setattr(fm, "load_experiment", loader)
    monkeypatch.setattr(fm, "verified_fm", verified)
    args = ["--v2-data-dir", str(tmp_path), "--out-dir", str(tmp_path), "--device", "auto"]
    with pytest.raises(SystemExit):
        fm.main(args)
    fm.main([*args, "--resume"])
    assert loader.call_args.kwargs == {"fm_only": True}
    assert verified.call_args.kwargs == {"bulk_only": True}
    path = tmp_path / "fm_ablation_ridge.json"
    result = restore(path)
    assert result["n_configurations"] == 96
    assert len(result["folds"]) == result["n_folds"] == 24
    for protocol, count in (("p1_lco", 15), ("p4_lto", 9)):
        rows = result["protocols"][protocol]
        c = rows["arms"]["C"]["per_drug_scc"]["mean"]
        d = rows["arms"]["D"]["per_drug_scc"]["mean"]
        delta = rows["delta_D_C"]["per_drug_scc"]
        assert rows["n_folds"] == delta["n"] == count
        assert delta["mean"] == pytest.approx(d - c)
    json.dumps(result, allow_nan=False)
    extra = {
        "crispr_chronos.npz": "crispr",
        "reference_gene_panels.json": "refs",
        "ctrp_augment": "ctrp",
        "prism_augment": "prism",
    }
    full = replace(exp, signatures={**signatures, **extra})
    selector = Mock(side_effect=AssertionError("must resume FM-only results"))
    monkeypatch.setattr(fm, "_select_alphas", selector)
    assert fm.run(full, verified.return_value, tmp_path) == result
    selector.assert_not_called()
    assert not set(extra).intersection(result["spec"]["dataset"])
    for key in ("groups", "holdout", "hallmark_pathways.npz", "p4_lto_s0.json"):
        changed = replace(full, signatures={**full.signatures, key: "changed"})
        with pytest.raises(ValueError, match="contract"):
            fm.run(changed, verified.return_value, tmp_path)
    with pytest.raises(ValueError, match="signatures"):
        fm.ridge_inputs(replace(exp, signatures={}))
