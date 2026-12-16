"""Synthetic Stage 3 teacher checks. No local assets or pretrained weights required."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from kite_drp.v2.metrics import evaluate_predictions
from kite_drp.v2.student_inputs import V2DatasetBundle
from kite_drp.v2.teachers.data_bridge import Stage3Assets
from kite_drp.v2.teachers.t_fm_priv import (
    NeuralTeacherConfig,
    PrivilegedFMTeacher,
    TeacherMode,
    TeacherResult,
    balanced_huber_loss,
    centered_listwise_kl_loss,
    crispr_aux_loss,
    cross_screen_pair_loss,
    fit_predict_neural_fm_teacher,
    heteroscedastic_nll_loss,
)
from kite_drp.v2.teachers.t_tab import (
    build_inner_fold_views,
    fit_predict_multiview_ridge,
    fit_predict_per_drug_catboost,
    fit_predict_per_drug_elasticnet,
    fit_predict_per_drug_lgbm,
)

N, D, G = 100, 12, 24
TRAIN, VALID, TEST = np.split(np.random.default_rng(1).permutation(N), [72, 86])
BULK = np.random.default_rng(2).normal(size=(N, 16)).astype(np.float32)
DRUG = np.random.default_rng(3).normal(size=(D, 20)).astype(np.float32)


@pytest.fixture(scope="module", autouse=True)
def _one_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def assets() -> Stage3Assets:
    rng = np.random.default_rng(42)
    ge = rng.normal(size=(N, G)).astype(np.float32)
    ge[:, 0] *= 3
    cnv = rng.normal(size=(N, G)).astype(np.float32)
    genes = [f"G{i}" for i in range(G)]
    panel = [7, 0, 4, 5, 1]
    targets = np.zeros((D, G), dtype=np.float32)
    targets[:-1, [0, 2, 7]] = 1
    cells = [f"C{i}" for i in range(N)]
    drugs = [f"D{i}" for i in range(D)]
    lineages = [f"L{i}" for i in range(3)]
    lineage = rng.integers(3, size=N)
    y = np.linspace(0.35, 0.65, D) + 0.2 * np.tanh(ge[:, :1])
    y = (y + rng.normal(scale=0.02, size=y.shape)).astype(np.float32)
    y[TRAIN] = np.where(rng.random((len(TRAIN), D)) < 0.1, np.nan, y[TRAIN])
    bundle = V2DatasetBundle(
        cell_ids=cells,
        drug_ids=drugs,
        drug_names=dict(zip(drugs, drugs, strict=True)),
        ge=ge,
        cnv=cnv,
        panel_mu=rng.binomial(1, 0.3, size=(N, len(panel))).astype(np.float32),
        panel_cna=cnv[:, panel],
        mut_burden=rng.random((N, 1), dtype=np.float32),
        lineage_onehot=np.eye(3, dtype=np.float32)[lineage],
        lineage_names=lineages,
        cell_lineages=[lineages[i] for i in lineage],
        cell_source_groups=cells,
        ge_genes=genes,
        panel_genes=[genes[i] for i in panel],
        drug_morgan=np.zeros((D, 8), dtype=np.float32),
        drug_targets=targets,
        pairs=pd.DataFrame(),
        y_matrix=y,
        obs_mask=np.isfinite(y),
    )
    observed = np.arange(N) % 3 != 0
    scores = rng.normal(size=(N, 8)).astype(np.float32)
    scores[~observed] = np.nan
    return Stage3Assets(
        bundle=bundle,
        canonical_source_groups=cells,
        hallmark_weights=rng.random((5, G), dtype=np.float32),
        hallmark_names=[f"H{i}" for i in range(5)],
        crispr_scores=scores,
        crispr_mask=observed,
        crispr_genes=genes[:8],
        ctrp_augment=None,
        prism_augment=None,
        holdout_lock={},
        drug_smiles=[""] * D,
        drug_target_gene_indices=[np.flatnonzero(row) for row in targets],
    )


def _build(assets: Stage3Assets, bulk: np.ndarray = BULK) -> dict[str, np.ndarray]:
    return build_inner_fold_views(
        assets,
        bulk,
        TRAIN,
        np.r_[VALID, TEST],
        n_hvg_lgbm=8,
        n_hvg_en=12,
        n_hvg_nn=16,
        n_pca_ge=6,
        n_pca_cnv=6,
        n_pca_fm=6,
    )


def test_fold_views_ignore_held_out_rows(assets: Stage3Assets) -> None:
    b = assets.bundle
    views = _build(assets)
    rng = np.random.default_rng(7)

    def perturb(x: np.ndarray) -> np.ndarray:
        changed = x.copy()
        changed[TEST] = rng.normal(size=x[TEST].shape) * 1e5
        return changed

    altered = replace(
        b,
        ge=perturb(b.ge),
        cnv=perturb(b.cnv),
        panel_mu=perturb(b.panel_mu),
        panel_cna=perturb(b.panel_cna),
        mut_burden=perturb(b.mut_burden),
        lineage_onehot=perturb(b.lineage_onehot),
        y_matrix=perturb(b.y_matrix),
    )
    updated = _build(replace(assets, bundle=altered), perturb(BULK))
    assert updated.keys() == views.keys()
    # The unchanged validation rows must also use the exact same fitted transforms.
    fixed = np.r_[TRAIN, VALID]
    for name, view in views.items():
        np.testing.assert_allclose(updated[name][fixed], view[fixed], err_msg=name)
    assert not np.array_equal(updated["ge_std"][TEST], views["ge_std"][TEST])
    for name in ("ge_std", "bulk_fm_std", "hallmark_std"):
        np.testing.assert_allclose(views[name][TRAIN].mean(0), 0, atol=1e-5)
    hvg = np.argsort(-b.ge[TRAIN].var(0))
    for key, count in (("top_hvg_lgbm", 8), ("top_hvg_en", 12), ("top_hvg_nn", 16)):
        np.testing.assert_allclose(views[key], views["ge_std"][:, hvg[:count]])


def test_negative_index_cannot_alias_held_out_cell(assets: Stage3Assets) -> None:
    with pytest.raises(ValueError, match="cell index"):
        build_inner_fold_views(assets, BULK, np.array([0, -1]), np.array([N - 1]))


def test_direct_targets_and_missing_hallmark(assets: Stage3Assets) -> None:
    views = _build(replace(assets, hallmark_names=None, hallmark_weights=None))
    assert "hallmark_std" not in views
    target = views["target_drug_feats"]
    assert target.shape == (N, D, 4)
    b = assets.bundle
    genes = [0, 2, 7]
    expected = np.column_stack(
        (
            b.ge[:, genes].mean(1),
            b.ge[:, genes].max(1),
            b.cnv[:, genes].mean(1),
            b.panel_mu[:, [1, 0]].sum(1),
        )
    )
    np.testing.assert_allclose(target[:, 0], expected)
    np.testing.assert_array_equal(target[:, -1], 0)


def test_tabular_teachers(assets: Stage3Assets, monkeypatch: pytest.MonkeyPatch) -> None:
    views = _build(assets)
    b = assets.bundle
    args = (b.y_matrix, b.obs_mask, TRAIN, TEST)
    targets = views["target_drug_feats"]
    ridge = fit_predict_multiview_ridge(views, *args)
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    trees, backend = fit_predict_per_drug_lgbm(views, targets, *args, n_jobs=2)
    assert backend == "xgboost"
    sparse, stats = fit_predict_per_drug_elasticnet(views, targets, *args, n_jobs=2)
    assert stats["n_ridge_fallback"] == 0
    for pred in (ridge, trees, sparse):
        assert pred.shape == (len(TEST), D)
        assert np.isfinite(pred).all()
        assert np.all(pred.astype(np.float64).std(0) > 1e-7)
    assert ridge.dtype == np.float32
    monkeypatch.setitem(sys.modules, "catboost", None)
    with pytest.raises(ImportError, match="(?i)catboost"):
        fit_predict_per_drug_catboost(views, targets, *args)


def test_low_variance_elasticnet_guard(assets: Stage3Assets) -> None:
    views = _build(assets)
    b = assets.bundle
    # Force a zero L1 solution while keeping genuine, predictable variation.
    pred, stats = fit_predict_per_drug_elasticnet(
        views,
        views["target_drug_feats"],
        b.y_matrix * 1e-3,
        b.obs_mask,
        TRAIN,
        TEST,
        alpha_scale=100.0,
        n_jobs=1,
    )
    assert stats["n_ridge_fallback"] == D
    assert np.isfinite(pred).all()
    assert np.all(pred.astype(np.float64).std(0) > 1e-7)


def test_masked_losses_and_centering() -> None:
    pred = torch.tensor([[0.2, 0.7, 0.4], [0.5, 0.6, 0.7]], requires_grad=True)
    target = torch.tensor([[0.1, 0.8, torch.nan], [torch.nan] * 3])
    mask = target.isfinite()
    std = torch.full((3,), 0.1)
    means = torch.tensor([0.1, 0.7, 0.6])
    balanced = balanced_huber_loss(pred, target, mask, std)
    assert balanced.item() == pytest.approx(0.005 + 0.15 * 0.5)
    kl = centered_listwise_kl_loss(pred, target, mask, means)
    assert kl.item() > 0
    torch.testing.assert_close(
        kl, centered_listwise_kl_loss(pred - means, target - means, mask, torch.zeros(3))
    )
    nll = heteroscedastic_nll_loss(pred, torch.zeros_like(pred), target, mask, std)
    (balanced + kl + nll).backward()
    assert pred.grad is not None and pred.grad.isfinite().all()
    assert torch.count_nonzero(pred.grad[~mask]) == 0
    cells = torch.tensor([1, 0])
    drugs = torch.tensor([2, 1])
    assert cross_screen_pair_loss(pred, cells, drugs, pred[cells, drugs]).item() == 0
    assert crispr_aux_loss(pred, target, torch.zeros(2, dtype=torch.bool)).item() == 0


def test_screen_heads_are_independent_and_bounded() -> None:
    model = PrivilegedFMTeacher(
        {"bulk_fm_std": 4},
        drug_dim=8,
        n_drugs=3,
        enable_cross_screen=True,
        config=NeuralTeacherConfig(hidden_dim=16, latent_dim=8),
    )
    mu = torch.tensor([[0.1, 0.2, 0.3]])
    for screen in ("ctrpv2", "prism"):
        torch.testing.assert_close(model.calibrate(screen, mu), mu)
    model.calibrate("prism", mu)[0, 1].backward()
    torch.testing.assert_close(model.scale["prism"].grad, torch.tensor([0.0, 0.2, 0.0]))
    torch.testing.assert_close(model.shift["prism"].grad, torch.tensor([0.0, 1.0, 0.0]))
    assert model.scale["ctrpv2"].grad is None and model.shift["ctrpv2"].grad is None
    with torch.no_grad():
        model.scale["prism"].copy_(torch.tensor([-1.0, 2.0, 9.0]))
        model.shift["prism"].fill_(0.1)
    expected = mu * torch.tensor([0.25, 2.0, 4.0]) + 0.1
    torch.testing.assert_close(model.calibrate("prism", mu), expected)
    torch.testing.assert_close(model.calibrate("ctrpv2", mu), mu)


@pytest.mark.parametrize("mode", ["t_fm", "t_priv_cross", "t_priv_full"])
def test_neural_teachers(assets: Stage3Assets, mode: TeacherMode) -> None:
    b = assets.bundle
    views = _build(assets)
    if mode == "t_fm":
        views.pop("hallmark_std")
    cells, drugs = np.nonzero(b.obs_mask[TRAIN])
    pairs = (TRAIN[cells], drugs, b.y_matrix[TRAIN[cells], drugs])

    def fit(y: np.ndarray, scores: np.ndarray | None) -> TeacherResult:
        return fit_predict_neural_fm_teacher(
            views,
            DRUG,
            y,
            b.obs_mask,
            TRAIN,
            VALID,
            [VALID, TEST],
            cross_screen_data=None if mode == "t_fm" else {"ctrpv2": pairs, "prism": pairs},
            crispr_scores=scores if mode == "t_priv_full" else None,
            crispr_mask=assets.crispr_mask if mode == "t_priv_full" else None,
            mode=mode,
            config=NeuralTeacherConfig(
                hidden_dim=32, latent_dim=16, epochs=2, patience=2, batch_size=24
            ),
            device="cpu",
            seed=11,
        )

    result = fit(b.y_matrix, assets.crispr_scores)
    assert result["mode"] == mode
    assert 1 <= result["best_epoch"] <= 2
    lookup = result["drug_lookup"]
    assert lookup.shape == (D, 16) and np.isfinite(lookup).all()
    for idx, mu, std, latent in zip(
        (VALID, TEST), result["eval_mu"], result["eval_std"], result["eval_latent"], strict=True
    ):
        assert mu.shape == std.shape == (len(idx), D)
        assert latent.shape == (len(idx), 16)
        assert np.isfinite(mu).all() and np.isfinite(latent).all()
        assert np.isfinite(std).all() and np.all(std > 0)

    # Verify the restored checkpoint's score using the training drug references.
    rows, cols = np.nonzero(b.obs_mask[VALID])
    frame = pd.DataFrame(
        {
            "cell_line_uid": rows,
            "compound_uid": cols,
            "y_true": b.y_matrix[VALID[rows], cols],
            "y_pred": result["eval_mu"][0][rows, cols],
        }
    )
    refs = {str(i): float(v) for i, v in enumerate(np.nanmean(b.y_matrix[TRAIN], axis=0))}
    metrics = evaluate_predictions(frame, drug_ref_mean=refs)
    score = metrics["per_drug_scc"] + 0.35 * metrics["centered_ndcg5"]
    assert result["best_val_score"] == pytest.approx(score, abs=1e-6)

    if mode == "t_priv_full":
        assert assets.crispr_scores is not None
        y_changed, scores_changed = b.y_matrix.copy(), assets.crispr_scores.copy()
        y_changed[TEST] += 1000
        scores_changed[np.r_[VALID, TEST]] += 1000
        other = fit(y_changed, scores_changed)
        assert other["best_epoch"] == result["best_epoch"]
        assert other["best_val_score"] == result["best_val_score"]
        for key in ("eval_mu", "eval_std", "eval_latent", "drug_lookup"):
            np.testing.assert_array_equal(other[key], result[key])


@pytest.mark.parametrize("mode", ["t_fm", "t_priv_cross", "t_priv_full"])
@pytest.mark.parametrize("bad_cell", [VALID[0], TEST[0]])
def test_cross_screen_rejects_single_held_out_cell(
    assets: Stage3Assets, bad_cell: int, mode: TeacherMode
) -> None:
    b = assets.bundle
    drugs = np.arange(3)
    y = np.array([0.1, 0.3, 0.2], dtype=np.float32)
    screens = {
        "ctrpv2": (TRAIN[:3], drugs, y),
        "prism": (np.array([TRAIN[1], bad_cell, TRAIN[2]]), drugs, y),
    }
    with pytest.raises(ValueError, match="prism.*outside in_tr"):
        fit_predict_neural_fm_teacher(
            _build(assets),
            DRUG,
            b.y_matrix,
            b.obs_mask,
            TRAIN,
            VALID,
            [TEST],
            cross_screen_data=screens,
            mode=mode,
            device="cpu",
            config=NeuralTeacherConfig(epochs=1, hidden_dim=32, latent_dim=16),
        )
