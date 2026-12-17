"""Stage 4 student architecture, missing-mask and sentinel gate checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from kite_drp.v2.distill.data import apply_block_dropout, build_fold_block_inputs
from kite_drp.v2.models.sentinel import (
    ConcreteTopKSelector,
    aggregate_seed_panels,
    jaccard_index,
    select_hvg_panel,
    select_prior_panel,
)
from kite_drp.v2.models.student import (
    StudentConfig,
    StudentNet,
    count_parameters,
    make_student_config,
)
from kite_drp.v2.student_inputs import V2DatasetBundle


def _tiny_config(**overrides: object) -> StudentConfig:
    base: dict[str, object] = {
        "mut_dim": 5,
        "cna_dim": 5,
        "tmb_dim": 1,
        "lineage_dim": 3,
        "rna_dim": 12,
        "block_rank": 6,
        "hidden_dim": 24,
        "depth": 2,
        "dropout": 0.0,
        "n_drugs": 6,
        "drug_dim": 8,
        "n_pathways": 4,
        "crispr_dim": 7,
        "crispr_hidden": 10,
        "sigma_rank": 4,
        "new_drug_input_dim": 9,
        "new_drug_hidden": 12,
    }
    base.update(overrides)
    return StudentConfig(**base)  # type: ignore[arg-type]


def test_real_tier_budgets_and_edge_drug_table() -> None:
    for rna_dim in (0, 64, 128, 256):
        cfg = make_student_config("lite", rna_dim=rna_dim)
        model = StudentNet(cfg)
        n = count_parameters(model)
        assert 0.30e6 <= n <= 0.80e6, (rna_dim, n)
        assert cfg.drug_dim == 64
        assert cfg.n_drugs * cfg.drug_dim == 286 * 64
        assert 286 * 64 < 20 * 1024
    for rna_dim, upper in ((0, 1.20e6), (128, 1.30e6), (256, 1.30e6), (944, 1.35e6)):
        model = StudentNet(make_student_config("standard", rna_dim=rna_dim))
        n = count_parameters(model)
        assert 1.15e6 <= n <= upper, (rna_dim, n)
    assert make_student_config("lite", rna_dim=0).n_blocks == 4
    assert make_student_config("lite", rna_dim=64).n_blocks == 5


def test_missing_blocks_raise_sigma_without_nans() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = StudentNet(cfg).eval()
    x = torch.randn(4, cfg.total_input_dim)
    avail = torch.ones(4, cfg.n_blocks)
    miss = torch.zeros(4, cfg.n_blocks)
    full = model(x, avail, miss)
    assert full["mu"].shape == (4, 6)
    assert full["sigma"].shape == (4, 6)
    assert (full["sigma"] > 0).all()

    # Drop RNA block and zero-fill its features, matching the deployment missing-view contract.
    drop = torch.zeros(4, cfg.n_blocks, dtype=torch.bool)
    drop[:, cfg.block_specs().index(next(s for s in cfg.block_specs() if s.name == "rna"))] = True
    x_missing = x.clone()
    rna_slice = cfg.block_slices()["rna"]
    x_missing[:, rna_slice] = 0.0
    avail_missing = avail.clone()
    miss_missing = miss.clone()
    rna_col = len(cfg.block_specs()) - 1
    avail_missing[:, rna_col] = 0.0
    miss_missing[:, rna_col] = 1.0
    dropped = model(x_missing, avail_missing, miss_missing)
    assert (dropped["sigma"] > full["sigma"]).all()

    # Partial missingness without dropping the whole block also increases sigma.
    avail_partial = avail.clone()
    miss_partial = torch.full_like(miss, 0.4)
    partial = model(x, avail_partial, miss_partial)
    assert partial["sigma"].mean() > full["sigma"].mean()

    # All blocks absent: finite prior-like output and strictly larger uncertainty.
    x_all = torch.zeros_like(x)
    avail_all = torch.zeros_like(avail)
    miss_all = torch.ones_like(miss)
    all_missing = model(x_all, avail_all, miss_all)
    assert torch.isfinite(all_missing["mu"]).all()
    assert torch.isfinite(all_missing["sigma"]).all()
    assert (all_missing["sigma"] > dropped["sigma"]).all()
    assert torch.isfinite(all_missing["pathway"]).all()


def test_static_drug_bank_gemm_new_drug_and_teacher_init() -> None:
    torch.manual_seed(11)
    cfg = _tiny_config()
    model = StudentNet(cfg).eval()
    x = torch.randn(3, cfg.total_input_dim)
    out = model(x)
    h = out["cell_latent"]
    expected_mu = out["z"] @ model.drug_embedding.T + model.drug_bias + model.cell_bias(h)
    assert torch.allclose(out["mu"], expected_mu, atol=1e-6)
    new_feat = torch.randn(2, cfg.new_drug_input_dim)
    out_new = model(x, new_drug_features=new_feat)
    assert out_new["new_drug_mu"].shape == (3, 2)
    assert out_new["new_drug_sigma"].shape == (3, 2)
    assert out_new["new_drug_embedding"].shape == (2, cfg.drug_dim)
    assert (out_new["new_drug_sigma"] > 0).all()
    teacher_lookup = torch.randn(cfg.n_drugs, 12)
    model.init_drug_bank_from_teacher(teacher_lookup)
    assert torch.isfinite(model.drug_embedding).all()
    assert float(model.drug_embedding.detach().std()) > 0.0
    with pytest.raises(ValueError):
        model.init_drug_bank_from_teacher(torch.randn(cfg.n_drugs + 1, 12))


def test_pathway_soft_bottleneck_changes_z_and_has_gradients() -> None:
    torch.manual_seed(3)
    cfg = _tiny_config()
    model = StudentNet(cfg)
    x = torch.randn(4, cfg.total_input_dim)
    out = model(x)
    assert out["pathway"].shape == (4, 4)
    assert (
        torch.autograd.grad(out["mu"].sum(), model.pathway_to_z.weight, retain_graph=True)[0]
        .abs()
        .sum()
        > 0
    )
    no_inject = StudentNet(_tiny_config(pathway_inject=False))
    assert no_inject.pathway_to_z is None


def test_concrete_topk_exact_budget_and_straight_through_gradient() -> None:
    torch.manual_seed(2)
    selector = ConcreteTopKSelector(n_genes=20, k=5, temperature=1.0)
    x = torch.randn(3, 20)
    selector.train()
    gated, info = selector(x)
    assert info["hard"].sum().item() == pytest.approx(5.0)
    assert info["weights"].sum().item() == pytest.approx(5.0)
    assert (info["hard"] == 0).logical_or(info["hard"] == 1).all()
    assert gated.shape == x.shape
    loss = gated.square().sum() + 0.1 * (info["weights"].sum() - 5.0) ** 2
    loss.backward()
    assert selector.logits.grad is not None
    assert selector.logits.grad.abs().sum() > 0
    selector.eval()
    _, info_eval = selector(x)
    assert info_eval["hard"].sum().item() == pytest.approx(5.0)
    assert len(selector.selected_indices()) == 5
    assert np.all(np.diff(selector.selected_indices()) > 0)
    with pytest.raises(ValueError):
        ConcreteTopKSelector(10, 11)


def test_selector_panels_stability_and_baselines() -> None:
    rng = np.random.default_rng(1)
    ge = rng.normal(size=(30, 40)).astype(np.float32)
    ge[:, 0] *= 10
    ge[:, 1] *= 9
    hvg = select_hvg_panel(ge, np.arange(20), 2)
    assert hvg.tolist() == [0, 1]
    panel = select_prior_panel([2, 2, 3, 100], 40, 4, ge=ge, train_idx=np.arange(20))
    assert len(panel) == 4 and len(set(panel)) == 4 and 0 in panel
    assert jaccard_index([1, 2], [2, 3]) == pytest.approx(1.0 / 3.0)
    agg = aggregate_seed_panels(
        [np.array([3.0, 2.0, 1.0, 0.0]), np.array([3.1, 1.9, 0.2, 0.1])], k=2
    )
    assert agg["indices"] == [0, 1]
    assert agg["seed_mean_jaccard"] == pytest.approx(1.0)


def _bundle(n_cells: int = 24, n_drugs: int = 4, n_genes: int = 6) -> V2DatasetBundle:
    rng = np.random.default_rng(5)
    ge = rng.normal(size=(n_cells, n_genes)).astype(np.float32)
    cnv = rng.normal(size=(n_cells, n_genes)).astype(np.float32)
    ge[0, 0] = np.nan
    y = rng.uniform(0.2, 0.8, size=(n_cells, n_drugs)).astype(np.float32)
    genes = [f"G{i}" for i in range(n_genes)]
    cells = [f"C{i}" for i in range(n_cells)]
    drugs = [f"D{i}" for i in range(n_drugs)]
    lineage = np.eye(2, dtype=np.float32)[np.arange(n_cells) % 2]
    return V2DatasetBundle(
        cell_ids=cells,
        drug_ids=drugs,
        drug_names=dict(zip(drugs, drugs, strict=True)),
        ge=ge,
        cnv=cnv,
        panel_mu=rng.binomial(1, 0.3, size=(n_cells, 3)).astype(np.float32),
        panel_cna=cnv[:, :3],
        mut_burden=rng.random((n_cells, 1), dtype=np.float32),
        lineage_onehot=lineage,
        lineage_names=["A", "B"],
        cell_lineages=["A", "B"] * (n_cells // 2),
        cell_source_groups=[f"S{i // 2}" for i in range(n_cells)],
        ge_genes=genes,
        panel_genes=genes[:3],
        drug_morgan=rng.normal(size=(n_drugs, 8)).astype(np.float32),
        drug_targets=np.zeros((n_drugs, n_genes), dtype=np.float32),
        pairs=pd.DataFrame(),
        y_matrix=y,
        obs_mask=np.isfinite(y),
    )


def test_fold_block_inputs_only_fit_scaler_on_train_and_respect_dropout() -> None:
    bundle = _bundle()
    train_idx = np.arange(16)
    blocks = build_fold_block_inputs(bundle, train_idx, rna_gene_indices=[0, 2, 4])
    assert blocks.block_names == ("mut", "cna", "tmb", "lineage", "rna")
    assert blocks.x.shape == (24, 3 + 3 + 1 + 2 + 3)
    assert blocks.avail.shape == (24, 5)
    assert blocks.avail[:, -1].all()

    modified = _bundle()
    modified.ge[20:] += 1000.0
    modified.panel_cna[20:] += 1000.0
    blocks2 = build_fold_block_inputs(modified, train_idx, rna_gene_indices=[0, 2, 4])
    np.testing.assert_allclose(blocks.x[:16], blocks2.x[:16], atol=1e-6)
    assert not np.allclose(blocks.x[20:], blocks2.x[20:])

    drop = np.zeros((24, 5), dtype=bool)
    drop[3, -1] = True
    x2, avail2, miss2 = apply_block_dropout(blocks.x, blocks.avail, blocks.miss_rate, blocks, drop)
    assert np.all(x2[3, blocks.slices["rna"]] == 0.0)
    assert avail2[3, -1] == 0.0 and miss2[3, -1] == 1.0
    assert np.array_equal(x2[2], blocks.x[2])


def test_missing_aware_model_handles_fold_block_tensors() -> None:
    bundle = _bundle()
    blocks = build_fold_block_inputs(bundle, np.arange(16), rna_gene_indices=[0, 2, 4])
    cfg = _tiny_config(
        mut_dim=3,
        cna_dim=3,
        lineage_dim=2,
        rna_dim=3,
        n_drugs=4,
        new_drug_input_dim=5,
    )
    model = StudentNet(cfg).eval()
    out = model(
        torch.as_tensor(blocks.x[:3]),
        torch.as_tensor(blocks.avail[:3]),
        torch.as_tensor(blocks.miss_rate[:3]),
    )
    assert torch.isfinite(out["sigma"]).all()
    assert out["sigma"].shape == (3, 4)
    assert out["block_weights"].min() >= 0.0 and out["block_weights"].max() <= 1.0
    np.testing.assert_allclose(out["block_weights"].sum(dim=1).detach().numpy(), 1.0, atol=1e-5)
