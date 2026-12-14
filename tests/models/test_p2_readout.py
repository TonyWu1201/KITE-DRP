"""P2 readout 前向契约：P1 恒等、coverage 回退、无传播、冻结。"""

from __future__ import annotations

import torch

from kite_drp.models.teacher.common import TeacherBatch
from kite_drp.models.teacher.p2_readout import P2ReadoutTeacher
from kite_drp.models.teacher.t0 import T0Teacher


def _backbone() -> T0Teacher:
    return T0Teacher(
        pathway_dim=6,
        morgan_dim=8,
        n_target_genes=10,
        d_model=16,
        hidden=16,
        dropout=0.0,
        target_embed_dim=4,
        n_heads=2,
        n_layers=1,
        top_k=2,
        token_types=True,
        rank_embedding=True,
        cell_readout="attention",
        masked_modalities=True,
        cross_gate=True,
        use_cls_proj=True,
        cls_proj_mode="lowrank",
        cls_proj_rank=2,
        target_branch=True,
        target_gene_layers=1,
        readout="sum",
        use_neighbor=False,
        use_targets=True,
        use_gene_table=True,
        use_target_table=True,
    )


def _batch(
    *,
    n_pairs: int = 3,
    node_values: torch.Tensor | None = None,
    coverage: torch.Tensor | None = None,
    observed: torch.Tensor | None = None,
    has_neighbor: torch.Tensor | None = None,
) -> TeacherBatch:
    generator = torch.Generator().manual_seed(0)
    node_values = (
        node_values
        if node_values is not None
        else torch.tensor(
            [
                [1.0, 1.0, 0.0, 1.0, 0.5, 1.0],
                [-1.0, 1.0, 0.0, 1.0, -0.5, 1.0],
                [0.5, 1.0, 0.0, 1.0, 0.0, 1.0],
                [2.0, 1.0, 0.0, 1.0, 1.0, 1.0],
                [0.2, 1.0, 0.0, 1.0, 0.1, 1.0],
                [0.3, 1.0, 0.0, 1.0, 0.2, 1.0],
            ]
        )
    )
    return TeacherBatch(
        ge=torch.randn(n_pairs, 6, generator=generator),
        mu=torch.rand(n_pairs, 6, generator=generator),
        cnv=torch.randn(n_pairs, 6, generator=generator),
        cnv_mask=torch.ones(n_pairs, dtype=torch.bool),
        morgan=torch.rand(n_pairs, 8, generator=generator),
        target_index=torch.arange(n_pairs * 2),
        target_offset=torch.arange(n_pairs) * 2,
        y=torch.randn(n_pairs, generator=generator),
        y_cls=torch.zeros(n_pairs),
        cls_mask=torch.ones(n_pairs, dtype=torch.bool),
        row_index=torch.arange(n_pairs),
        drug_idx=torch.arange(n_pairs),
        cell_idx=torch.arange(n_pairs),
        ge_mask=torch.ones(n_pairs, dtype=torch.bool),
        mu_mask=torch.ones(n_pairs, dtype=torch.bool),
        target_gene_ids=torch.arange(n_pairs * 2).reshape(n_pairs, 2),
        target_gene_values=torch.randn(n_pairs, 2, 6, generator=generator),
        target_gene_mask=torch.ones(n_pairs, 2, dtype=torch.bool),
        local_node_values=node_values,
        local_node_root=torch.tensor([True, True, False, True, False, True]),
        local_node_pair=torch.tensor([0, 0, 0, 1, 1, 2]),
        local_node_gene=torch.tensor([0, 1, 2, 3, 4, 5]),
        local_node_weight=torch.tensor([1.0, 1.0, 0.4, 1.0, 0.3, 1.0]),
        local_node_hop=torch.tensor([0, 0, 1, 0, 1, 0]),
        local_edge_index=torch.tensor(
            [
                [0, 1, 0, 2, 3, 4],
                [1, 0, 2, 0, 4, 3],
            ]
        ),
        local_edge_weight=torch.tensor([0.9, 0.9, 0.7, 0.7, 0.8, 0.8]),
        local_edge_pair=torch.tensor([0, 0, 0, 0, 1, 1]),
        local_graph_ptr=torch.tensor([0, 3, 5, 6]),
        local_graph_coverage=(
            coverage if coverage is not None else torch.tensor([True, True, False])
        ),
        local_graph_observed=(
            observed if observed is not None else torch.tensor([True, True, False])
        ),
        local_graph_has_neighbor=(
            has_neighbor if has_neighbor is not None else torch.tensor([True, True, False])
        ),
        local_graph_tier=torch.tensor([2, 1, 0]),
    )


def _model(**kwargs: object) -> P2ReadoutTeacher:
    return P2ReadoutTeacher(
        _backbone(),
        n_genes=10,
        hidden=8,
        readout_hidden=16,
        dropout=0.0,
        freeze_backbone=True,
        **kwargs,
    )


def _open_readout(model: P2ReadoutTeacher) -> None:
    with torch.no_grad():
        model.readout[-1].weight.normal_(0.0, 0.1)
        model.readout[-1].bias.fill_(0.1)


def test_p2_identity_at_init() -> None:
    model = _model()
    batch = _batch()
    with torch.no_grad():
        p1 = model.backbone(batch)
        output = model(batch)
    torch.testing.assert_close(output.y_hat, p1.y_hat)
    torch.testing.assert_close(output.logits, p1.logits)


def test_p2_coverage_and_observed_gate() -> None:
    model = _model()
    _open_readout(model)
    batch = _batch()
    with torch.no_grad():
        p1 = model.backbone(batch)
        output = model(batch)
    assert float(output.aux["local_gate"][2]) == 0.0
    torch.testing.assert_close(output.y_hat[2], p1.y_hat[2])
    assert float(output.aux["local_delta"][0].abs()) > 0.0


def test_p2_is_edge_free() -> None:
    model = _model()
    _open_readout(model)
    first = _batch()
    second = _batch()
    second.local_edge_index = torch.zeros((2, 0), dtype=torch.long)
    second.local_edge_weight = torch.zeros(0)
    second.local_edge_pair = torch.zeros(0, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        out_first = model(first)
        out_second = model(second)
    torch.testing.assert_close(out_first.y_hat, out_second.y_hat)


def test_p2_keeps_backbone_frozen() -> None:
    model = _model()
    model.train()
    assert model.training is True
    assert model.backbone.training is False
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert any(parameter.requires_grad for parameter in model.parameters())


def test_p2_handles_no_neighbors_and_empty_nodes() -> None:
    model = _model()
    _open_readout(model)
    batch = _batch(
        coverage=torch.tensor([False, False, False]),
        observed=torch.tensor([False, False, False]),
        has_neighbor=torch.tensor([False, False, False]),
    )
    batch.local_node_pair = torch.zeros(0, dtype=torch.long)
    batch.local_node_values = torch.zeros((0, 6))
    batch.local_node_root = torch.zeros(0, dtype=torch.bool)
    batch.local_node_gene = torch.zeros(0, dtype=torch.long)
    batch.local_node_weight = torch.zeros(0)
    batch.local_node_hop = torch.zeros(0, dtype=torch.long)
    batch.local_graph_ptr = torch.zeros(4, dtype=torch.long)
    with torch.no_grad():
        output = model(batch)
    assert torch.isfinite(output.y_hat).all()


def test_p2_mean_pool_matches_contract() -> None:
    model = _model(pool="mean")
    _open_readout(model)
    with torch.no_grad():
        output = model(_batch())
    assert torch.isfinite(output.y_hat).all()
    assert float(output.aux["local_delta"][0].abs()) > 0.0
