"""T3-DG 前向契约：P1 恒等、coverage 回退、冻结、动态边与批不变。"""

from __future__ import annotations

import copy

import torch

from kite_drp.models.teacher.common import TeacherBatch
from kite_drp.models.teacher.t0 import T0Teacher
from kite_drp.models.teacher.t3_dgraph import T3DynamicTeacher, count_t3_parameters


def _backbone(*, d_model: int = 8, top_k: int = 2) -> T0Teacher:
    return T0Teacher(
        pathway_dim=6,
        morgan_dim=8,
        n_target_genes=10,
        d_model=d_model,
        hidden=d_model,
        dropout=0.0,
        target_embed_dim=4,
        n_heads=2,
        n_layers=1,
        top_k=top_k,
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
    coverage: torch.Tensor | None = None,
    node_values: torch.Tensor | None = None,
) -> TeacherBatch:
    generator = torch.Generator().manual_seed(0)
    coverage = coverage if coverage is not None else torch.tensor([True, True, False])
    node_values = node_values if node_values is not None else torch.randn(6, 6, generator=generator)
    node_pair = torch.tensor([0, 0, 0, 1, 1, 2])
    node_root = torch.tensor([True, True, False, True, False, True])
    edge_index = torch.tensor(
        [
            [0, 1, 0, 2, 3, 4],
            [1, 0, 2, 0, 4, 3],
        ]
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
        local_node_root=node_root,
        local_node_pair=node_pair,
        local_node_gene=torch.arange(6),
        local_node_gene_target=torch.tensor([True, True, False, True, False, True]),
        local_node_weight=torch.tensor([1.0, 1.0, 0.4, 1.0, 0.3, 1.0]),
        local_node_hop=torch.tensor([0, 0, 1, 0, 1, 0]),
        local_node_prior=torch.randn(6, 4, generator=generator),
        local_edge_index=edge_index,
        local_edge_weight=torch.tensor([0.9, 0.9, 0.7, 0.7, 0.8, 0.8]),
        local_edge_pair=torch.tensor([0, 0, 0, 0, 1, 1]),
        local_graph_ptr=torch.tensor([0, 3, 5, 6]),
        local_graph_coverage=coverage,
        local_graph_observed=torch.tensor([True, True, False]),
        local_graph_has_neighbor=torch.tensor([True, True, False]),
        local_graph_tier=torch.tensor([2, 1, 0]),
    )


def _model(**kwargs) -> T3DynamicTeacher:
    graph_layers = int(kwargs.pop("graph_layers", 2))
    return T3DynamicTeacher(
        _backbone(),
        node_value_dim=6,
        prior_dim=4,
        graph_hidden=8,
        graph_layers=graph_layers,
        edge_hidden=8,
        context_dim=4,
        gate_hidden=4,
        prior_hidden=16,
        dropout=0.0,
        freeze_backbone=True,
        **kwargs,
    )


def test_t3_identity_at_init() -> None:
    model = _model()
    batch = _batch()
    with torch.no_grad():
        p1 = model.backbone(batch)
        output = model(batch)
    torch.testing.assert_close(output.y_hat, p1.y_hat)
    torch.testing.assert_close(output.logits, p1.logits)
    assert float(output.aux["dg_gate"].abs().max()) == 0.0
    assert float(output.aux["dg_edge_residual"]) == 0.0


def test_t3_uncovered_rows_are_exact_p1() -> None:
    model = _model()
    batch = _batch()
    # 打开 gate 与动态边，确认 coverage=False 的药仍精确回退 P1。
    with torch.no_grad():
        model.prior.gate_mlp[-1].weight.normal_(0.0, 0.1)
        model.prior.gate_mlp[-1].bias.fill_(1.0)
        model.prior.edge_mlp[-1].weight.normal_(0.0, 0.1)
    with torch.no_grad():
        p1 = model.backbone(batch)
        output = model(batch)
    assert float(output.aux["dg_gate"][2]) == 0.0
    # 第 3 个 pair 的 correction 为 0，因此 y_hat 应等于 P1。
    torch.testing.assert_close(output.y_hat[2], p1.y_hat[2])


def test_t3_keeps_backbone_frozen() -> None:
    model = _model()
    model.train()
    assert model.training is True
    assert model.backbone.training is False
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert any(parameter.requires_grad for parameter in model.prior.parameters())


def test_t3_dynamic_edges_react_to_cell_state() -> None:
    model = _model()
    model.eval()
    with torch.no_grad():
        model.prior.gate_mlp[-1].weight.normal_(0.0, 0.2)
        model.prior.gate_mlp[-1].bias.fill_(0.5)
        model.prior.edge_mlp[-1].weight.normal_(0.0, 0.2)
        first = _batch(node_values=torch.zeros(6, 6))
        second = _batch(node_values=torch.ones(6, 6))
        out_first = model(first)
        out_second = model(second)
    assert not torch.allclose(out_first.y_hat, out_second.y_hat)
    assert float(out_first.aux["dg_edge_residual"]) > 0.0
    assert float(out_second.aux["dg_edge_residual"]) > 0.0


def test_t3_handles_empty_edges_and_nodes() -> None:
    model = _model()
    batch = _batch()
    batch.local_edge_index = torch.zeros((2, 0), dtype=torch.long)
    batch.local_edge_weight = torch.zeros(0)
    batch.local_edge_pair = torch.zeros(0, dtype=torch.long)
    batch.local_node_pair = torch.zeros(0, dtype=torch.long)
    batch.local_node_values = torch.zeros((0, 6))
    batch.local_node_root = torch.zeros(0, dtype=torch.bool)
    batch.local_node_weight = torch.zeros(0)
    batch.local_node_hop = torch.zeros(0, dtype=torch.long)
    batch.local_node_prior = torch.zeros((0, 4))
    batch.local_graph_ptr = torch.zeros(4, dtype=torch.long)
    with torch.no_grad():
        output = model(batch)
    assert torch.isfinite(output.y_hat).all()
    assert torch.isfinite(output.logits).all()


def test_t3_checkpoint_load_keeps_prior() -> None:
    model = _model()
    backbone_state = copy.deepcopy(model.backbone.state_dict())
    prior_state = copy.deepcopy(model.prior.state_dict())
    model.load_p1_checkpoint(backbone_state)
    for key, value in model.prior.state_dict().items():
        torch.testing.assert_close(value, prior_state[key])


def test_t3_parameter_count() -> None:
    model = _model()
    counts = count_t3_parameters(model)
    assert counts["total"] > counts["backbone"] > 0
    assert counts["prior"] > 0
    assert counts["trainable"] == counts["prior"]


def test_t3_static_and_zero_layer_paths() -> None:
    model = _model(use_dynamic_edges=False, graph_layers=0)
    batch = _batch()
    with torch.no_grad():
        output = model(batch)
    assert torch.isfinite(output.y_hat).all()
    assert float(output.aux["dg_edge_residual"]) == 0.0


def test_t3_zero_layer_autocast_dtype() -> None:
    """graph_layers=0 时 hidden 可能被 autocast 成低精度，聚合缓冲需同 dtype。"""
    model = _model(use_dynamic_edges=False, graph_layers=0)
    batch = _batch()
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        output = model(batch)
    assert torch.isfinite(output.y_hat).all()
