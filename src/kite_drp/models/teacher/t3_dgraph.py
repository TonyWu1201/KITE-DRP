"""T3-DG：P1 + 动态图先验 + gated latent correction（无第二塔）。

设计依据（``literature_reviews/DTI&PPI`` + 本项目 T1-local/T2 实测）：

- DGP-LA 的消融显示 ``dynamic refined graph 0.552 > static PPI 0.545``；
  先验应进入 latent，而不是拼成固定输入特征；
- T2 的第二塔（2.8M 可训练参数）主要提供“独立第二套编码 + 融合”，
  先验本身相对 permute 只有 +0.0003/+0.0008；因此本模型不再建塔，
  只保留一个 ~50–120k 参数的动态图 adapter；
- 动态图只做“从直接靶点出发的 support 传播”，避免变成另一个通用
  drug/cell 编码器；gate 初始 0，初始化时严格等于 P1。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kite_drp.models.teacher.common import TeacherBatch, TeacherOutput
from kite_drp.models.teacher.t0 import T0Teacher


@dataclass
class GraphPriorOutput:
    correction: Tensor
    gate: Tensor
    aux_residual: Tensor
    aux_logits: Tensor
    edge_residual: Tensor
    support_mean: Tensor


class DynamicGraphPrior(nn.Module):
    """target support 在动态细化图上的传播 + gated latent correction。"""

    def __init__(
        self,
        *,
        d_model: int,
        node_value_dim: int = 6,
        prior_dim: int = 8,
        graph_hidden: int = 32,
        graph_layers: int = 2,
        edge_hidden: int = 32,
        context_dim: int = 16,
        gate_hidden: int = 32,
        prior_hidden: int = 128,
        dropout: float = 0.1,
        use_dynamic_edges: bool = True,
        use_cell_edges: bool = True,
        edge_scale: float = 1.0,
        max_hop: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.node_value_dim = int(node_value_dim)
        self.prior_dim = int(prior_dim)
        self.graph_hidden = int(graph_hidden)
        self.graph_layer_count = max(int(graph_layers), 0)
        self.edge_hidden = int(edge_hidden)
        self.context_dim = int(context_dim)
        self.use_dynamic_edges = bool(use_dynamic_edges)
        self.use_cell_edges = bool(use_cell_edges)
        self.edge_scale = float(edge_scale)
        self.max_hop = max(int(max_hop), 1)

        node_in_dim = self.node_value_dim + self.prior_dim + 3
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, self.edge_hidden),
            nn.GELU(),
            nn.LayerNorm(self.edge_hidden),
        )
        self.context_proj = nn.Sequential(
            nn.Linear(2 * self.d_model, self.context_dim),
            nn.GELU(),
            nn.LayerNorm(self.context_dim),
        )
        if self.use_dynamic_edges:
            edge_in_dim = 4 * self.edge_hidden + self.context_dim + 3
            self.edge_mlp = nn.Sequential(
                nn.Linear(edge_in_dim, self.edge_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.edge_hidden, 1),
            )
            # 初始化时动态边残差为 0：模型严格从静态 STRING 图出发。
            nn.init.zeros_(self.edge_mlp[-1].weight)
            nn.init.zeros_(self.edge_mlp[-1].bias)
        else:
            self.edge_mlp = None

        self.node_init = nn.Linear(1, self.graph_hidden)
        # 把 cell-specific 节点特征注入传播初态；否则 support 传播只依赖
        # roots，prior_latent 会退化成药物级常数，无法改变逐药 SCC。
        self.node_state_proj = nn.Linear(self.edge_hidden, self.graph_hidden)
        self.graph_layers = nn.ModuleList(
            nn.Linear(self.graph_hidden, self.graph_hidden, bias=False)
            for _ in range(self.graph_layer_count)
        )
        self.layer_norms = nn.ModuleList(
            nn.LayerNorm(self.graph_hidden) for _ in range(self.graph_layer_count)
        )
        self.support_readout = nn.Linear(self.graph_hidden, 1)
        self.prior_adapter = nn.Sequential(
            nn.Linear(2 * self.graph_hidden, int(prior_hidden)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(prior_hidden), self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.reliability_dim = 8
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * self.graph_hidden + self.reliability_dim, int(gate_hidden)),
            nn.GELU(),
            nn.Linear(int(gate_hidden), 1),
        )
        # gate 初始 0：初始化时 correction=0，T3 == P1。
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        # 辅助头接在 prior_adapter 之后：gate 初始 0 时主损失对 adapter
        # 的梯度为 0，靠 dg_weight 深监督先把图表征/映射训起来。
        self.aux_head = nn.Linear(self.d_model, 1)
        self.aux_cls_head = nn.Linear(self.d_model, 1)

    def _node_features(self, batch: TeacherBatch) -> Tensor:
        values = batch.local_node_values
        if values is None:
            raise ValueError("T3 需要 batch.local_node_values")
        values = values.float()
        if not self.use_cell_edges:
            values = torch.zeros_like(values)
        prior = (
            batch.local_node_prior.float()
            if batch.local_node_prior is not None
            else values.new_zeros((values.size(0), self.prior_dim))
        )
        root = (
            batch.local_node_root.float().unsqueeze(-1)
            if batch.local_node_root is not None
            else values.new_zeros((values.size(0), 1))
        )
        weight = (
            batch.local_node_weight.float().unsqueeze(-1)
            if batch.local_node_weight is not None
            else values.new_ones((values.size(0), 1))
        )
        hop = (
            batch.local_node_hop.float().unsqueeze(-1) / float(self.max_hop)
            if batch.local_node_hop is not None
            else values.new_zeros((values.size(0), 1))
        )
        return torch.cat([values, prior, root, weight, hop], dim=-1)

    def forward(
        self,
        batch: TeacherBatch,
        *,
        z_pair: Tensor,
        z_cell: Tensor,
    ) -> GraphPriorOutput:
        if batch.local_node_pair is None or batch.local_graph_ptr is None:
            raise ValueError("T3 需要 batch.local_node_pair/local_graph_ptr")
        if batch.local_edge_index is None or batch.local_edge_weight is None:
            raise ValueError("T3 需要 batch.local_edge_index/local_edge_weight")

        node_pair = batch.local_node_pair.long()
        node_pair = node_pair.to(z_pair.device)
        n_pairs = int(z_pair.size(0))
        device = z_pair.device
        eps = torch.finfo(z_pair.dtype).eps

        h_node = self.node_encoder(self._node_features(batch).to(device))
        edge_index = batch.local_edge_index.long().to(device)
        static_weight = batch.local_edge_weight.float().to(device)
        edge_pair = (
            batch.local_edge_pair.long().to(device)
            if batch.local_edge_pair is not None
            else torch.zeros_like(static_weight, dtype=torch.long)
        )
        node_root = (
            batch.local_node_root.float().to(device)
            if batch.local_node_root is not None
            else torch.zeros(h_node.size(0), dtype=h_node.dtype, device=device)
        )

        if edge_index.numel():
            src, dst = edge_index[0], edge_index[1]
            if self.edge_mlp is not None:
                context = self.context_proj(torch.cat([z_pair, z_cell], dim=-1))
                q_edge = context[edge_pair]
                edge_input = torch.cat(
                    [
                        h_node[src],
                        h_node[dst],
                        (h_node[src] - h_node[dst]).abs(),
                        h_node[src] * h_node[dst],
                        q_edge,
                        static_weight.unsqueeze(-1),
                        node_root[src].unsqueeze(-1),
                        node_root[dst].unsqueeze(-1),
                    ],
                    dim=-1,
                )
                delta = self.edge_scale * torch.tanh(self.edge_mlp(edge_input).squeeze(-1))
            else:
                delta = static_weight.new_zeros(static_weight.shape)
            edge_weight = torch.clamp(static_weight + delta, min=0.0, max=1.0)
        else:
            src = torch.zeros(0, dtype=torch.long, device=device)
            dst = src
            delta = static_weight.new_zeros(static_weight.shape)
            edge_weight = static_weight

        support = (
            node_root * batch.local_node_weight.float().to(device)
            if batch.local_node_weight is not None
            else node_root
        )
        hidden = self.node_init(support.unsqueeze(-1).to(h_node.dtype)) + self.node_state_proj(
            h_node
        )
        for layer, norm in zip(self.graph_layers, self.layer_norms, strict=False):
            degree = h_node.new_zeros(h_node.size(0))
            if edge_weight.numel():
                degree = degree.index_add(0, dst, edge_weight)
                aggregate = h_node.new_zeros(h_node.shape)
                aggregate = aggregate.index_add(0, dst, hidden[src] * edge_weight.unsqueeze(-1))
            else:
                aggregate = h_node.new_zeros(h_node.shape)
            # 自环，避免孤立节点（尤其单靶点药）状态被清零。
            degree = degree + 1.0
            aggregate = aggregate + hidden
            hidden = F.gelu(layer(aggregate / degree.clamp_min(eps).unsqueeze(-1)))
            hidden = norm(hidden)

        support_out = torch.tanh(self.support_readout(hidden).squeeze(-1))
        counts = hidden.new_zeros(n_pairs)
        counts = counts.index_add(0, node_pair, hidden.new_ones(h_node.size(0)))
        mean_hidden = hidden.new_zeros((n_pairs, self.graph_hidden))
        mean_hidden = mean_hidden.index_add(0, node_pair, hidden)
        mean_hidden = mean_hidden / counts.clamp_min(1.0).unsqueeze(-1)
        max_hidden = hidden.new_full((n_pairs, self.graph_hidden), float("-inf"))
        if hidden.size(0):
            max_hidden = max_hidden.scatter_reduce(
                0,
                node_pair.unsqueeze(-1).expand(-1, self.graph_hidden),
                hidden,
                reduce="amax",
                include_self=True,
            )
        max_hidden = torch.where(
            counts.unsqueeze(-1) > 0,
            max_hidden,
            hidden.new_zeros(max_hidden.shape),
        )
        prior_latent = torch.cat([mean_hidden, max_hidden], dim=-1)

        reliability = self._reliability(
            batch,
            node_pair=node_pair,
            edge_pair=edge_pair,
            edge_weight=edge_weight,
            n_pairs=n_pairs,
            device=device,
        )
        gate = torch.tanh(self.gate_mlp(torch.cat([prior_latent, reliability], dim=-1))).squeeze(-1)
        coverage = self._coverage(batch, n_pairs=n_pairs, device=device)
        gate = gate * coverage.to(gate.dtype)
        graph_repr = self.prior_adapter(prior_latent)
        correction = graph_repr * gate.unsqueeze(-1)
        aux_residual = self.aux_head(graph_repr).squeeze(-1)
        aux_logits = self.aux_cls_head(graph_repr).squeeze(-1)
        edge_residual = delta.abs().mean() if delta.numel() else delta.new_zeros(())
        support_mean = (
            support_out.abs().mean() if support_out.numel() else support_out.new_zeros(())
        )
        return GraphPriorOutput(
            correction=correction,
            gate=gate,
            aux_residual=aux_residual,
            aux_logits=aux_logits,
            edge_residual=edge_residual,
            support_mean=support_mean,
        )

    def _coverage(self, batch: TeacherBatch, *, n_pairs: int, device: torch.device) -> Tensor:
        if batch.local_graph_coverage is not None:
            coverage = batch.local_graph_coverage.to(device=device, dtype=torch.bool)
        else:
            coverage = torch.ones(n_pairs, dtype=torch.bool, device=device)
        if batch.local_graph_observed is not None:
            coverage = coverage & batch.local_graph_observed.to(device=device, dtype=torch.bool)
        return coverage

    def _reliability(
        self,
        batch: TeacherBatch,
        *,
        node_pair: Tensor,
        edge_pair: Tensor,
        edge_weight: Tensor,
        n_pairs: int,
        device: torch.device,
    ) -> Tensor:
        n_nodes = int(node_pair.numel())
        n_edges = int(edge_weight.numel())
        coverage = self._coverage(batch, n_pairs=n_pairs, device=device).float()
        tier = (
            batch.local_graph_tier.long().to(device)
            if batch.local_graph_tier is not None
            else torch.zeros(n_pairs, dtype=torch.long, device=device)
        )
        tier_onehot = F.one_hot(tier.clamp(0, 2), num_classes=3).to(edge_weight.dtype)
        root = (
            batch.local_node_root.float().to(device)
            if batch.local_node_root is not None
            else torch.zeros(n_nodes, dtype=edge_weight.dtype, device=device)
        )
        n_roots = torch.zeros(n_pairs, dtype=edge_weight.dtype, device=device)
        n_nonroot = torch.zeros_like(n_roots)
        if n_nodes:
            n_roots = n_roots.index_add(0, node_pair, root)
            n_nonroot = n_nonroot.index_add(0, node_pair, 1.0 - root)
        node_count = torch.zeros(n_pairs, dtype=edge_weight.dtype, device=device)
        if n_nodes:
            node_count = node_count.index_add(
                0, node_pair, torch.ones(n_nodes, dtype=edge_weight.dtype, device=device)
            )
        max_nodes = max(int(node_count.max().item()) if n_nodes else 1, 1)
        mean_edge = torch.zeros(n_pairs, dtype=edge_weight.dtype, device=device)
        n_edges_per_pair = torch.zeros(n_pairs, dtype=edge_weight.dtype, device=device)
        if n_edges:
            mean_edge = mean_edge.index_add(0, edge_pair, edge_weight)
            n_edges_per_pair = n_edges_per_pair.index_add(
                0, edge_pair, torch.ones(n_edges, dtype=edge_weight.dtype, device=device)
            )
            mean_edge = mean_edge / n_edges_per_pair.clamp_min(1.0)
        frac_observed = torch.zeros(n_pairs, dtype=edge_weight.dtype, device=device)
        if n_nodes and batch.local_node_values is not None:
            observed = (
                (batch.local_node_values.float()[:, [1, 3, 5]] > 0)
                .any(dim=-1)
                .to(edge_weight.dtype)
            )
            frac_observed = frac_observed.index_add(0, node_pair, observed)
            frac_observed = frac_observed / n_roots.new_zeros(n_pairs).index_add(
                0, node_pair, torch.ones(n_nodes, dtype=edge_weight.dtype, device=device)
            ).clamp_min(1.0)
        scale = float(max(max_nodes, 1))
        return torch.stack(
            [
                coverage,
                tier_onehot[:, 0],
                tier_onehot[:, 1],
                tier_onehot[:, 2],
                n_roots / scale,
                n_nonroot / scale,
                mean_edge,
                frac_observed,
            ],
            dim=-1,
        )


class T3DynamicTeacher(nn.Module):
    """P1 backbone（可冻结）+ 动态图先验 + 单一预测头。"""

    def __init__(
        self,
        backbone: T0Teacher,
        *,
        node_value_dim: int = 6,
        prior_dim: int = 8,
        graph_hidden: int = 32,
        graph_layers: int = 2,
        edge_hidden: int = 32,
        context_dim: int = 16,
        gate_hidden: int = 32,
        prior_hidden: int = 128,
        dropout: float = 0.1,
        freeze_backbone: bool = True,
        use_dynamic_edges: bool = True,
        use_cell_edges: bool = True,
        edge_scale: float = 1.0,
        max_hop: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = bool(freeze_backbone)
        self.d_model = int(backbone.d_model)
        self.prior = DynamicGraphPrior(
            d_model=self.d_model,
            node_value_dim=node_value_dim,
            prior_dim=prior_dim,
            graph_hidden=graph_hidden,
            graph_layers=graph_layers,
            edge_hidden=edge_hidden,
            context_dim=context_dim,
            gate_hidden=gate_hidden,
            prior_hidden=prior_hidden,
            dropout=dropout,
            use_dynamic_edges=use_dynamic_edges,
            use_cell_edges=use_cell_edges,
            edge_scale=edge_scale,
            max_hop=max_hop,
        )
        if self.freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> T3DynamicTeacher:
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _p1_forward(self, batch: TeacherBatch) -> TeacherOutput:
        if self.freeze_backbone:
            with torch.no_grad():
                self.backbone.eval()
                return self.backbone(batch)
        return self.backbone(batch)

    def forward(self, batch: TeacherBatch) -> TeacherOutput:
        if batch.drug_idx is None or batch.cell_idx is None:
            raise ValueError("T3 需要 batch.drug_idx 与 batch.cell_idx")
        p1 = self._p1_forward(batch)
        graph = self.prior(
            batch,
            z_pair=p1.z_pair.detach() if self.freeze_backbone else p1.z_pair,
            z_cell=p1.z_cell.detach() if self.freeze_backbone else p1.z_cell,
        )
        z_pair = p1.z_pair + graph.correction
        y_hat, logits = self.backbone.heads(z_pair)
        aux = dict(p1.aux)
        aux.update(
            {
                "y_p1": p1.y_hat,
                "y_dg_aux": p1.y_hat + graph.aux_residual,
                "logits_dg_aux": p1.logits + graph.aux_logits,
                "dg_gate": graph.gate,
                "dg_correction": graph.correction,
                "dg_edge_residual": graph.edge_residual,
                "dg_support_mean": graph.support_mean,
            }
        )
        return TeacherOutput(
            y_hat=y_hat,
            logits=logits,
            z_pair=z_pair,
            z_cell=p1.z_cell,
            z_drug=p1.z_drug,
            aux=aux,
        )

    def load_p1_checkpoint(self, state: dict[str, Tensor]) -> None:
        self.backbone.load_state_dict(state, strict=False)


def count_t3_parameters(model: T3DynamicTeacher) -> dict[str, int]:
    backbone = sum(parameter.numel() for parameter in model.backbone.parameters())
    prior = sum(parameter.numel() for parameter in model.prior.parameters())
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "total": total,
        "backbone": backbone,
        "prior": prior,
        "trainable": trainable,
        "frozen_backbone": model.freeze_backbone,
    }


__all__ = [
    "DynamicGraphPrior",
    "GraphPriorOutput",
    "T3DynamicTeacher",
    "count_t3_parameters",
]
