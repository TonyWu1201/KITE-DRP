"""P2: edge-free root-centric neighbor-gene readout.

P2 只读取局部子图的节点（DTI root + PPI 选出的邻居基因），完全不使用
边/传播；用冻结 P1 的 ``z_pair`` 作为 query 对节点做 pair-conditioned
attention pooling，再输出一个标量残差。

与 T1-local / T3-DG 的差别：

- 不做消息传递（edge_index 不进入前向）；
- pooling 权重依赖 ``z_pair``，不同细胞系可以对同一药物的邻居基因集
  给出不同权重；
- 节点身份使用一张全基因、从零训练的 embedding（不再只限 P1 靶点行）；
- 输出标量残差，训练时可直接用 ``center_weight`` 约束逐药均值。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kite_drp.models.teacher.common import TeacherBatch, TeacherOutput
from kite_drp.models.teacher.t0 import T0Teacher


def _masked_attention_pool(
    values: Tensor,
    pair_index: Tensor,
    mask: Tensor,
    query: Tensor,
    *,
    n_pairs: int,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """按 pair 做 masked softmax 加权求和。

    ``values`` (N, H)，``query`` (P, H)，``mask`` (N,) bool。空集合返回
    零向量与零计数，不产生 NaN。
    """

    scores = (values * query[pair_index]).sum(dim=-1) * scale
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    max_per_pair = torch.full(
        (n_pairs,), torch.finfo(scores.dtype).min, dtype=scores.dtype, device=scores.device
    )
    max_per_pair = max_per_pair.scatter_reduce_(
        0, pair_index, scores, reduce="amax", include_self=True
    )
    finite = torch.isfinite(max_per_pair)
    max_per_pair = torch.where(finite, max_per_pair, torch.zeros_like(max_per_pair))
    exp = torch.exp(scores - max_per_pair[pair_index]) * mask.to(scores.dtype)
    denom = torch.zeros(n_pairs, dtype=scores.dtype, device=scores.device)
    denom = denom.index_add(0, pair_index, exp)
    weights = exp / denom[pair_index].clamp_min(torch.finfo(scores.dtype).tiny)
    pooled = torch.zeros((n_pairs, values.shape[-1]), dtype=values.dtype, device=values.device)
    pooled = pooled.index_add(0, pair_index, values * weights.unsqueeze(-1))
    count = torch.zeros(n_pairs, dtype=values.dtype, device=values.device)
    count = count.index_add(0, pair_index, mask.to(values.dtype))
    return pooled, count


def _masked_mean_pool(
    values: Tensor,
    pair_index: Tensor,
    mask: Tensor,
    *,
    n_pairs: int,
) -> tuple[Tensor, Tensor]:
    weights = mask.to(values.dtype)
    pooled = torch.zeros((n_pairs, values.shape[-1]), dtype=values.dtype, device=values.device)
    pooled = pooled.index_add(0, pair_index, values * weights.unsqueeze(-1))
    count = torch.zeros(n_pairs, dtype=values.dtype, device=values.device)
    count = count.index_add(0, pair_index, weights)
    pooled = pooled / count.clamp_min(1.0).unsqueeze(-1)
    return pooled, count


class P2ReadoutTeacher(nn.Module):
    """冻结 P1 + 无传播的 root/neighbor 集合读出。"""

    def __init__(
        self,
        backbone: T0Teacher,
        *,
        n_genes: int,
        hidden: int = 64,
        readout_hidden: int = 128,
        dropout: float = 0.1,
        residual_shrink: float = 1.0,
        use_neighbor: bool = True,
        use_gene_embedding: bool = True,
        gene_emb_dim: int = 16,
        pool: str = "attention",  # attention | mean
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        if pool not in {"attention", "mean"}:
            raise ValueError(f"pool 必须是 attention/mean，收到 {pool}")
        self.backbone = backbone
        self.d_model = int(backbone.d_model)
        self.hidden = int(hidden)
        self.residual_shrink = float(residual_shrink)
        self.use_neighbor = bool(use_neighbor)
        self.use_gene_embedding = bool(use_gene_embedding)
        self.pool = str(pool)
        self.gene_emb_dim = int(gene_emb_dim) if self.use_gene_embedding else 0
        self.freeze_backbone = bool(freeze_backbone)
        self.dropout = nn.Dropout(dropout)

        node_in_dim = 6 + self.gene_emb_dim + 3  # values + gene emb + root/weight/hop
        self.node_in = nn.Sequential(
            nn.Linear(node_in_dim, self.hidden),
            nn.GELU(),
            nn.LayerNorm(self.hidden),
        )
        if self.use_gene_embedding:
            self.gene_embedding = nn.Embedding(int(n_genes), self.gene_emb_dim)
            nn.init.normal_(self.gene_embedding.weight, std=0.02)
            # 初始等价于“没有基因身份”，让 embedding 自己学出增量。
            with torch.no_grad():
                self.node_in[0].weight[:, 6 : 6 + self.gene_emb_dim] = 0.0
        else:
            self.gene_embedding = None
        # 0=root，1=neighbor；两组各有一个 pair-conditioned query。
        self.type_embedding = nn.Embedding(2, self.hidden)
        self.root_query = nn.Linear(2 * self.d_model, self.hidden)
        self.nbr_query = nn.Linear(2 * self.d_model, self.hidden)

        readout_in = self.hidden * 2 + 6 + self.d_model
        self.readout = nn.Sequential(
            nn.Linear(readout_in, int(readout_hidden)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(readout_hidden), 1),
        )
        # 首次参数更新前严格等于 P1。
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

        if self.freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> P2ReadoutTeacher:
        """外层 train 时 P1 保持 eval，避免 dropout 改变冻结基线。"""

        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def set_local_graph(self, *_: object, **__: object) -> None:
        """兼容 teacher_train 的统一 set_local_graph 调用；P2 不需要缓存。"""

    @torch.no_grad()
    def _p1_forward(self, batch: TeacherBatch) -> TeacherOutput:
        self.backbone.eval()
        return self.backbone(batch)

    def _node_features(self, batch: TeacherBatch) -> Tensor:
        values = batch.local_node_values
        assert values is not None
        values = values.float()
        parts: list[Tensor] = [values]
        if self.gene_embedding is not None:
            gene = batch.local_node_gene
            if gene is None:
                raise ValueError("use_gene_embedding=True 需要 batch.local_node_gene")
            parts.append(self.gene_embedding(gene.long()).to(values.dtype))
        root = batch.local_node_root.float().unsqueeze(-1).to(values.dtype)
        weight = (
            batch.local_node_weight.float().unsqueeze(-1).to(values.dtype)
            if batch.local_node_weight is not None
            else values.new_ones((values.size(0), 1))
        )
        hop = (
            batch.local_node_hop.float().unsqueeze(-1).to(values.dtype)
            if batch.local_node_hop is not None
            else values.new_zeros((values.size(0), 1))
        )
        hop = hop / max(float(hop.max().item()) if hop.numel() else 1.0, 1.0)
        parts.extend([root, weight, hop])
        return torch.cat(parts, dim=-1)

    def forward(self, batch: TeacherBatch) -> TeacherOutput:
        if batch.local_node_values is None or batch.local_node_pair is None:
            raise ValueError("P2 需要 batch.local_* 字段；检查 make_loader")
        if batch.drug_idx is None or batch.cell_idx is None:
            raise ValueError("P2 需要 batch.drug_idx 与 batch.cell_idx")
        p1 = self._p1_forward(batch)
        n_pairs = int(batch.y.shape[0])
        device = batch.local_node_values.device
        pair_index = batch.local_node_pair.long().to(device)
        root = batch.local_node_root.to(device).bool()
        nbr_mask = (~root) & self.use_neighbor

        with torch.autocast(device_type=device.type, enabled=False):
            h = self.node_in(self._node_features(batch).to(device))
            h = h + self.type_embedding(root.long())

            cond = torch.cat([p1.z_pair.float(), p1.z_cell.float()], dim=-1)
            q_root = self.root_query(cond)
            q_nbr = self.nbr_query(cond)
            scale = 1.0 / (self.hidden**0.5)
            if self.pool == "attention":
                root_pool, n_roots = _masked_attention_pool(
                    h, pair_index, root, q_root, n_pairs=n_pairs, scale=scale
                )
                nbr_pool, n_nonroot = _masked_attention_pool(
                    h, pair_index, nbr_mask, q_nbr, n_pairs=n_pairs, scale=scale
                )
            else:
                root_pool, n_roots = _masked_mean_pool(h, pair_index, root, n_pairs=n_pairs)
                nbr_pool, n_nonroot = _masked_mean_pool(h, pair_index, nbr_mask, n_pairs=n_pairs)

            coverage = (
                batch.local_graph_coverage.to(device).bool()
                if batch.local_graph_coverage is not None
                else torch.ones(n_pairs, dtype=torch.bool, device=device)
            )
            observed = (
                batch.local_graph_observed.to(device).bool()
                if batch.local_graph_observed is not None
                else coverage
            )
            has_neighbor = (
                batch.local_graph_has_neighbor.to(device).bool()
                if batch.local_graph_has_neighbor is not None
                else nbr_mask.any()
            )
            n_nodes = (n_roots + n_nonroot).clamp_min(1.0)
            markers = torch.stack(
                [
                    (n_roots > 0).to(h.dtype),
                    (n_nonroot > 0).to(h.dtype),
                    n_roots / n_nodes,
                    n_nonroot / n_nodes,
                    has_neighbor.to(h.dtype),
                    observed.to(h.dtype),
                ],
                dim=-1,
            )
            readout_in = torch.cat([root_pool, nbr_pool, markers, p1.z_pair.float()], dim=-1)
            raw_residual = self.readout(self.dropout(readout_in)).squeeze(-1)
            gate = (coverage & observed).to(raw_residual.dtype)
            delta = gate * self.residual_shrink * raw_residual

        y_hat = p1.y_hat + delta.to(p1.y_hat.dtype)
        aux = dict(p1.aux)
        aux.update(
            {
                "y_p1": p1.y_hat,
                "local_residual": raw_residual,
                "local_delta": delta,
                "local_gate": gate,
                "local_nodes": n_nodes,
                "local_roots": n_roots,
                "local_has_neighbor": has_neighbor,
                "local_coverage": coverage,
                "local_observed": observed,
            }
        )
        return TeacherOutput(
            y_hat=y_hat,
            logits=p1.logits,
            z_pair=p1.z_pair,
            z_cell=p1.z_cell,
            z_drug=p1.z_drug,
            aux=aux,
        )

    def load_p1_checkpoint(self, state: dict[str, Tensor]) -> None:
        self.backbone.load_state_dict(state, strict=False)


__all__ = ["P2ReadoutTeacher"]
