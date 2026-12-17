"""教师训练 DataLoader 与 batch 拼装（纯张量，不含 PyG）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from kite_drp.data.dataset import TeacherPairDataset
from kite_drp.models.teacher.common import TeacherBatch
from kite_drp.train.features import (
    CellFeatureSet,
    DrugFeatureSet,
    neighbor_scores,
)


@dataclass
class PairTensors:
    cell_ge: np.ndarray
    cell_mu: np.ndarray
    cell_cnv: np.ndarray
    cell_cnv_mask: np.ndarray
    cell_ge_mask: np.ndarray
    cell_mu_mask: np.ndarray
    neighbor_ge: np.ndarray | None
    neighbor_mask: np.ndarray | None
    drug_morgan: np.ndarray
    # P1 target-aware gene branch：逐基因细胞特征 + 每药物的靶点基因表。
    gene_ge: np.ndarray | None = None
    gene_mu: np.ndarray | None = None
    gene_cnv: np.ndarray | None = None
    gene_ge_valid: np.ndarray | None = None
    gene_cnv_valid: np.ndarray | None = None
    gene_mu_available: np.ndarray | None = None
    target_ids: np.ndarray | None = None  # (n_drugs, T) gene index，右侧 padding 0
    target_mask: np.ndarray | None = None  # (n_drugs, T) bool
    target_modalities: tuple[str, ...] = ("GE", "MU", "CNV")


def _build_target_gene_table(
    features: CellFeatureSet,
    drugs: DrugFeatureSet,
    *,
    max_tokens: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """把每个药物的靶点基因映射到细胞基因顺序，并截断到 ``max_tokens``。"""
    if max_tokens <= 0:
        return None, None
    if drugs.target_genes != features.gene_ids:
        raise ValueError(
            "P1 target branch 要求 drug target_genes 与 cell gene_ids 顺序一致；"
            "当前 processed 产物不满足，需要先重映射药物靶点索引。"
        )
    lookup = {gene: position for position, gene in enumerate(features.gene_ids)}
    target_to_gene = np.asarray(
        [lookup.get(gene, -1) for gene in drugs.target_genes], dtype=np.int64
    )
    positions: list[np.ndarray] = []
    for indices in drugs.target_indices:
        mapped = target_to_gene[np.asarray(indices, dtype=np.int64)]
        positions.append(mapped[mapped >= 0])
    if not any(item.size for item in positions):
        return None, None
    width = min(max(int(item.size) for item in positions), int(max_tokens))
    if width <= 0:
        return None, None
    ids = np.zeros((len(positions), width), dtype=np.int64)
    mask = np.zeros((len(positions), width), dtype=bool)
    # 固定种子：仅对靶点过多的药物做一次可复现的随机截断；
    # 99% 药物靶点数 <= 106，默认 64 只会影响极少数多靶点药物。
    rng = np.random.default_rng(20261119)
    for row, item in enumerate(positions):
        if item.size > width:
            item = np.sort(rng.choice(item, size=width, replace=False))
        ids[row, : item.size] = item
        mask[row, : item.size] = True
    return ids, mask


def build_pair_tensors(
    features: CellFeatureSet,
    drugs: DrugFeatureSet,
    *,
    neighbors: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    neighbor_source: str = "GE",
    target_max_tokens: int = 64,
    target_modalities: list[str] | tuple[str, ...] | None = None,
) -> PairTensors:
    if neighbors is not None and weights is not None:
        source = {
            "GE": features.ge,
            "MU": features.mu,
            "CNV": features.cnv,
        }[neighbor_source]
        neighbor_ge = neighbor_scores(source, neighbors, weights)
        # 归一化权重本身不含绝对距离；max 权重可作为“最近邻有多近”的廉价置信度。
        neighbor_mask = np.isfinite(neighbor_ge).all(axis=1) & (weights.max(axis=1) > 0)
    else:
        neighbor_ge = None
        neighbor_mask = None
    target_ids, target_mask = _build_target_gene_table(
        features, drugs, max_tokens=target_max_tokens
    )
    target_names = tuple(target_modalities or ("GE", "MU", "CNV"))
    unknown = set(target_names) - {"GE", "MU", "CNV"}
    if unknown:
        raise KeyError(f"未知 target_modalities：{sorted(unknown)}")
    return PairTensors(
        cell_ge=features.ge,
        cell_mu=features.mu,
        cell_cnv=features.cnv,
        cell_cnv_mask=features.cnv_mask.astype(bool),
        cell_ge_mask=features.ge_mask.astype(bool),
        cell_mu_mask=features.mu_mask.astype(bool),
        neighbor_ge=neighbor_ge,
        neighbor_mask=neighbor_mask,
        drug_morgan=drugs.morgan,
        gene_ge=features.gene_ge,
        gene_mu=features.gene_mu,
        gene_cnv=features.gene_cnv,
        gene_ge_valid=features.gene_ge_valid,
        gene_cnv_valid=features.gene_cnv_valid,
        gene_mu_available=features.gene_mu_available,
        target_ids=target_ids,
        target_mask=target_mask,
        target_modalities=target_names,
    )


class PairDataset(Dataset):
    """把 ``TeacherPairDataset`` 的 index/label 包装成 torch Dataset（返回索引）。"""

    def __init__(
        self,
        base: TeacherPairDataset,
        split: str,
        *,
        indices: np.ndarray | None = None,
    ) -> None:
        self.base = base
        self.indices = (
            np.asarray(indices, dtype=np.int64) if indices is not None else base.indices(split)
        )
        if self.indices.size == 0:
            raise ValueError(f"split={split} 没有样本")

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int) -> int:
        return int(self.indices[position])


class DrugGroupedBatchSampler(Sampler[list[int]]):
    """按药物分组的 batch sampler，保证 batch 内有同药物细胞对。

    排序损失只对同药物内样本对生效；随机 pair batch 中同药物碰撞概率约为
    1/n_drugs，rank 信号会被稀释。该 sampler 每个 batch 取 ``drugs_per_batch``
    个药物，每个药物再取至多 ``cells_per_drug`` 个训练 pair。
    """

    def __init__(
        self,
        dataset: PairDataset,
        *,
        drugs_per_batch: int = 8,
        cells_per_drug: int = 64,
        seed: int = 0,
    ) -> None:
        if drugs_per_batch <= 0 or cells_per_drug <= 0:
            raise ValueError("drugs_per_batch / cells_per_drug 必须为正")
        self.dataset = dataset
        self.drugs_per_batch = int(drugs_per_batch)
        self.cells_per_drug = int(cells_per_drug)
        self.seed = int(seed)
        self.epoch = 0
        drug_idx = dataset.base.drug_idx[dataset.indices]
        self.groups: list[np.ndarray] = []
        for drug in np.unique(drug_idx):
            positions = np.flatnonzero(drug_idx == drug).astype(np.int64)
            if positions.size:
                self.groups.append(positions)
        if not self.groups:
            raise ValueError("DrugGroupedBatchSampler 没有可用药物")
        self._chunks_per_epoch = sum(
            math.ceil(positions.size / self.cells_per_drug) for positions in self.groups
        )

    def __len__(self) -> int:
        return math.ceil(self._chunks_per_epoch / self.drugs_per_batch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        # 每个药物拆成多个 chunk；一个 epoch 覆盖全部训练 pair，避免
        # “每药只取一个 chunk”导致排序实验实际看到的样本数只有 v1 的 1/3。
        chunks: list[np.ndarray] = []
        for positions in self.groups:
            shuffled = rng.permutation(positions)
            for start in range(0, shuffled.size, self.cells_per_drug):
                chunks.append(shuffled[start : start + self.cells_per_drug])
        order = rng.permutation(len(chunks))
        for start in range(0, len(order), self.drugs_per_batch):
            batch: list[int] = []
            for chunk_index in order[start : start + self.drugs_per_batch]:
                batch.extend(int(position) for position in chunks[int(chunk_index)])
            if batch:
                yield batch


def _graph_batch(drug_indices: np.ndarray, drugs: DrugFeatureSet) -> dict[str, torch.Tensor | int]:
    if (
        drugs.graph_atom_ptr is None
        or drugs.graph_edge_ptr is None
        or drugs.graph_node_feat is None
        or drugs.graph_edge_index is None
    ):
        return {"num_graphs": 0}
    node_parts: list[np.ndarray] = []
    edge_parts: list[np.ndarray] = []
    edge_feat_parts: list[np.ndarray] = []
    batch_parts: list[np.ndarray] = []
    atom_offset = 0
    for graph_id, drug in enumerate(drug_indices):
        atom_start, atom_end = int(drugs.graph_atom_ptr[drug]), int(drugs.graph_atom_ptr[drug + 1])
        edge_start, edge_end = int(drugs.graph_edge_ptr[drug]), int(drugs.graph_edge_ptr[drug + 1])
        if atom_end <= atom_start:
            continue
        node_parts.append(drugs.graph_node_feat[atom_start:atom_end])
        if edge_end > edge_start:
            edges = drugs.graph_edge_index[:, edge_start:edge_end].astype(np.int64)
            edges = edges - atom_start + atom_offset
            edge_parts.append(edges)
            if drugs.graph_edge_feat is not None:
                edge_feat_parts.append(drugs.graph_edge_feat[edge_start:edge_end])
        batch_parts.append(np.full(atom_end - atom_start, graph_id, dtype=np.int64))
        atom_offset += atom_end - atom_start
    if not node_parts:
        return {"num_graphs": 0}
    return {
        "node_feat": torch.from_numpy(np.concatenate(node_parts, axis=0).astype(np.float32)),
        "edge_index": torch.from_numpy(
            np.concatenate(edge_parts, axis=1) if edge_parts else np.zeros((2, 0), dtype=np.int64)
        ),
        "edge_feat": torch.from_numpy(
            np.concatenate(edge_feat_parts, axis=0).astype(np.float32)
            if edge_feat_parts
            else np.zeros((0, 4), dtype=np.float32)
        ),
        "batch": torch.from_numpy(np.concatenate(batch_parts, axis=0)),
        "num_graphs": len(drug_indices),
    }


def _local_graph_batch(
    local_arrays: dict[str, np.ndarray],
    *,
    tensors: PairTensors,
    cell_idx: np.ndarray,
    drug_idx: np.ndarray,
    gene_prior: np.ndarray | None = None,
    value_cell_idx: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """把每药局部图展开成 batch 内的扁平节点/边表示。

    同一药物在 batch 中出现多次时，节点特征分别读取各自的细胞组学；
    拓扑只读一次。这样同一邻接、不同细胞会产生不同消息。

    T3-DG 额外读取 ``node_weight`` / ``node_hop`` / ``gene_prior``，用于
    动态边权与 target support 传播；T1-local 的旧 bundle 没有这些键时
    自动退化为权重 1、跳数 0、先验全 0。
    """

    node_ptr = np.asarray(local_arrays["node_ptr"], dtype=np.int64)
    node_gene_all = np.asarray(local_arrays["node_gene"], dtype=np.int64)
    node_root_all = np.asarray(local_arrays["node_root"], dtype=bool)
    edge_ptr = np.asarray(local_arrays["edge_ptr"], dtype=np.int64)
    edge_index_all = np.asarray(local_arrays["edge_index"], dtype=np.int64)
    edge_weight_all = np.asarray(local_arrays["edge_weight"], dtype=np.float32)
    gene_is_target = np.asarray(local_arrays["gene_is_target"], dtype=bool)
    node_weight_all = np.asarray(
        local_arrays.get("node_weight", np.ones(node_gene_all.shape[0], dtype=np.float32)),
        dtype=np.float32,
    )
    node_hop_all = np.asarray(
        local_arrays.get("node_hop", np.zeros(node_gene_all.shape[0], dtype=np.int64)),
        dtype=np.int64,
    )
    n_pairs = int(len(drug_idx))

    n_nodes = node_ptr[drug_idx + 1] - node_ptr[drug_idx]
    pair_node_ptr = np.concatenate([[0], np.cumsum(n_nodes)]).astype(np.int64)
    total_nodes = int(pair_node_ptr[-1])
    node_pair = np.repeat(np.arange(n_pairs, dtype=np.int64), n_nodes)
    if total_nodes:
        node_offset = pair_node_ptr[node_pair]
        node_local = np.arange(total_nodes, dtype=np.int64) - node_offset
        drug_node_start = node_ptr[drug_idx[node_pair]]
        node_gene = node_gene_all[drug_node_start + node_local]
        node_root = node_root_all[drug_node_start + node_local]
        # P2 表达 shuffle 控制：节点基因/拓扑不变，只把表达值换成同 batch
        # 另一条细胞的同一基因读数。
        value_cells = cell_idx if value_cell_idx is None else value_cell_idx
        node_cell = value_cells[node_pair]
        values = np.zeros((total_nodes, 6), dtype=np.float32)
        values[:, 0] = tensors.gene_ge[node_cell, node_gene]  # type: ignore[index]
        values[:, 1] = (
            tensors.cell_ge_mask[node_cell] & tensors.gene_ge_valid[node_gene]  # type: ignore[index]
        ).astype(np.float32)
        values[:, 2] = tensors.gene_mu[node_cell, node_gene]  # type: ignore[index]
        values[:, 3] = (
            tensors.cell_mu_mask[node_cell] & tensors.gene_mu_available[node_gene]  # type: ignore[index]
        ).astype(np.float32)
        values[:, 4] = tensors.gene_cnv[node_cell, node_gene]  # type: ignore[index]
        values[:, 5] = (
            tensors.cell_cnv_mask[node_cell] & tensors.gene_cnv_valid[node_gene]  # type: ignore[index]
        ).astype(np.float32)
        node_weight = node_weight_all[drug_node_start + node_local]
        node_hop = node_hop_all[drug_node_start + node_local]
        node_prior = (
            np.asarray(gene_prior, dtype=np.float32)[node_gene]
            if gene_prior is not None
            else np.zeros((total_nodes, 0), dtype=np.float32)
        )
        observed = values[:, [1, 3, 5]].max(axis=1) > 0
        observed_root = np.zeros(n_pairs, dtype=bool)
        np.logical_or.at(observed_root, node_pair, node_root & observed)
    else:
        node_gene = np.zeros(0, dtype=np.int64)
        node_root = np.zeros(0, dtype=bool)
        node_weight = np.zeros(0, dtype=np.float32)
        node_hop = np.zeros(0, dtype=np.int64)
        node_prior = np.zeros((0, 0), dtype=np.float32)
        values = np.zeros((0, 6), dtype=np.float32)
        observed_root = np.zeros(n_pairs, dtype=bool)

    n_edges = edge_ptr[drug_idx + 1] - edge_ptr[drug_idx]
    pair_edge_ptr = np.concatenate([[0], np.cumsum(n_edges)]).astype(np.int64)
    total_edges = int(pair_edge_ptr[-1])
    if total_edges:
        edge_pair = np.repeat(np.arange(n_pairs, dtype=np.int64), n_edges)
        edge_offset = pair_edge_ptr[edge_pair]
        edge_local = np.arange(total_edges, dtype=np.int64) - edge_offset
        drug_edge_start = edge_ptr[drug_idx[edge_pair]]
        edge_nodes = edge_index_all[:, drug_edge_start + edge_local]
        edge_index = edge_nodes + pair_node_ptr[edge_pair][None, :]
        edge_weight = edge_weight_all[drug_edge_start + edge_local]
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_weight = np.zeros(0, dtype=np.float32)

    coverage = np.asarray(local_arrays["coverage"], dtype=bool)[drug_idx]
    has_neighbor = np.asarray(local_arrays["n_neighbors"], dtype=np.int64)[drug_idx] > 0
    tier_raw = (
        np.asarray(local_arrays["tier"])[drug_idx]
        if "tier" in local_arrays
        else np.full(len(drug_idx), "none")
    )
    tier_codes = {"none": 0, "gdsc_only": 1, "ot": 2}
    tier = np.asarray([tier_codes.get(str(value), 0) for value in tier_raw], dtype=np.int64)
    return {
        "local_node_values": torch.from_numpy(values),
        "local_node_root": torch.from_numpy(node_root),
        "local_node_pair": torch.from_numpy(node_pair),
        "local_node_gene": torch.from_numpy(node_gene),
        "local_node_gene_target": torch.from_numpy(gene_is_target[node_gene]),
        "local_node_weight": torch.from_numpy(node_weight.astype(np.float32, copy=False)),
        "local_node_hop": torch.from_numpy(node_hop.astype(np.int64, copy=False)),
        "local_node_prior": torch.from_numpy(node_prior.astype(np.float32, copy=False)),
        "local_edge_index": torch.from_numpy(edge_index.astype(np.int64, copy=False)),
        "local_edge_weight": torch.from_numpy(edge_weight.astype(np.float32, copy=False)),
        "local_edge_pair": torch.from_numpy(edge_pair.astype(np.int64, copy=False))
        if total_edges
        else torch.zeros(0, dtype=torch.long),
        "local_graph_ptr": torch.from_numpy(pair_node_ptr),
        "local_graph_coverage": torch.from_numpy(coverage),
        "local_graph_observed": torch.from_numpy(observed_root),
        "local_graph_has_neighbor": torch.from_numpy(has_neighbor),
        "local_graph_tier": torch.from_numpy(tier),
    }


def _netgp_batch(
    netgp_features: Any,
    *,
    tensors: PairTensors,
    cell_idx: np.ndarray,
    drug_idx: np.ndarray,
) -> dict[str, np.ndarray]:
    """读取每个 (drug, cell) 的间接靶点基因值与传播权重。"""

    ids = np.asarray(netgp_features.gene_ids)[drug_idx].astype(np.int64, copy=False)
    weight = np.asarray(netgp_features.gene_weight)[drug_idx].astype(np.float32, copy=False)
    mask = weight > 0
    names = tensors.target_modalities
    values = np.zeros((*ids.shape, 2 * len(names)), dtype=np.float32)
    grid = cell_idx[:, None]
    sources = {
        "GE": (tensors.gene_ge, tensors.gene_ge_valid, tensors.cell_ge_mask),
        "MU": (tensors.gene_mu, tensors.gene_mu_available, tensors.cell_mu_mask),
        "CNV": (tensors.gene_cnv, tensors.gene_cnv_valid, tensors.cell_cnv_mask),
    }
    for position, name in enumerate(names):
        matrix, valid_genes, cell_mask = sources[name]
        values[..., 2 * position] = matrix[grid, ids]  # type: ignore[index]
        values[..., 2 * position + 1] = (
            cell_mask[cell_idx, None] & valid_genes[ids]  # type: ignore[index]
        ).astype(np.float32)
    values[~mask] = 0.0
    return {
        "netgp_gene_ids": ids,
        "netgp_gene_values": values,
        "netgp_gene_weight": weight,
        "netgp_gene_mask": mask,
        "netgp_pathway": np.asarray(netgp_features.pathway_profile)[drug_idx].astype(
            np.float32, copy=False
        ),
        "netgp_reliability": np.asarray(netgp_features.reliability)[drug_idx].astype(
            np.float32, copy=False
        ),
    }


def collate_pairs(
    indices: list[int],
    *,
    base: TeacherPairDataset,
    tensors: PairTensors,
    drugs: DrugFeatureSet,
    use_gin: bool = False,
    local_graphs: Any | None = None,
    dynamic_graphs: Any | None = None,
    ppi_features: Any | None = None,
    netgp_features: Any | None = None,
    local_value_control: str = "none",
    value_seed: int = 0,
) -> TeacherBatch:
    rows = np.asarray(indices, dtype=np.int64)
    cell_idx = base.cell_idx[rows]
    drug_idx = base.drug_idx[rows]

    target_index: list[np.ndarray] = []
    offsets = [0]
    for drug in drug_idx:
        values = drugs.target_indices[int(drug)]
        target_index.append(values)
        offsets.append(offsets[-1] + int(values.size))
    flattened = (
        np.concatenate(target_index).astype(np.int64)
        if target_index
        else np.zeros(0, dtype=np.int64)
    )

    batch = TeacherBatch(
        ge=torch.from_numpy(tensors.cell_ge[cell_idx]),
        mu=torch.from_numpy(tensors.cell_mu[cell_idx]),
        cnv=torch.from_numpy(tensors.cell_cnv[cell_idx]),
        cnv_mask=torch.from_numpy(tensors.cell_cnv_mask[cell_idx]),
        morgan=torch.from_numpy(tensors.drug_morgan[drug_idx]),
        target_index=torch.from_numpy(flattened),
        target_offset=torch.as_tensor(offsets[:-1], dtype=torch.long),
        y=torch.from_numpy(base.y[rows]),
        y_cls=torch.from_numpy(base.y_cls[rows]),
        cls_mask=torch.from_numpy(base.cls_mask[rows]),
        label_mask=torch.from_numpy(base.label_mask[rows]),
        row_index=torch.from_numpy(rows),
        drug_idx=torch.from_numpy(drug_idx),
        cell_idx=torch.from_numpy(cell_idx),
        ge_mask=torch.from_numpy(tensors.cell_ge_mask[cell_idx]),
        mu_mask=torch.from_numpy(tensors.cell_mu_mask[cell_idx]),
        neighbor_ge=(
            torch.from_numpy(tensors.neighbor_ge[cell_idx])
            if tensors.neighbor_ge is not None
            else None
        ),
        neighbor_mask=(
            torch.from_numpy(tensors.neighbor_mask[cell_idx])
            if tensors.neighbor_mask is not None
            else None
        ),
    )
    if tensors.target_ids is not None and tensors.target_mask is not None:
        target_ids = tensors.target_ids[drug_idx]
        target_mask = tensors.target_mask[drug_idx]
        names = tensors.target_modalities
        values = np.zeros((*target_ids.shape, 2 * len(names)), dtype=np.float32)
        if target_ids.shape[1] > 0:
            grid = cell_idx[:, None]
            sources = {
                "GE": (
                    tensors.gene_ge,
                    tensors.gene_ge_valid,
                    tensors.cell_ge_mask,
                ),
                "MU": (
                    tensors.gene_mu,
                    tensors.gene_mu_available,
                    tensors.cell_mu_mask,
                ),
                "CNV": (
                    tensors.gene_cnv,
                    tensors.gene_cnv_valid,
                    tensors.cell_cnv_mask,
                ),
            }
            for position, name in enumerate(names):
                matrix, valid_genes, cell_mask = sources[name]
                values[..., 2 * position] = matrix[grid, target_ids]
                values[..., 2 * position + 1] = (
                    cell_mask[cell_idx, None] & valid_genes[target_ids]
                ).astype(np.float32)
            values[~target_mask] = 0.0
        batch.target_gene_ids = torch.from_numpy(target_ids)
        batch.target_gene_values = torch.from_numpy(values)
        batch.target_gene_mask = torch.from_numpy(target_mask)
    if local_graphs is not None:
        arrays = local_graphs.arrays if hasattr(local_graphs, "arrays") else local_graphs
        value_cell_idx: np.ndarray | None = None
        if local_value_control == "cell_shuffle":
            unique, inverse = np.unique(cell_idx, return_inverse=True)
            if unique.size > 1:
                rng = np.random.default_rng(int(value_seed))
                value_cell_idx = unique[rng.permutation(unique.size)][inverse]
        for key, value in _local_graph_batch(
            arrays,
            tensors=tensors,
            cell_idx=cell_idx,
            drug_idx=drug_idx,
            value_cell_idx=value_cell_idx,
        ).items():
            setattr(batch, key, value)
    if dynamic_graphs is not None:
        arrays = dynamic_graphs.arrays if hasattr(dynamic_graphs, "arrays") else dynamic_graphs
        for key, value in _local_graph_batch(
            arrays,
            tensors=tensors,
            cell_idx=cell_idx,
            drug_idx=drug_idx,
            gene_prior=np.asarray(arrays.get("gene_prior")) if "gene_prior" in arrays else None,
        ).items():
            setattr(batch, key, value)
    if ppi_features is not None:
        batch.ppi_summary = torch.from_numpy(
            np.asarray(ppi_features.summary)[drug_idx, cell_idx].astype(np.float32, copy=False)
        )
        batch.ppi_rwr = torch.from_numpy(
            np.asarray(ppi_features.rwr)[drug_idx, cell_idx].astype(np.float32, copy=False)
        )
        batch.ppi_target_pathway = torch.from_numpy(
            np.asarray(ppi_features.target_pathway)[drug_idx].astype(np.float32, copy=False)
        )
        batch.ppi_neighbor_pathway = torch.from_numpy(
            np.asarray(ppi_features.neighbor_pathway)[drug_idx].astype(np.float32, copy=False)
        )
        batch.ppi_coverage = torch.from_numpy(
            np.asarray(ppi_features.coverage)[drug_idx].astype(bool, copy=False)
        )
        batch.ppi_tier = torch.from_numpy(
            np.asarray(ppi_features.tier)[drug_idx].astype(np.int64, copy=False)
        )
        meta = getattr(ppi_features, "meta", None)
        if meta is not None:
            batch.ppi_meta = torch.from_numpy(
                np.asarray(meta)[drug_idx].astype(np.float32, copy=False)
            )
    if netgp_features is not None:
        for key, value in _netgp_batch(
            netgp_features,
            tensors=tensors,
            cell_idx=cell_idx,
            drug_idx=drug_idx,
        ).items():
            setattr(batch, key, torch.from_numpy(value))
        if batch.ppi_coverage is None:
            batch.ppi_coverage = torch.from_numpy(
                np.asarray(netgp_features.coverage)[drug_idx].astype(bool, copy=False)
            )
            batch.ppi_tier = torch.from_numpy(
                np.asarray(netgp_features.tier)[drug_idx].astype(np.int64, copy=False)
            )
        if batch.ppi_meta is None:
            batch.ppi_meta = torch.from_numpy(
                np.asarray(netgp_features.meta)[drug_idx].astype(np.float32, copy=False)
            )
    if use_gin:
        graph = _graph_batch(drug_idx, drugs)
        batch.graph_node_feat = graph.get("node_feat")  # type: ignore[assignment]
        batch.graph_edge_index = graph.get("edge_index")  # type: ignore[assignment]
        batch.graph_edge_feat = graph.get("edge_feat")  # type: ignore[assignment]
        batch.graph_batch = graph.get("batch")  # type: ignore[assignment]
        batch.graph_num_graphs = int(graph.get("num_graphs", 0))
    return batch


def make_loader(
    base: TeacherPairDataset,
    tensors: PairTensors,
    drugs: DrugFeatureSet,
    *,
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    use_gin: bool = False,
    local_graphs: Any | None = None,
    dynamic_graphs: Any | None = None,
    ppi_features: Any | None = None,
    netgp_features: Any | None = None,
    seed: int = 0,
    group_by_drug: bool = False,
    drugs_per_batch: int = 8,
    cells_per_drug: int = 64,
    local_value_control: str = "none",
    indices: np.ndarray | None = None,
) -> DataLoader:
    dataset = PairDataset(base, split, indices=indices)

    value_rng = np.random.default_rng(int(seed) + 7919)

    def _collate(indices: list[int]) -> TeacherBatch:
        return collate_pairs(
            indices,
            base=base,
            tensors=tensors,
            drugs=drugs,
            use_gin=use_gin,
            local_graphs=local_graphs,
            dynamic_graphs=dynamic_graphs,
            ppi_features=ppi_features,
            netgp_features=netgp_features,
            local_value_control=local_value_control,
            value_seed=int(value_rng.integers(0, 2**31 - 1)),
        )

    if group_by_drug:
        sampler = DrugGroupedBatchSampler(
            dataset,
            drugs_per_batch=drugs_per_batch,
            cells_per_drug=cells_per_drug,
            seed=seed,
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            collate_fn=_collate,
            pin_memory=torch.cuda.is_available(),
        )

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_collate,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


__all__ = [
    "DrugGroupedBatchSampler",
    "PairDataset",
    "PairTensors",
    "build_pair_tensors",
    "collate_pairs",
    "make_loader",
]
