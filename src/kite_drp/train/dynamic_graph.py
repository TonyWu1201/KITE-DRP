"""每药多跳动态图的候选子图构建（T3-DG）。

与 ``local_graph.py`` 的区别：

- 公开的局部图是“根 + 一跳邻居”，用于 T1-local 残差头；
- 本模块是“根 + 多跳邻居 + NetGP 间接靶点”，用于动态图先验：
  节点集最多 ``max_nodes_per_drug`` 个，边是诱导 PPI 子图；
- 额外输出 ``node_weight``（根=1，非根=NetGP 传播权重）与 ``node_hop``；
- 提供动态图归因对照：保度重连、靶点置换、匹配随机基因、边权置换。

特征只读 DTI/PPI/通路，不读标签；缓存键覆盖所有上游内容与构图参数。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from kite_drp.data import io
from kite_drp.data.graph_inputs import load_graph_inputs
from kite_drp.train.features import CellFeatureSet, DrugFeatureSet
from kite_drp.train.local_graph import (
    _build_adjacency,
    _induced_edges,
    _load_dti,
    _pseudo_neighbor_matches,
    _rewire_degree,
    _root_table,
    _sha256_file,
    _sha256_payload,
)
from kite_drp.train.ppi_features import _align_pathway_weights

DEFAULT_DYNAMIC_GRAPH_CONFIG: dict[str, Any] = {
    "version": 1,
    "ppi_min_score": 0.7,
    "max_hops": 2,
    "max_neighbors_per_target": 16,
    "max_nodes_per_drug": 128,
    "netgp_top_k": 64,
    "netgp_weight_bonus": 0.5,
    "graph_control": "none",  # none | configuration
    "dti_control": "none",  # none | permute_drugs
    "gene_control": "none",  # none | random_matched
    "edge_control": "none",  # none | shuffle
    "prior_dim": 8,
    "seed": 20261213,
    "coverage": "any",  # any | ot
}


@dataclass
class DynamicGraphBundle:
    """动态图候选子图的 numpy 容器 + 审计信息。"""

    arrays: dict[str, np.ndarray]
    spec: dict[str, Any]
    audit: pd.DataFrame


def _resolve_config(config: dict[str, Any] | None) -> dict[str, Any]:
    payload = json.loads(json.dumps(DEFAULT_DYNAMIC_GRAPH_CONFIG))
    for key, value in (config or {}).items():
        if key in payload:
            payload[key] = value
    return payload


def _permute_roots(
    roots: dict[str, list[int]],
    tiers: dict[str, str],
    compound_order: list[str],
    *,
    seed: int,
) -> dict[str, list[int]]:
    """在 tier 内打乱药物–靶点对应，保留每个药的覆盖/tier。"""

    rng = np.random.default_rng(int(seed) + 31)
    result = {uid: list(roots.get(uid, [])) for uid in compound_order}
    groups: dict[str, list[str]] = {}
    for uid in compound_order:
        groups.setdefault(str(tiers.get(uid, "none")), []).append(uid)
    for group in groups.values():
        if len(group) < 2:
            continue
        order = rng.permutation(len(group))
        for uid, source_index in zip(group, order, strict=False):
            result[uid] = list(roots.get(group[int(source_index)], []))
    return result


def _netgp_lookup(netgp_features: Any | None) -> dict[int, dict[int, float]]:
    """把 NetGP bundle 转成 ``drug_index -> {gene_feature_index: weight}``。"""

    if netgp_features is None:
        return {}
    ids = np.asarray(netgp_features.gene_ids)
    weights = np.asarray(netgp_features.gene_weight)
    lookup: dict[int, dict[int, float]] = {}
    for drug in range(ids.shape[0]):
        payload: dict[int, float] = {}
        for gene, weight in zip(ids[drug].tolist(), weights[drug].tolist(), strict=False):
            if float(weight) > 0.0:
                payload[int(gene)] = float(weight)
        lookup[drug] = payload
    return lookup


def _select_nodes_hops(
    root_indices: list[int],
    *,
    feature_genes: list[str],
    gene_to_feature: dict[str, int],
    gene_to_graph: dict[str, int],
    adjacency: list[dict[int, float]],
    graph_genes: list[str],
    max_neighbors_per_target: int,
    max_nodes_per_drug: int,
    max_hops: int,
    netgp_weights: dict[int, float],
    netgp_weight_bonus: float,
) -> tuple[list[int], list[int], dict[int, int], bool]:
    """从 roots 出发做多跳扩展；返回 ``(roots, nonroots, hop_of, trimmed)``。"""

    roots = list(dict.fromkeys(int(value) for value in root_indices))
    trimmed = False
    if len(roots) > int(max_nodes_per_drug):
        roots = roots[: int(max_nodes_per_drug)]
        trimmed = True

    selected = dict.fromkeys(roots, 0)
    hop_of = dict.fromkeys(roots, 0)
    frontier = list(roots)
    max_hops = max(int(max_hops), 0)
    max_neighbors = max(int(max_neighbors_per_target), 0)
    max_nodes = max(int(max_nodes_per_drug), 1)

    for hop in range(1, max_hops + 1):
        candidates: dict[int, float] = {}
        for node in frontier:
            graph_index = gene_to_graph.get(feature_genes[node])
            if graph_index is None:
                continue
            neighbors = sorted(
                adjacency[graph_index].items(),
                key=lambda item: (-item[1], graph_genes[item[0]]),
            )
            taken = 0
            for neighbor, score in neighbors:
                if max_neighbors > 0 and taken >= max_neighbors:
                    break
                feature_index = gene_to_feature.get(graph_genes[int(neighbor)], -1)
                if feature_index < 0 or feature_index in selected:
                    continue
                priority = float(score) + float(netgp_weight_bonus) * float(
                    netgp_weights.get(feature_index, 0.0)
                )
                candidates[feature_index] = max(candidates.get(feature_index, -np.inf), priority)
                taken += 1
        if not candidates:
            break
        available = max_nodes - len(selected)
        if available <= 0:
            trimmed = True
            break
        ordered = sorted(
            candidates.items(),
            key=lambda item: (-item[1], feature_genes[int(item[0])]),
        )
        if len(ordered) > available:
            trimmed = True
        for feature_index, _ in ordered[:available]:
            selected[int(feature_index)] = hop
            hop_of[int(feature_index)] = hop
        frontier = [int(feature_index) for feature_index, _ in ordered[:available]]
        if not frontier:
            break

    root_set = set(roots)
    nonroots = [gene for gene in selected if gene not in root_set]
    return roots, nonroots, hop_of, trimmed


def _build_gene_prior(
    processed: Path,
    features: CellFeatureSet,
    gene_to_feature: dict[str, int],
    gene_to_graph: dict[str, int],
    degree: np.ndarray,
    *,
    prior_dim: int,
    seed: int,
) -> np.ndarray:
    """固定通路投影 + log degree，作为无参数的基因身份特征。"""

    prior_dim = max(int(prior_dim), 2)
    n_genes = len(features.gene_ids)
    prior = np.zeros((n_genes, prior_dim - 1), dtype=np.float32)
    pathway_path = processed / "student_inputs" / "pathway_weights.npz"
    if pathway_path.is_file():
        payload = io.read_npz(pathway_path)
        weights = _align_pathway_weights(
            np.asarray(payload["weights"], dtype=np.float32),
            [str(value) for value in payload["genes"]],
            features.gene_ids,
        )
        if weights.shape[0] > 0:
            rng = np.random.default_rng(int(seed) + 71)
            projection = rng.normal(
                0.0,
                1.0 / np.sqrt(float(weights.shape[0])),
                size=(weights.shape[0], prior_dim - 1),
            ).astype(np.float32)
            prior = weights.T @ projection
            norm = np.linalg.norm(prior, axis=1, keepdims=True)
            prior = prior / np.maximum(norm, 1e-6)
    degree_feature = np.zeros(n_genes, dtype=np.float32)
    for gene, graph_index in gene_to_graph.items():
        feature_index = gene_to_feature.get(gene)
        if feature_index is not None:
            degree_feature[feature_index] = float(degree[graph_index])
    if degree_feature.max() > 0:
        degree_feature = np.log1p(degree_feature) / np.log1p(float(degree_feature.max()))
    return np.concatenate([prior, degree_feature[:, None]], axis=1).astype(np.float32)


def _shuffle_edge_weights(
    arrays: dict[str, np.ndarray],
    *,
    n_drugs: int,
    seed: int,
) -> dict[str, np.ndarray]:
    result = {key: value.copy() for key, value in arrays.items()}
    rng = np.random.default_rng(int(seed) + 101)
    edge_ptr = result["edge_ptr"]
    for drug in range(n_drugs):
        start, end = int(edge_ptr[drug]), int(edge_ptr[drug + 1])
        if end - start <= 1:
            continue
        result["edge_weight"][start:end] = rng.permutation(result["edge_weight"][start:end]).astype(
            np.float32
        )
    return result


def _assemble_dynamic(
    per_drug: list[dict[str, Any]],
    *,
    compound_order: list[str],
    feature_genes: list[str],
    gene_to_graph: dict[str, int],
    adjacency: list[dict[int, float]],
    graph_genes: list[str],
    gene_prior: np.ndarray,
    gene_is_target: np.ndarray,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    if len(per_drug) != len(compound_order):
        raise ValueError(f"per_drug 长度 {len(per_drug)} != 药物数 {len(compound_order)}")

    node_ptr = [0]
    edge_ptr = [0]
    node_gene: list[int] = []
    node_root: list[bool] = []
    node_hop: list[int] = []
    node_weight: list[float] = []
    edge_index: list[list[int]] = [[], []]
    edge_weight: list[float] = []
    coverage: list[bool] = []
    coverage_ot: list[bool] = []
    tier: list[str] = []
    n_roots: list[int] = []
    n_neighbors: list[int] = []
    trimmed: list[bool] = []
    audit_rows: list[dict[str, Any]] = []

    for compound_uid, item in zip(compound_order, per_drug, strict=False):
        roots = [int(value) for value in item.get("roots", [])]
        neighbors = [int(value) for value in item.get("neighbors", [])]
        seen: set[int] = set()
        nodes: list[int] = []
        for value in [*roots, *neighbors]:
            if value not in seen:
                seen.add(value)
                nodes.append(value)
        edges, weights, n_edges = _induced_edges(
            nodes,
            feature_genes=feature_genes,
            gene_to_graph=gene_to_graph,
            adjacency=adjacency,
            graph_genes=graph_genes,
        )
        node_start = node_ptr[-1]
        node_gene.extend(nodes)
        node_root.extend([index < len(roots) for index in range(len(nodes))])
        node_hop.extend(int(item.get("hop_of", {}).get(value, 0)) for value in nodes)
        node_weight.extend(
            float(item.get("node_weight", {}).get(value, 1.0 if value in set(roots) else 0.0))
            for value in nodes
        )
        node_ptr.append(node_start + len(nodes))
        edge_index[0].extend(edges[0].tolist())
        edge_index[1].extend(edges[1].tolist())
        edge_weight.extend(weights.tolist())
        edge_ptr.append(edge_ptr[-1] + int(edges.shape[1]))
        drug_tier = str(item.get("tier", "none"))
        coverage.append(drug_tier in {"ot", "gdsc_only"})
        coverage_ot.append(drug_tier == "ot")
        tier.append(drug_tier)
        n_roots.append(len(roots))
        n_neighbors.append(len(nodes) - len(roots))
        trimmed.append(bool(item.get("trimmed", False)))
        audit_rows.append(
            {
                "compound_uid": compound_uid,
                "tier": drug_tier,
                "coverage": drug_tier in {"ot", "gdsc_only"},
                "n_roots": len(roots),
                "n_neighbors": len(nodes) - len(roots),
                "n_nodes": len(nodes),
                "n_edges": n_edges,
                "max_hop": int(
                    max(
                        (item.get("hop_of", {}).get(value, 0) for value in nodes),
                        default=0,
                    )
                ),
                "n_netgp_nodes": int(
                    sum(
                        1
                        for value in nodes
                        if value not in set(roots)
                        and float(item.get("node_weight", {}).get(value, 0.0)) > 0.0
                    )
                ),
                "trimmed": bool(item.get("trimmed", False)),
            }
        )

    arrays: dict[str, np.ndarray] = {
        "node_ptr": np.asarray(node_ptr, dtype=np.int64),
        "node_gene": np.asarray(node_gene, dtype=np.int64),
        "node_root": np.asarray(node_root, dtype=bool),
        "node_hop": np.asarray(node_hop, dtype=np.int8),
        "node_weight": np.asarray(node_weight, dtype=np.float32),
        "edge_ptr": np.asarray(edge_ptr, dtype=np.int64),
        "edge_index": (
            np.asarray(edge_index, dtype=np.int64)
            if edge_index[0]
            else np.zeros((2, 0), dtype=np.int64)
        ),
        "edge_weight": np.asarray(edge_weight, dtype=np.float32),
        "coverage": np.asarray(coverage, dtype=bool),
        "coverage_ot": np.asarray(coverage_ot, dtype=bool),
        "tier": np.asarray(tier, dtype=np.str_),
        "n_roots": np.asarray(n_roots, dtype=np.int64),
        "n_neighbors": np.asarray(n_neighbors, dtype=np.int64),
        "trimmed": np.asarray(trimmed, dtype=bool),
        "rewire_effective": np.zeros(len(compound_order), dtype=bool),
        "gene_is_target": gene_is_target.astype(bool, copy=False),
        "gene_prior": gene_prior.astype(np.float32, copy=False),
    }
    return arrays, pd.DataFrame(audit_rows)


def _cache_key(
    processed: Path,
    features: CellFeatureSet,
    config: dict[str, Any],
    *,
    netgp_hash: str,
) -> tuple[str, dict[str, Any]]:
    dti_path = processed / "dti.parquet"
    graph_path = processed / "graph_inputs.npz"
    pathway_path = processed / "student_inputs" / "pathway_weights.npz"
    core = {
        "version": int(config["version"]),
        "ppi_min_score": float(config["ppi_min_score"]),
        "max_hops": int(config["max_hops"]),
        "max_neighbors_per_target": int(config["max_neighbors_per_target"]),
        "max_nodes_per_drug": int(config["max_nodes_per_drug"]),
        "netgp_top_k": int(config["netgp_top_k"]),
        "netgp_weight_bonus": float(config["netgp_weight_bonus"]),
        "graph_control": str(config["graph_control"]),
        "dti_control": str(config["dti_control"]),
        "gene_control": str(config["gene_control"]),
        "edge_control": str(config["edge_control"]),
        "prior_dim": int(config["prior_dim"]),
        "seed": int(config["seed"]),
        "coverage": str(config["coverage"]),
        "dti_sha256": _sha256_file(dti_path),
        "graph_inputs_sha256": _sha256_file(graph_path),
        "pathway_weights_sha256": (_sha256_file(pathway_path) if pathway_path.is_file() else ""),
        "gene_space_sha256": hashlib.sha256(
            "\n".join(features.gene_ids).encode("utf-8")
        ).hexdigest(),
        "netgp_hash": str(netgp_hash),
        "code_version": "dynamic_graph_v2",
    }
    return _sha256_payload(core), core


def build_dynamic_graphs(
    processed_dir: str | Path,
    features: CellFeatureSet,
    drugs: DrugFeatureSet,
    *,
    config: dict[str, Any] | None = None,
    netgp_features: Any | None = None,
    netgp_config: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> DynamicGraphBundle:
    """构建/加载每药多跳动态图候选子图。"""

    processed = Path(processed_dir)
    cfg = _resolve_config(config)
    if netgp_features is None and bool(cfg.get("netgp_top_k", 0)) > 0:
        from kite_drp.train.netgp_features import build_netgp_features

        netgp_cfg = dict(netgp_config or {})
        netgp_cfg.setdefault("top_k", int(cfg["netgp_top_k"]))
        netgp_cfg.setdefault("ppi_min_score", float(cfg["ppi_min_score"]))
        netgp_features = build_netgp_features(
            processed,
            features,
            drugs,
            config=netgp_cfg,
            cache_dir=(Path(cache_dir) / "netgp" if cache_dir is not None else None),
        )
    netgp_hash = str(netgp_features.spec.get("hash", "")) if netgp_features is not None else ""
    cache_hash, cache_core = _cache_key(processed, features, cfg, netgp_hash=netgp_hash)
    default_root = processed.parent / "interim" / "teacher" / "dynamic_graph"
    cache_root = (Path(cache_dir) if cache_dir is not None else default_root) / cache_hash[:16]
    cache_graph = cache_root / "graphs.npz"
    cache_spec = cache_root / "spec.json"
    cache_audit = cache_root / "audit.json"
    if not force and cache_graph.is_file() and cache_spec.is_file():
        with np.load(cache_graph, allow_pickle=False) as payload:
            arrays = {key: payload[key] for key in payload.files}
        spec_payload = json.loads(cache_spec.read_text(encoding="utf-8"))
        if spec_payload.get("hash") == cache_hash:
            audit = (
                pd.read_json(cache_audit, orient="records")
                if cache_audit.is_file()
                else pd.DataFrame()
            )
            return DynamicGraphBundle(arrays=arrays, spec=spec_payload, audit=audit)

    graph = load_graph_inputs(processed)
    dti = _load_dti(processed)
    graph_genes, adjacency, degree = _build_adjacency(graph, min_score=float(cfg["ppi_min_score"]))
    gene_to_graph = {gene: index for index, gene in enumerate(graph_genes)}
    gene_to_feature = {gene: index for index, gene in enumerate(features.gene_ids)}
    roots, tiers, root_names, root_stats = _root_table(
        dti, compound_order=drugs.compound_uid, gene_to_feature=gene_to_feature
    )
    if str(cfg["dti_control"]) == "permute_drugs":
        roots = _permute_roots(roots, tiers, drugs.compound_uid, seed=int(cfg["seed"]))
        # 靶点被置换后，原药的 NetGP 间接靶点不能再泄漏进控制组。
        netgp_lookup = {}
    elif str(cfg["dti_control"]) != "none":
        raise ValueError(f"未知 dti_control：{cfg['dti_control']}")
    else:
        netgp_lookup = _netgp_lookup(netgp_features)
    node_data: list[dict[str, Any]] = []
    for drug_index, compound_uid in enumerate(drugs.compound_uid):
        root_indices = roots.get(compound_uid, [])
        selected_roots, nonroots, hop_of, trimmed = _select_nodes_hops(
            root_indices,
            feature_genes=features.gene_ids,
            gene_to_feature=gene_to_feature,
            gene_to_graph=gene_to_graph,
            adjacency=adjacency,
            graph_genes=graph_genes,
            max_neighbors_per_target=int(cfg["max_neighbors_per_target"]),
            max_nodes_per_drug=int(cfg["max_nodes_per_drug"]),
            max_hops=int(cfg["max_hops"]),
            netgp_weights=netgp_lookup.get(drug_index, {}),
            netgp_weight_bonus=float(cfg["netgp_weight_bonus"]),
        )
        node_weight = dict.fromkeys(selected_roots, 1.0)
        for gene in nonroots:
            weight = float(netgp_lookup.get(drug_index, {}).get(gene, 0.0))
            if weight > 0:
                node_weight[gene] = weight
        node_data.append(
            {
                "roots": selected_roots,
                "neighbors": nonroots,
                "hop_of": hop_of,
                "node_weight": node_weight,
                "tier": tiers.get(compound_uid, "none"),
                "trimmed": trimmed,
            }
        )

    gene_is_target = np.zeros(len(features.gene_ids), dtype=bool)
    for indices in drugs.target_indices:
        gene_is_target[np.asarray(indices, dtype=np.int64)] = True
    gene_prior = _build_gene_prior(
        processed,
        features,
        gene_to_feature,
        gene_to_graph,
        degree,
        prior_dim=int(cfg["prior_dim"]),
        seed=int(cfg["seed"]),
    )
    arrays, audit = _assemble_dynamic(
        node_data,
        compound_order=drugs.compound_uid,
        feature_genes=features.gene_ids,
        gene_to_graph=gene_to_graph,
        adjacency=adjacency,
        graph_genes=graph_genes,
        gene_prior=gene_prior,
        gene_is_target=gene_is_target,
    )

    if str(cfg["gene_control"]) == "random_matched":
        feature_valid = {
            "ge": features.gene_ge_valid,
            "cnv": features.gene_cnv_valid,
            "mu": features.gene_mu_available,
        }
        pseudo = _pseudo_neighbor_matches(
            arrays,
            compound_order=drugs.compound_uid,
            feature_genes=features.gene_ids,
            gene_to_graph=gene_to_graph,
            graph_genes=graph_genes,
            adjacency=adjacency,
            degree=degree,
            feature_valid=feature_valid,
            config={"seed": int(cfg["seed"])},
        )
        for item in pseudo:
            item.setdefault("hop_of", dict.fromkeys(item.get("neighbors", []), 1))
            item["node_weight"] = dict.fromkeys(item.get("neighbors", []), 0.0)
        arrays, audit = _assemble_dynamic(
            pseudo,
            compound_order=drugs.compound_uid,
            feature_genes=features.gene_ids,
            gene_to_graph=gene_to_graph,
            adjacency=adjacency,
            graph_genes=graph_genes,
            gene_prior=gene_prior,
            gene_is_target=gene_is_target,
        )
    elif str(cfg["gene_control"]) != "none":
        raise ValueError(f"未知 gene_control：{cfg['gene_control']}")

    if str(cfg["graph_control"]) == "configuration":
        arrays = _rewire_degree(arrays, compound_order=drugs.compound_uid, seed=int(cfg["seed"]))
    elif str(cfg["graph_control"]) != "none":
        raise ValueError(f"未知 graph_control：{cfg['graph_control']}")

    if str(cfg["edge_control"]) == "shuffle":
        arrays = _shuffle_edge_weights(
            arrays, n_drugs=len(drugs.compound_uid), seed=int(cfg["seed"])
        )
    elif str(cfg["edge_control"]) != "none":
        raise ValueError(f"未知 edge_control：{cfg['edge_control']}")

    if str(cfg["coverage"]) == "ot":
        arrays["coverage"] = arrays["coverage_ot"].copy()

    spec = {
        **cache_core,
        "hash": cache_hash,
        "cache_dir": str(cache_root),
        "n_drugs": len(drugs.compound_uid),
        "n_covered": int(arrays["coverage"].sum()),
        "n_covered_ot": int(arrays["coverage_ot"].sum()),
        "n_nodes": int(arrays["node_gene"].size),
        "n_edges": int(arrays["edge_index"].shape[1] // 2),
        "n_target_genes": int(gene_is_target.sum()),
        "prior_dim": int(gene_prior.shape[1]),
        "coverage_counts": {
            "ot": int((arrays["tier"] == "ot").sum()),
            "gdsc_only": int((arrays["tier"] == "gdsc_only").sum()),
            "none": int((arrays["tier"] == "none").sum()),
        },
        "root_stats": root_stats,
        "rewire_effective": int(arrays["rewire_effective"].sum()),
        "trimmed": int(arrays["trimmed"].sum()),
        "n_netgp_nodes": int(audit["n_netgp_nodes"].sum()) if "n_netgp_nodes" in audit else 0,
        "root_names": root_names,
    }
    cache_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_graph, **arrays)
    cache_spec.write_text(
        json.dumps(spec, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    audit.to_json(cache_audit, orient="records", force_ascii=False, indent=2)
    return DynamicGraphBundle(arrays=arrays, spec=spec, audit=audit)


def dynamic_graph_tensors(
    bundle: DynamicGraphBundle | dict[str, np.ndarray],
    *,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """把 numpy 数组转成模型/测试可用的张量。"""

    arrays = bundle.arrays if isinstance(bundle, DynamicGraphBundle) else bundle
    tensors: dict[str, torch.Tensor] = {}
    for key, dtype in (
        ("node_ptr", torch.long),
        ("node_gene", torch.long),
        ("node_root", torch.bool),
        ("node_hop", torch.long),
        ("node_weight", torch.float32),
        ("edge_ptr", torch.long),
        ("edge_index", torch.long),
        ("edge_weight", torch.float32),
        ("coverage", torch.bool),
        ("coverage_ot", torch.bool),
        ("n_roots", torch.long),
        ("n_neighbors", torch.long),
        ("trimmed", torch.bool),
        ("rewire_effective", torch.bool),
        ("gene_is_target", torch.bool),
        ("gene_prior", torch.float32),
    ):
        tensors[key] = torch.as_tensor(np.asarray(arrays[key]), dtype=dtype, device=device)
    return tensors


__all__ = [
    "DEFAULT_DYNAMIC_GRAPH_CONFIG",
    "DynamicGraphBundle",
    "build_dynamic_graphs",
    "dynamic_graph_tensors",
]
