"""动态图候选子图：契约、确定性、保度重连与随机基因对照。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kite_drp.train.dynamic_graph import build_dynamic_graphs
from kite_drp.train.features import build_cell_features, build_drug_features

pytestmark = pytest.mark.skipif(
    not Path("data/processed/dti.parquet").is_file()
    or not Path("data/processed/graph_inputs.npz").is_file(),
    reason="需要 data/processed 的 DTI/PPI 产物",
)


def _features_and_drugs():
    features = build_cell_features("data/processed", split_id="p2_ldo_s0", fold=0)
    drugs = build_drug_features("data/processed")
    return features, drugs


def _degree(arrays: dict[str, np.ndarray], drug: int) -> np.ndarray:
    start, end = int(arrays["edge_ptr"][drug]), int(arrays["edge_ptr"][drug + 1])
    n_nodes = int(arrays["node_ptr"][drug + 1] - arrays["node_ptr"][drug])
    edges = arrays["edge_index"][:, start:end]
    return np.bincount(edges.reshape(-1), minlength=n_nodes)


def test_dynamic_graph_contract(tmp_path: Path) -> None:
    features, drugs = _features_and_drugs()
    bundle = build_dynamic_graphs(
        "data/processed",
        features,
        drugs,
        config={
            "max_nodes_per_drug": 32,
            "max_hops": 2,
            "max_neighbors_per_target": 4,
            "netgp_top_k": 8,
        },
        cache_dir=tmp_path,
        force=True,
    )
    arrays = bundle.arrays
    n_drugs = len(drugs.compound_uid)
    assert arrays["node_ptr"].shape == (n_drugs + 1,)
    assert arrays["edge_ptr"].shape == (n_drugs + 1,)
    assert np.all(np.diff(arrays["node_ptr"]) >= 0)
    assert np.all(np.diff(arrays["edge_ptr"]) >= 0)
    assert arrays["node_gene"].size == arrays["node_ptr"][-1]
    assert arrays["node_weight"].shape == arrays["node_gene"].shape
    assert arrays["node_hop"].shape == arrays["node_gene"].shape
    assert arrays["gene_prior"].shape == (len(features.gene_ids), 8)
    assert arrays["edge_index"].shape[1] == arrays["edge_ptr"][-1]
    assert arrays["edge_weight"].shape == (arrays["edge_index"].shape[1],)
    assert arrays["coverage"].sum() == 213
    assert bundle.spec["coverage_counts"] == {"ot": 104, "gdsc_only": 109, "none": 73}
    # 根节点必须排在每个药物节点块的前部；根权重为 1。
    for drug in range(n_drugs):
        start, end = int(arrays["node_ptr"][drug]), int(arrays["node_ptr"][drug + 1])
        roots = arrays["node_root"][start:end]
        n_roots = int(arrays["n_roots"][drug])
        assert roots[:n_roots].all()
        assert not roots[n_roots:].any()
        if n_roots:
            np.testing.assert_allclose(arrays["node_weight"][start : start + n_roots], 1.0)
        edge_start = int(arrays["edge_ptr"][drug])
        edge_end = int(arrays["edge_ptr"][drug + 1])
        edges = arrays["edge_index"][:, edge_start:edge_end]
        if edges.size:
            assert edges.min() >= 0
            assert edges.max() < end - start


def test_dynamic_graph_is_deterministic(tmp_path: Path) -> None:
    features, drugs = _features_and_drugs()
    config = {
        "max_nodes_per_drug": 32,
        "max_hops": 2,
        "max_neighbors_per_target": 4,
        "netgp_top_k": 8,
    }
    first = build_dynamic_graphs(
        "data/processed", features, drugs, config=config, cache_dir=tmp_path / "a", force=True
    )
    second = build_dynamic_graphs(
        "data/processed", features, drugs, config=config, cache_dir=tmp_path / "b", force=True
    )
    assert first.spec["hash"] == second.spec["hash"]
    for key in (
        "node_ptr",
        "node_gene",
        "node_root",
        "node_weight",
        "node_hop",
        "edge_ptr",
        "edge_index",
        "edge_weight",
        "coverage",
        "gene_prior",
    ):
        np.testing.assert_array_equal(first.arrays[key], second.arrays[key])


def test_dynamic_graph_rewire_preserves_degrees(tmp_path: Path) -> None:
    features, drugs = _features_and_drugs()
    base_config = {
        "max_nodes_per_drug": 32,
        "max_hops": 2,
        "max_neighbors_per_target": 4,
        "netgp_top_k": 8,
    }
    true = build_dynamic_graphs(
        "data/processed",
        features,
        drugs,
        config=base_config,
        cache_dir=tmp_path / "true",
        force=True,
    )
    rewired = build_dynamic_graphs(
        "data/processed",
        features,
        drugs,
        config={**base_config, "graph_control": "configuration", "seed": 7},
        cache_dir=tmp_path / "rewired",
        force=True,
    )
    assert rewired.spec["rewire_effective"] > 0
    np.testing.assert_array_equal(true.arrays["node_ptr"], rewired.arrays["node_ptr"])
    np.testing.assert_array_equal(true.arrays["edge_ptr"], rewired.arrays["edge_ptr"])
    for drug in range(len(drugs.compound_uid)):
        np.testing.assert_array_equal(_degree(true.arrays, drug), _degree(rewired.arrays, drug))


def test_dynamic_graph_random_genes_keep_roots(tmp_path: Path) -> None:
    features, drugs = _features_and_drugs()
    base_config = {
        "max_nodes_per_drug": 32,
        "max_hops": 2,
        "max_neighbors_per_target": 4,
        "netgp_top_k": 8,
    }
    base = build_dynamic_graphs(
        "data/processed",
        features,
        drugs,
        config=base_config,
        cache_dir=tmp_path / "base",
        force=True,
    )
    random = build_dynamic_graphs(
        "data/processed",
        features,
        drugs,
        config={**base_config, "gene_control": "random_matched", "seed": 11},
        cache_dir=tmp_path / "random",
        force=True,
    )
    np.testing.assert_array_equal(base.arrays["node_root"], random.arrays["node_root"])
    np.testing.assert_array_equal(base.arrays["n_roots"], random.arrays["n_roots"])
    assert int(random.arrays["n_neighbors"].sum()) == int(base.arrays["n_neighbors"].sum())


def test_dynamic_graph_cache_hash_changes_with_caps(tmp_path: Path) -> None:
    features, drugs = _features_and_drugs()
    first = build_dynamic_graphs(
        "data/processed",
        features,
        drugs,
        config={"max_nodes_per_drug": 64, "netgp_top_k": 8},
        cache_dir=tmp_path / "a",
        force=True,
    )
    second = build_dynamic_graphs(
        "data/processed",
        features,
        drugs,
        config={"max_nodes_per_drug": 32, "netgp_top_k": 8},
        cache_dir=tmp_path / "b",
        force=True,
    )
    assert first.spec["hash"] != second.spec["hash"]
    assert first.spec["n_nodes"] != second.spec["n_nodes"]
