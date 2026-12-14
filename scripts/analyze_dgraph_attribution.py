#!/usr/bin/env python
"""导出 T3-DG 的逐 pair 归因诊断（预测差、gate、图修正、图规模）。

只做推理，不训练。用于回答“动态图为什么没有提升”：把最终预测差、图表示
（dg_aux 残差）和 gate 分解到药物/细胞/残差三个层次。

示例：
    uv run python scripts/analyze_dgraph_attribution.py \
        --runs-root experiments/dgraph_attribution \
        --fold 0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from kite_drp.common.paths import REPO_ROOT
from kite_drp.data.dataset import TeacherPairDataset
from kite_drp.train.data import build_pair_tensors, make_loader
from kite_drp.train.dynamic_graph import build_dynamic_graphs
from kite_drp.train.engine import move_batch, resolve_device
from kite_drp.train.features import (
    build_cell_features,
    build_drug_features,
    build_fold_similarity,
    resolve_neighbor_source,
    resolve_similarity_config,
)
from kite_drp.train.netgp_features import build_netgp_features
from kite_drp.train.teacher_train import _build_model


@dataclass
class SharedData:
    base: TeacherPairDataset
    features: Any
    drugs: Any
    tensors: Any
    dynamic_cfg: dict[str, Any]
    dynamic_prior_dim: int
    dynamic_max_hop: int
    paths: dict[str, Any]


def _load_config(run_dir: Path) -> dict[str, Any]:
    for name in ("resolved_config.yaml", ".hydra/config.yaml"):
        path = run_dir / name
        if path.is_file():
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
    raise FileNotFoundError(f"{run_dir} 缺少 resolved_config.yaml")


def _prepare_shared(
    config: dict[str, Any],
    *,
    split_id: str,
    fold: int,
) -> SharedData:
    paths = config["paths"]
    processed = REPO_ROOT / paths["processed_dir"]
    splits = REPO_ROOT / paths["splits_dir"]
    pool = str(config.get("pool", "M-716"))
    base = TeacherPairDataset(
        processed,
        split_id=split_id,
        fold=fold,
        pool=pool,
        split_dir=splits,
    )
    features = build_cell_features(processed, split_id=split_id, fold=fold)
    drugs = build_drug_features(processed)
    active_modalities = list(config["teacher"].get("modalities", ["GE", "MU", "CNV"]))
    similarity_cfg = resolve_similarity_config(config, active_modalities)
    neighbor_source = resolve_neighbor_source(config["teacher"], active_modalities)
    similarity_enabled = (
        bool(config.get("similarity", {}).get("enabled", True))
        and str(config["teacher"].get("name", "t0"))
        in {"t0", "t0_p0", "t0_p1", "t1", "t1_graph_only", "t1_local", "t1_mlp", "t2", "t3_dg"}
        and bool(config["teacher"].get("use_neighbor", True))
    )
    target_max_tokens = (
        int(config["teacher"].get("target_max_tokens", 64))
        if bool(config["teacher"].get("target_branch", False))
        else 0
    )
    if similarity_enabled:
        fold_def = next(item for item in base.split["folds"] if int(item["fold"]) == fold)
        neighbors, weights, _, _ = build_fold_similarity(
            features,
            train_cells=list(fold_def["train"]),
            config=similarity_cfg,
            processed_dir=processed,
            split_id=split_id,
            fold=fold,
            cache_dir=REPO_ROOT / paths["interim_dir"] / "teacher" / "similarity",
        )
        tensors = build_pair_tensors(
            features,
            drugs,
            neighbors=neighbors,
            weights=weights,
            neighbor_source=neighbor_source,
            target_max_tokens=target_max_tokens,
            target_modalities=active_modalities,
        )
    else:
        tensors = build_pair_tensors(
            features,
            drugs,
            target_max_tokens=target_max_tokens,
            target_modalities=active_modalities,
        )
    dynamic_cfg = config["teacher"].get("dynamic_graph", {}) or {}
    prior_dim = int(dynamic_cfg.get("prior_dim", 8))
    max_hop = int(dynamic_cfg.get("max_hops", 2))
    return SharedData(
        base=base,
        features=features,
        drugs=drugs,
        tensors=tensors,
        dynamic_cfg=dynamic_cfg,
        dynamic_prior_dim=max(prior_dim, 2),
        dynamic_max_hop=max_hop,
        paths=paths,
    )


def _build_dynamic_bundle(config: dict[str, Any], shared: SharedData) -> tuple[Any, Any]:
    paths = shared.paths
    processed = REPO_ROOT / paths["processed_dir"]
    netgp_cfg = config["teacher"].get("netgp", {}) or {}
    netgp_bundle = None
    if bool(netgp_cfg.get("enabled", False)):
        netgp_bundle = build_netgp_features(
            processed,
            shared.features,
            shared.drugs,
            config=netgp_cfg,
            cache_dir=REPO_ROOT / paths["interim_dir"] / "teacher" / "netgp_features",
        )
    dynamic_bundle = build_dynamic_graphs(
        processed,
        shared.features,
        shared.drugs,
        config=config["teacher"].get("dynamic_graph", {}) or {},
        netgp_features=netgp_bundle,
        netgp_config=netgp_cfg,
        cache_dir=REPO_ROOT / paths["interim_dir"] / "teacher" / "dynamic_graph",
    )
    return dynamic_bundle, netgp_bundle


def _pair_graph_stats(batch: Any) -> dict[str, np.ndarray]:
    n_pairs = int(batch.y.size(0))
    result: dict[str, np.ndarray] = {}
    node_pair = getattr(batch, "local_node_pair", None)
    edge_pair = getattr(batch, "local_edge_pair", None)
    if node_pair is None:
        return result
    node_pair = node_pair.long()
    n_nodes = torch.bincount(node_pair, minlength=n_pairs)
    result["n_nodes"] = n_nodes.float().cpu().numpy()
    root = getattr(batch, "local_node_root", None)
    if root is not None:
        n_roots = torch.bincount(node_pair, weights=root.float(), minlength=n_pairs)
        result["n_roots"] = n_roots.cpu().numpy()
        result["frac_nonroot"] = (
            ((n_nodes.float() - n_roots) / n_nodes.clamp_min(1).float()).cpu().numpy()
        )
    if edge_pair is not None:
        edge_pair = edge_pair.long()
        n_edges = torch.bincount(edge_pair, minlength=n_pairs)
        result["n_edges"] = n_edges.float().cpu().numpy()
        edge_weight = getattr(batch, "local_edge_weight", None)
        if edge_weight is not None and edge_weight.numel():
            weight_sum = torch.bincount(edge_pair, weights=edge_weight.float(), minlength=n_pairs)
            result["edge_weight_mean"] = (weight_sum / n_edges.clamp_min(1).float()).cpu().numpy()
    values = getattr(batch, "local_node_values", None)
    if values is not None and values.numel():
        values = values.float()
        counts = n_nodes.clamp_min(1).float()
        total = torch.zeros((n_pairs, values.size(1)), dtype=values.dtype, device=values.device)
        total = total.index_add(0, node_pair, values)
        total_sq = torch.zeros_like(total)
        total_sq = total_sq.index_add(0, node_pair, values * values)
        mean = total / counts.unsqueeze(-1)
        var = (total_sq / counts.unsqueeze(-1) - mean * mean).clamp_min(0.0)
        result["node_value_std_mean"] = var.sqrt().mean(dim=1).cpu().numpy()
    for key in ("local_graph_coverage", "local_graph_observed", "local_graph_tier"):
        value = getattr(batch, key, None)
        if value is not None:
            result[key.removeprefix("local_graph_")] = value.float().cpu().numpy()
    return result


@torch.no_grad()
def _infer_run(
    run_dir: Path,
    *,
    fold: int,
    device: torch.device,
    shared: SharedData,
) -> None:
    config = _load_config(run_dir)
    teacher_name = str(config["teacher"].get("name", ""))
    dynamic_bundle = None
    netgp_bundle = None
    if teacher_name == "t3_dg":
        dynamic_bundle, netgp_bundle = _build_dynamic_bundle(config, shared)
    model = _build_model(
        config,
        pathway_dim=int(shared.features.ge.shape[1]),
        morgan_dim=int(shared.drugs.morgan.shape[1]),
        n_target_genes=shared.drugs.target_dim,
        dynamic_prior_dim=(
            int(dynamic_bundle.arrays["gene_prior"].shape[1]) if dynamic_bundle is not None else 0
        ),
        dynamic_max_hop=int(config["teacher"].get("dynamic_graph", {}).get("max_hops", 2)),
    )
    model = model.to(device)
    checkpoint_path = run_dir / f"fold{fold}" / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model", checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] {run_dir.name} missing={missing}", flush=True)
    if unexpected:
        print(f"[warn] {run_dir.name} unexpected={unexpected}", flush=True)
    model.eval()
    loader = make_loader(
        shared.base,
        shared.tensors,
        shared.drugs,
        split="val",
        batch_size=int(config["train"].get("batch_size", 512)),
        shuffle=False,
        use_gin=bool(config["teacher"].get("use_gin", False)),
        dynamic_graphs=(dynamic_bundle.arrays if dynamic_bundle is not None else None),
        netgp_features=netgp_bundle,
    )
    rows: list[pd.DataFrame] = []
    corrections: list[np.ndarray] = []
    row_indices: list[np.ndarray] = []
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        correction = output.aux.get("dg_correction")
        if isinstance(correction, torch.Tensor):
            corr = correction.float().cpu().numpy()
        else:
            corr = np.zeros((int(batch.y.size(0)), 1), dtype=np.float32)
        corrections.append(corr)
        row_indices.append(batch.row_index.cpu().numpy())
        z_pair = output.z_pair.float().cpu().numpy()
        z_p1 = z_pair - corr if corr.shape[1] == z_pair.shape[1] else z_pair
        payload: dict[str, np.ndarray] = {
            "row_index": batch.row_index.cpu().numpy(),
            "drug_idx": batch.drug_idx.cpu().numpy(),
            "cell_idx": batch.cell_idx.cpu().numpy(),
            "y_true": batch.y.cpu().numpy(),
            "label_mask": (
                batch.label_mask.cpu().numpy().astype(bool)
                if batch.label_mask is not None
                else np.ones(int(batch.y.size(0)), dtype=bool)
            ),
            "y_pred": output.y_hat.float().cpu().numpy(),
            "y_p1_pred": (
                output.aux["y_p1"].float().cpu().numpy()
                if "y_p1" in output.aux
                else output.y_hat.float().cpu().numpy()
            ),
            "y_dg_aux_pred": (
                output.aux["y_dg_aux"].float().cpu().numpy()
                if "y_dg_aux" in output.aux
                else output.y_hat.float().cpu().numpy()
            ),
            "corr_norm": np.linalg.norm(corr, axis=1),
            "z_pair_p1_norm": np.linalg.norm(z_p1, axis=1),
            "rel_corr_norm": np.linalg.norm(corr, axis=1)
            / np.maximum(np.linalg.norm(z_p1, axis=1), 1e-6),
        }
        for key, value in _pair_graph_stats(batch).items():
            payload[key] = value
        for key, name in (
            ("dg_gate", "gate"),
            ("dg_edge_residual", "edge_residual"),
            ("dg_support_mean", "support_mean"),
        ):
            value = output.aux.get(key)
            if isinstance(value, torch.Tensor):
                array = value.detach().float().cpu().numpy().reshape(-1)
                payload[name] = (
                    array
                    if array.size == int(batch.y.size(0))
                    else np.full(int(batch.y.size(0)), float(array.mean()), dtype=np.float32)
                )
        rows.append(pd.DataFrame(payload))
    frame = pd.concat(rows, ignore_index=True)
    frame["compound_uid"] = shared.base.pairs.iloc[frame["row_index"].to_numpy()][
        "compound_uid"
    ].to_numpy()
    frame["cell_line_uid"] = shared.base.pairs.iloc[frame["row_index"].to_numpy()][
        "cell_line_uid"
    ].to_numpy()
    out_dir = run_dir / f"fold{fold}"
    frame.to_parquet(out_dir / "attribution_pairs.parquet", index=False)
    np.savez_compressed(
        out_dir / "attribution_correction.npz",
        correction=np.concatenate(corrections, axis=0),
        row_index=np.concatenate(row_indices, axis=0),
    )
    summary = {
        "run": run_dir.name,
        "n_pairs": int(len(frame)),
        "n_covered": int((frame.get("coverage", pd.Series(0, index=frame.index)) > 0).sum()),
        "gate_mean": float(frame["gate"].mean()) if "gate" in frame else 0.0,
        "corr_norm_mean": float(frame["corr_norm"].mean()),
        "rel_corr_norm_mean": float(frame["rel_corr_norm"].mean()),
        "edge_residual_mean": (
            float(frame["edge_residual"].mean()) if "edge_residual" in frame else 0.0
        ),
    }
    (out_dir / "attribution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="T3-DG attribution inference")
    parser.add_argument("--runs-root", default="experiments/dgraph_attribution")
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    root = Path(args.runs_root)
    if not root.is_absolute():
        root = REPO_ROOT / root
    if args.runs:
        run_dirs = [Path(item) for item in args.runs]
        run_dirs = [item if item.is_absolute() else root / item for item in run_dirs]
    else:
        run_dirs = sorted((root / "runs").glob("*_s0"))
    run_dirs = [item for item in run_dirs if (item / f"fold{args.fold}" / "best.pt").is_file()]
    if not run_dirs:
        raise SystemExit(f"{root} 下没有可分析的 run")
    anchor = _load_config(run_dirs[0])
    split = anchor["split"]
    split_id = f"{split['protocol']}_s{int(split['seed'])}"
    shared = _prepare_shared(anchor, split_id=split_id, fold=args.fold)
    device = resolve_device(args.device)
    for run_dir in run_dirs:
        _infer_run(run_dir, fold=args.fold, device=device, shared=shared)


if __name__ == "__main__":
    main()
