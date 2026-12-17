"""教师训练入口（Hydra）。

用法：
    uv run python -m kite_drp.train.teacher_train teacher=b0 split=lco
    uv run python -m kite_drp.train.teacher_train teacher=t0 split=lco fold=all seed=0
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from kite_drp.common.paths import CONFIGS_DIR, REPO_ROOT
from kite_drp.data.dataset import TeacherPairDataset
from kite_drp.models.teacher.b0 import BilinearTeacher
from kite_drp.models.teacher.common import count_parameters
from kite_drp.models.teacher.p2_readout import P2ReadoutTeacher
from kite_drp.models.teacher.t0 import T0Teacher
from kite_drp.models.teacher.t1 import T1Teacher
from kite_drp.models.teacher.t1_local import T1LocalTeacher, T1MlpHeadTeacher
from kite_drp.models.teacher.t2 import T2DualTeacher
from kite_drp.models.teacher.t3_dgraph import T3DynamicTeacher
from kite_drp.train.data import build_pair_tensors, make_loader
from kite_drp.train.dynamic_graph import build_dynamic_graphs
from kite_drp.train.engine import evaluate, fit_teacher, resolve_device, set_seed
from kite_drp.train.features import (
    build_cell_features,
    build_drug_features,
    build_fold_similarity,
    resolve_neighbor_source,
    resolve_similarity_config,
)
from kite_drp.train.local_graph import build_local_graphs, local_graph_tensors
from kite_drp.train.netgp_features import build_netgp_features
from kite_drp.train.ppi_features import build_ppi_features
from kite_drp.train.t1_graph import build_t1_graph, graph_tensors


def _build_model(
    config: dict[str, Any],
    *,
    pathway_dim: int,
    morgan_dim: int,
    n_target_genes: int,
    n_graph_genes: int | None = None,
    cell_in_dim: int | None = None,
    ppi_summary_dim: int = 0,
    ppi_rwr_dim: int = 0,
    ppi_meta_dim: int = 0,
    netgp_top_k: int = 0,
    netgp_pathway_dim: int = 0,
    netgp_reliability_dim: int = 0,
    dynamic_prior_dim: int = 0,
    dynamic_max_hop: int = 2,
) -> torch.nn.Module:
    teacher = config["teacher"]
    name = str(teacher.get("name", "t0"))
    common = {
        "pathway_dim": pathway_dim,
        "morgan_dim": morgan_dim,
        "n_target_genes": n_target_genes,
        "d_model": int(teacher.get("d_model", 256)),
        "hidden": int(teacher.get("hidden", 256)),
        "dropout": float(teacher.get("dropout", 0.1)),
        "use_gin": bool(teacher.get("use_gin", False)),
        "use_morgan": bool(teacher.get("use_morgan", True)),
        "use_targets": bool(teacher.get("use_targets", True)),
        "target_embed_dim": int(teacher.get("target_embed_dim", 16)),
        "modalities": list(teacher.get("modalities", ["GE", "MU", "CNV"])),
    }
    if name == "b0":
        return BilinearTeacher(**common)
    if name in {
        "t0",
        "t0_p0",
        "t0_p1",
        "t1",
        "t1_graph_only",
        "t1_local",
        "t1_mlp",
        "p2_readout",
        "t2",
        "t3_dg",
    }:
        graph_model = name in {"t1", "t1_graph_only"}
        backbone = T0Teacher(
            **common,
            n_heads=int(teacher.get("n_heads", 4)),
            n_layers=int(teacher.get("n_layers", 2)),
            top_k=int(teacher.get("top_k", 64)),
            use_neighbor=bool(teacher.get("use_neighbor", True))
            and bool(config.get("similarity", {}).get("enabled", True)),
            modality_dropout=float(teacher.get("modality_dropout", 0.1)),
            readout=str(teacher.get("readout", "sum")),
            use_dense_shortcut=bool(teacher.get("use_dense_shortcut", False)),
            token_types=bool(teacher.get("token_types", False)),
            rank_embedding=bool(teacher.get("rank_embedding", False)),
            cell_readout=str(teacher.get("cell_readout", "mean")),
            masked_modalities=bool(teacher.get("masked_modalities", False)),
            cross_gate=bool(teacher.get("cross_gate", False)),
            shared_pathway=bool(teacher.get("shared_pathway", False)),
            shared_pathway_proj=bool(teacher.get("shared_pathway_proj", False)),
            use_cls_proj=bool(teacher.get("use_cls_proj", True)),
            cls_proj_mode=str(teacher.get("cls_proj_mode", "full")),
            cls_proj_rank=int(teacher.get("cls_proj_rank", 64)),
            target_branch=bool(teacher.get("target_branch", False)),
            target_gene_layers=int(teacher.get("target_gene_layers", 1)),
            use_gene_table=not graph_model,
            use_target_table=not graph_model,
        )
        if not graph_model:
            if name == "t2":
                tower_cfg = teacher.get("tower", {}) or {}
                tower = T0Teacher(
                    pathway_dim=pathway_dim,
                    morgan_dim=morgan_dim,
                    n_target_genes=n_target_genes,
                    d_model=int(tower_cfg.get("d_model", 192)),
                    hidden=int(tower_cfg.get("hidden", 192)),
                    dropout=float(tower_cfg.get("dropout", teacher.get("dropout", 0.1))),
                    use_gin=False,
                    use_morgan=bool(tower_cfg.get("use_morgan", True)),
                    use_targets=bool(tower_cfg.get("use_targets", True)),
                    target_embed_dim=int(
                        tower_cfg.get("target_embed_dim", teacher.get("target_embed_dim", 16))
                    ),
                    modalities=list(
                        tower_cfg.get("modalities", teacher.get("modalities", ["GE", "MU", "CNV"]))
                    ),
                    n_heads=int(tower_cfg.get("n_heads", 4)),
                    n_layers=int(tower_cfg.get("n_layers", 1)),
                    top_k=int(tower_cfg.get("top_k", 32)),
                    use_neighbor=bool(tower_cfg.get("use_neighbor", False)),
                    modality_dropout=float(
                        tower_cfg.get("modality_dropout", teacher.get("modality_dropout", 0.15))
                    ),
                    readout=str(tower_cfg.get("readout", "sum")),
                    use_dense_shortcut=bool(tower_cfg.get("use_dense_shortcut", False)),
                    token_types=bool(tower_cfg.get("token_types", True)),
                    rank_embedding=bool(tower_cfg.get("rank_embedding", True)),
                    cell_readout=str(tower_cfg.get("cell_readout", "attention")),
                    masked_modalities=bool(tower_cfg.get("masked_modalities", True)),
                    cross_gate=bool(tower_cfg.get("cross_gate", True)),
                    shared_pathway=bool(tower_cfg.get("shared_pathway", False)),
                    shared_pathway_proj=bool(tower_cfg.get("shared_pathway_proj", False)),
                    use_cls_proj=bool(tower_cfg.get("use_cls_proj", True)),
                    cls_proj_mode=str(tower_cfg.get("cls_proj_mode", "lowrank")),
                    cls_proj_rank=int(tower_cfg.get("cls_proj_rank", 64)),
                    target_branch=bool(tower_cfg.get("target_branch", True)),
                    target_gene_layers=int(tower_cfg.get("target_gene_layers", 1)),
                    use_gene_table=True,
                    use_target_table=True,
                )
                ppi_cfg = teacher.get("ppi", {}) or {}
                t2_cfg = teacher.get("t2", {}) or {}
                use_ppi = bool(ppi_cfg.get("enabled", False))
                return T2DualTeacher(
                    backbone,
                    tower,
                    summary_dim=ppi_summary_dim
                    if use_ppi and bool(ppi_cfg.get("use_summary", True))
                    else 0,
                    rwr_dim=ppi_rwr_dim if use_ppi and bool(ppi_cfg.get("use_rwr", True)) else 0,
                    n_pathways=pathway_dim
                    if use_ppi and bool(ppi_cfg.get("use_pathway", True))
                    else 0,
                    meta_dim=ppi_meta_dim,
                    netgp_top_k=netgp_top_k,
                    netgp_pathway_dim=netgp_pathway_dim,
                    netgp_reliability_dim=netgp_reliability_dim,
                    n_target_genes=n_target_genes,
                    modalities=list(teacher.get("modalities", ["GE", "MU", "CNV"])),
                    context_hidden=int(ppi_cfg.get("context_hidden", 64)),
                    dropout=float(t2_cfg.get("dropout", teacher.get("dropout", 0.1))),
                    fusion=str(t2_cfg.get("fusion", "global")),
                    alpha_init=float(t2_cfg.get("alpha_init", 0.0)),
                    tower_weight=float(t2_cfg.get("tower_weight", 0.3)),
                    context_mode=str(t2_cfg.get("context_mode", "add")),
                    ctx_gate_init=float(t2_cfg.get("ctx_gate_init", 0.0)),
                    netgp_gate_init=float(t2_cfg.get("netgp_gate_init", 0.0)),
                    zero_uncovered=bool(t2_cfg.get("zero_uncovered", True)),
                )
            if name == "t3_dg":
                t3_cfg = teacher.get("t3", {}) or {}
                return T3DynamicTeacher(
                    backbone,
                    node_value_dim=6,
                    prior_dim=max(int(dynamic_prior_dim), 2),
                    graph_hidden=int(t3_cfg.get("graph_hidden", 32)),
                    graph_layers=int(t3_cfg.get("graph_layers", 2)),
                    edge_hidden=int(t3_cfg.get("edge_hidden", 32)),
                    context_dim=int(t3_cfg.get("context_dim", 16)),
                    gate_hidden=int(t3_cfg.get("gate_hidden", 32)),
                    prior_hidden=int(t3_cfg.get("prior_hidden", 128)),
                    dropout=float(t3_cfg.get("dropout", teacher.get("dropout", 0.1))),
                    freeze_backbone=bool(t3_cfg.get("freeze_backbone", True)),
                    use_dynamic_edges=bool(t3_cfg.get("use_dynamic_edges", True)),
                    use_cell_edges=bool(t3_cfg.get("use_cell_edges", True)),
                    edge_scale=float(t3_cfg.get("edge_scale", 1.0)),
                    max_hop=int(t3_cfg.get("max_hop", dynamic_max_hop)),
                )
            if name == "p2_readout":
                p2_cfg = teacher.get("p2", {}) or {}
                return P2ReadoutTeacher(
                    backbone,
                    n_genes=n_target_genes,
                    hidden=int(p2_cfg.get("hidden", 64)),
                    readout_hidden=int(p2_cfg.get("readout_hidden", 128)),
                    dropout=float(p2_cfg.get("dropout", teacher.get("dropout", 0.1))),
                    residual_shrink=float(p2_cfg.get("residual_shrink", 1.0)),
                    use_neighbor=bool(p2_cfg.get("use_neighbor", True)),
                    use_gene_embedding=bool(p2_cfg.get("use_gene_embedding", True)),
                    gene_emb_dim=int(p2_cfg.get("gene_emb_dim", 16)),
                    pool=str(p2_cfg.get("pool", "attention")),
                    freeze_backbone=bool(p2_cfg.get("freeze_backbone", True)),
                )
            if name in {"t1_local", "t1_mlp"}:
                local_cfg = teacher.get("local_graph", {}) or {}
                if name == "t1_mlp":
                    return T1MlpHeadTeacher(
                        backbone,
                        hidden=int(local_cfg.get("mlp_hidden", 128)),
                        dropout=float(local_cfg.get("dropout", teacher.get("dropout", 0.1))),
                    )
                return T1LocalTeacher(
                    backbone,
                    hidden=int(local_cfg.get("hidden", 64)),
                    readout_hidden=int(local_cfg.get("readout_hidden", 128)),
                    condition_on=str(local_cfg.get("condition_on", "pair")),
                    propagation=str(local_cfg.get("propagation", "trainable")),
                    dropout=float(local_cfg.get("dropout", teacher.get("dropout", 0.1))),
                    residual_shrink=float(local_cfg.get("residual_shrink", 1.0)),
                    graph_head=bool(local_cfg.get("graph_head", False)),
                    use_residual_head=bool(local_cfg.get("use_residual_head", True)),
                    graph_condition=str(local_cfg.get("graph_condition", "cell")),
                    graph_alpha_init=float(local_cfg.get("graph_alpha_init", 0.0)),
                    attention_pool=bool(local_cfg.get("attention_pool", False)),
                    use_gene_embedding=bool(local_cfg.get("use_gene_embedding", False)),
                    edge_weighted=bool(local_cfg.get("edge_weighted", True)),
                )
            return backbone
        if n_graph_genes is None or cell_in_dim is None:
            raise ValueError("T1 需要 n_graph_genes / cell_in_dim")
        graph_cfg = teacher.get("graph", {}) or {}
        return T1Teacher(
            backbone,
            n_full_genes=n_target_genes,
            n_graph_genes=int(n_graph_genes),
            cell_in_dim=int(cell_in_dim),
            gene_emb_dim=int(teacher.get("target_embed_dim", 16)),
            graph_hidden=int(graph_cfg.get("hidden", 128)),
            graph_layers=int(graph_cfg.get("layers", 2)),
            graph_heads=int(graph_cfg.get("heads", 4)),
            dropout=float(graph_cfg.get("dropout", teacher.get("dropout", 0.1))),
            use_backbone=name != "t1_graph_only",
        )
    raise KeyError(
        f"本轮只实现 b0/t0/t0_p0/t0_p1/t1/t1_graph_only/t1_local/t1_mlp/p2_readout/t2/t3_dg，"
        f"收到 teacher={name}"
    )


def _split_id(config: dict[str, Any]) -> str:
    split = config["split"]
    return f"{split['protocol']}_s{int(split['seed'])}"


def _fold_list(config: dict[str, Any], total: int) -> list[int]:
    value = config.get("fold", 0)
    if isinstance(value, str):
        text = value.strip()
        if text == "all":
            return list(range(total))
        if "," in text:
            folds = sorted({int(item) for item in text.split(",") if item.strip()})
            if any(fold < 0 or fold >= total for fold in folds):
                raise ValueError(f"fold 越界：{folds}（共 {total} 折）")
            return folds
    elif isinstance(value, (list, tuple)):
        folds = sorted({int(item) for item in value})
        if any(fold < 0 or fold >= total for fold in folds):
            raise ValueError(f"fold 越界：{folds}（共 {total} 折）")
        return folds
    return [int(value)]


def _run_fold(
    config: dict[str, Any],
    *,
    fold: int,
    split_id: str,
    run_dir: Path,
) -> dict[str, Any]:
    paths = config["paths"]
    processed = REPO_ROOT / paths["processed_dir"]
    splits = REPO_ROOT / paths["splits_dir"]
    seed = int(config.get("seed", 0))
    fold_seed = seed * 100 + fold
    set_seed(fold_seed)

    base = TeacherPairDataset(
        processed,
        split_id=split_id,
        fold=fold,
        pool=str(config.get("pool", "M-716")),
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
        in {
            "t0",
            "t0_p0",
            "t0_p1",
            "t1",
            "t1_graph_only",
            "t1_local",
            "t1_mlp",
            "p2_readout",
            "t2",
            "t3_dg",
        }
        and bool(config["teacher"].get("use_neighbor", True))
    )
    target_max_tokens = (
        int(config["teacher"].get("target_max_tokens", 64))
        if bool(config["teacher"].get("target_branch", False))
        else 0
    )
    if similarity_enabled:
        fold_def = next(item for item in base.split["folds"] if int(item["fold"]) == fold)
        neighbors, weights, is_train, similarity_meta = build_fold_similarity(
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
        similarity_meta = {"enabled": False, "neighbor_source": neighbor_source}
        tensors = build_pair_tensors(
            features,
            drugs,
            target_max_tokens=target_max_tokens,
            target_modalities=active_modalities,
        )

    teacher_name = str(config["teacher"].get("name", "t0"))
    p2_cfg = config["teacher"].get("p2", {}) or {}
    local_value_control = (
        str(p2_cfg.get("value_control", "none")) if teacher_name == "p2_readout" else "none"
    )
    graph_bundle: dict[str, Any] | None = None
    graph_arrays: dict[str, Any] | None = None
    local_bundle: Any | None = None
    ppi_bundle: Any | None = None
    dynamic_bundle: Any | None = None
    dynamic_cfg: dict[str, Any] = {}
    if teacher_name in {"t1", "t1_graph_only"}:
        graph_bundle = build_t1_graph(
            processed,
            split_id=split_id,
            fold=fold,
            config=config["teacher"].get("graph", {}),
            split_dir=splits,
        )
        graph_arrays = graph_bundle["arrays"]
    if teacher_name in {"t1_local", "t1_mlp", "p2_readout"}:
        local_bundle = build_local_graphs(
            processed,
            features,
            drugs,
            config=config["teacher"].get("local_graph", {}),
            cache_dir=REPO_ROOT / paths["interim_dir"] / "teacher" / "local_graph",
        )
    ppi_cfg = config["teacher"].get("ppi", {}) or {}
    if teacher_name == "t2" and bool(ppi_cfg.get("enabled", False)):
        ppi_bundle = build_ppi_features(
            processed,
            features,
            drugs,
            config=ppi_cfg,
            cache_dir=REPO_ROOT / paths["interim_dir"] / "teacher" / "ppi_features",
            fold_key=f"{split_id}_fold{fold}",
        )
    netgp_cfg = (
        (config["teacher"].get("netgp", {}) or {})
        if teacher_name == "t3_dg"
        else (ppi_cfg.get("netgp", {}) or {})
    )
    netgp_bundle: Any | None = None
    if teacher_name in {"t2", "t3_dg"} and bool(netgp_cfg.get("enabled", False)):
        netgp_bundle = build_netgp_features(
            processed,
            features,
            drugs,
            config=netgp_cfg,
            cache_dir=REPO_ROOT / paths["interim_dir"] / "teacher" / "netgp_features",
        )
    if teacher_name == "t3_dg":
        dynamic_cfg = config["teacher"].get("dynamic_graph", {}) or {}
        dynamic_bundle = build_dynamic_graphs(
            processed,
            features,
            drugs,
            config=dynamic_cfg,
            netgp_features=netgp_bundle,
            netgp_config=netgp_cfg,
            cache_dir=REPO_ROOT / paths["interim_dir"] / "teacher" / "dynamic_graph",
        )

    train_cfg = dict(config["train"])
    train_cfg.update(config["teacher"].get("train", {}))
    if teacher_name == "t3_dg" and str(train_cfg.get("monitor", "")) == "val_scc":
        # T3 的主终点是动态图融合后的逐药 SCC；仍可用 CLI 显式覆盖。
        train_cfg["monitor"] = "val_dg_per_drug_scc"
    graph_cfg = config["teacher"].get("graph", {}) or {}
    if teacher_name in {"t1", "t1_graph_only"}:
        train_cfg.setdefault("graph_weight", float(graph_cfg.get("graph_weight", 0.0)))
        train_cfg.setdefault("graph_cls_weight", float(graph_cfg.get("graph_cls_weight", 0.0)))
    use_gin = bool(config["teacher"].get("use_gin", False))
    batch_size = int(train_cfg.get("batch_size", 512))
    rank_weight = float(train_cfg.get("rank_weight", 0.0))
    group_by_drug = bool(train_cfg.get("group_by_drug", False)) or rank_weight > 0.0
    train_indices: np.ndarray | None = None
    es_indices: np.ndarray | None = None
    if teacher_name == "p2_readout":
        # 按药物留出 early stopping：只用训练折内 10% 药物选 epoch，
        # 验证折药物完全留出，与 P0/P1 探针口径一致。
        frac = float(p2_cfg.get("es_holdout_fraction", 0.0))
        if frac > 0:
            train_rows = base.indices("train")
            drugs_train = base.drug_idx[train_rows]
            unique_drugs = np.unique(drugs_train)
            if unique_drugs.size >= 3:
                rng = np.random.default_rng(int(fold_seed) + 17)
                n_hold = max(1, int(round(frac * unique_drugs.size)))
                n_hold = min(n_hold, unique_drugs.size - 1)
                hold = rng.choice(unique_drugs, size=n_hold, replace=False)
                hold_mask = np.isin(drugs_train, hold)
                train_indices = train_rows[~hold_mask]
                es_indices = train_rows[hold_mask]
    train_loader = make_loader(
        base,
        tensors,
        drugs,
        split="train",
        batch_size=batch_size,
        shuffle=True,
        use_gin=use_gin,
        local_graphs=(local_bundle.arrays if local_bundle is not None else None),
        dynamic_graphs=(dynamic_bundle.arrays if dynamic_bundle is not None else None),
        ppi_features=ppi_bundle,
        netgp_features=netgp_bundle,
        seed=fold_seed,
        group_by_drug=group_by_drug,
        drugs_per_batch=int(train_cfg.get("drugs_per_batch", 8)),
        cells_per_drug=int(train_cfg.get("cells_per_drug", 64)),
        local_value_control=local_value_control,
        indices=train_indices,
    )
    val_loader = make_loader(
        base,
        tensors,
        drugs,
        split="val",
        batch_size=batch_size,
        shuffle=False,
        use_gin=use_gin,
        local_graphs=(local_bundle.arrays if local_bundle is not None else None),
        dynamic_graphs=(dynamic_bundle.arrays if dynamic_bundle is not None else None),
        ppi_features=ppi_bundle,
        netgp_features=netgp_bundle,
        local_value_control=local_value_control,
    )
    es_loader = (
        make_loader(
            base,
            tensors,
            drugs,
            split="train",
            batch_size=batch_size,
            shuffle=False,
            use_gin=use_gin,
            local_graphs=(local_bundle.arrays if local_bundle is not None else None),
            dynamic_graphs=(dynamic_bundle.arrays if dynamic_bundle is not None else None),
            ppi_features=ppi_bundle,
            netgp_features=netgp_bundle,
            local_value_control=local_value_control,
            indices=es_indices,
        )
        if es_indices is not None
        else None
    )
    test_loader = (
        make_loader(
            base,
            tensors,
            drugs,
            split="test",
            batch_size=batch_size,
            shuffle=False,
            use_gin=use_gin,
            local_graphs=(local_bundle.arrays if local_bundle is not None else None),
            dynamic_graphs=(dynamic_bundle.arrays if dynamic_bundle is not None else None),
            ppi_features=ppi_bundle,
            netgp_features=netgp_bundle,
            local_value_control=local_value_control,
        )
        if bool(train_cfg.get("eval_test", False))
        else None
    )

    model = _build_model(
        config,
        pathway_dim=int(features.ge.shape[1]),
        morgan_dim=int(drugs.morgan.shape[1]),
        n_target_genes=drugs.target_dim,
        n_graph_genes=(int(len(graph_arrays["gene_ids"])) if graph_arrays is not None else None),
        cell_in_dim=(
            int(graph_arrays["cell_features"].shape[1]) if graph_arrays is not None else None
        ),
        ppi_summary_dim=(ppi_bundle.summary_dim if ppi_bundle is not None else 0),
        ppi_rwr_dim=(ppi_bundle.rwr_dim if ppi_bundle is not None else 0),
        ppi_meta_dim=(
            ppi_bundle.meta_dim
            if ppi_bundle is not None and bool(ppi_cfg.get("use_meta", False))
            else (
                netgp_bundle.meta_dim
                if netgp_bundle is not None and bool(netgp_cfg.get("use_meta", True))
                else 0
            )
        ),
        netgp_top_k=(netgp_bundle.top_k if netgp_bundle is not None else 0),
        netgp_pathway_dim=(
            netgp_bundle.pathway_dim
            if netgp_bundle is not None and bool(netgp_cfg.get("use_pathway", False))
            else 0
        ),
        netgp_reliability_dim=(netgp_bundle.reliability_dim if netgp_bundle is not None else 0),
        dynamic_prior_dim=(
            int(dynamic_bundle.arrays["gene_prior"].shape[1]) if dynamic_bundle is not None else 0
        ),
        dynamic_max_hop=int(dynamic_cfg.get("max_hops", 2)) if dynamic_cfg else 2,
    )
    params = count_parameters(model)
    params_total = count_parameters(model, trainable_only=False)
    target = int(config["teacher"].get("params_target", 5_000_000))
    variant = str(config["teacher"].get("variant", config["teacher"]["name"]))
    print(
        json.dumps(
            {
                "variant": variant,
                "fold": fold,
                "split": split_id,
                "params": params,
                "params_total": params_total,
                "params_target": target,
                "train_pairs": int(len(train_loader.dataset)),
                "val_pairs": int(base.indices("val").size),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if params > target:
        raise ValueError(f"教师参数 {params:,} 超过目标 {target:,}")

    device = resolve_device(str(train_cfg.get("device", "auto")))
    model = model.to(device)
    if graph_arrays is not None:
        model.set_graph(graph_tensors(graph_arrays))  # type: ignore[attr-defined]
    if local_bundle is not None:
        model.set_local_graph(  # type: ignore[attr-defined]
            local_graph_tensors(local_bundle, device=device)
        )
    if teacher_name in {"t1", "t1_graph_only", "t1_local", "t1_mlp", "p2_readout", "t2", "t3_dg"}:
        init_from = config["teacher"].get("init_from")
        if not init_from:
            raise ValueError(f"{teacher_name} 需要 teacher.init_from 指向同折 P1 checkpoint")
        init_path = Path(str(init_from))
        if not init_path.is_absolute():
            init_path = REPO_ROOT / init_path
        if init_path.is_dir():
            init_path = init_path / f"fold{fold}" / "best.pt"
        checkpoint = torch.load(init_path, map_location=device, weights_only=False)
        state = checkpoint.get("model", checkpoint)
        model.load_p1_checkpoint(state)  # type: ignore[attr-defined]
        print(
            json.dumps({"init_from": str(init_path)}, ensure_ascii=False),
            flush=True,
        )
    fold_dir = run_dir / f"fold{fold}"
    result = fit_teacher(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_cfg,
        device=device,
        run_dir=fold_dir,
        base=base,
        fold=fold,
        es_loader=es_loader,
        es_base=base,
    )
    result["params"] = params
    result["params_total"] = params_total
    result["similarity"] = similarity_meta
    result["train_pairs"] = int(len(train_loader.dataset))
    result["val_pairs"] = int(base.indices("val").size)
    if test_loader is not None:
        test_metrics, test_frame = evaluate(model, test_loader, device=device, base=base)
        result["test"] = test_metrics
        test_frame.to_parquet(fold_dir / "test_predictions.parquet", index=False)
        (fold_dir / "test_metrics.json").write_text(
            json.dumps(test_metrics, ensure_ascii=False, indent=2, default=float),
            encoding="utf-8",
        )
    model_spec = {
        "model_class": str(config["teacher"]["name"]),
        "params_trainable": params,
        "params_total": params_total,
        "pathway_dim": int(features.ge.shape[1]),
        "morgan_dim": int(drugs.morgan.shape[1]),
        "n_target_genes": int(drugs.target_dim),
        "n_genes": int(features.gene_ge.shape[1]),
        "target_max_tokens": target_max_tokens,
        "teacher": config["teacher"],
        "graph": config["teacher"].get("graph", {}) if graph_arrays is not None else None,
        "graph_spec": graph_bundle["spec"] if graph_bundle is not None else None,
        "local_graph": (
            config["teacher"].get("local_graph", {}) if local_bundle is not None else None
        ),
        "local_graph_spec": local_bundle.spec if local_bundle is not None else None,
        "local_graph_hash": (local_bundle.spec.get("hash") if local_bundle is not None else None),
        "ppi": ppi_cfg if ppi_bundle is not None else None,
        "ppi_spec": ppi_bundle.spec if ppi_bundle is not None else None,
        "ppi_hash": (ppi_bundle.spec.get("hash") if ppi_bundle is not None else None),
        "netgp": netgp_cfg if netgp_bundle is not None else None,
        "netgp_spec": netgp_bundle.spec if netgp_bundle is not None else None,
        "netgp_hash": (netgp_bundle.spec.get("hash") if netgp_bundle is not None else None),
        "dynamic_graph": dynamic_cfg if dynamic_bundle is not None else None,
        "dynamic_graph_spec": dynamic_bundle.spec if dynamic_bundle is not None else None,
        "dynamic_graph_hash": (
            dynamic_bundle.spec.get("hash") if dynamic_bundle is not None else None
        ),
    }
    (fold_dir / "model_spec.json").write_text(
        json.dumps(model_spec, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return result


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def main(config: DictConfig) -> None:
    resolved = OmegaConf.to_container(config, resolve=True)
    assert isinstance(resolved, dict)
    seed = int(resolved.get("seed", 0))
    set_seed(seed)
    torch.set_float32_matmul_precision("high")

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output_dir / "resolved_config.yaml")

    split_id = _split_id(resolved)
    summary_path = REPO_ROOT / resolved["paths"]["splits_dir"] / f"{split_id}.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"split 文件不存在：{summary_path}")
    split_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    folds = _fold_list(resolved, len(split_payload["folds"]))

    results = []
    for fold in folds:
        print(json.dumps({"start_fold": fold, "split": split_id}), flush=True)
        results.append(_run_fold(resolved, fold=fold, split_id=split_id, run_dir=output_dir))

    variant = str(resolved["teacher"].get("variant", resolved["teacher"]["name"]))
    summary = {
        "variant": variant,
        "split": split_id,
        "seed": seed,
        "pool": resolved.get("pool", "M-716"),
        "folds": results,
        "mean_val": {
            key: float(np.nanmean([result["val"]["regression"][key] for result in results]))
            for key in ("r2", "pcc", "scc", "rmse")
        }
        | {
            key: float(np.nanmean([result["val"]["classification"][key] for result in results]))
            for key in ("auroc", "auprc", "ece")
        }
        | {
            "per_drug_scc": float(
                np.nanmean(
                    [
                        result["val"].get("per_drug", {}).get("scc_mean", float("nan"))
                        for result in results
                    ]
                )
            )
        }
        | {
            key: float(
                np.nanmean(
                    [
                        result["val"].get(metric, {}).get("scc_mean", float("nan"))
                        for result in results
                    ]
                )
            )
            for key, metric in (
                ("t2_per_drug_scc", "t2_per_drug"),
                ("t2_ctx_per_drug_scc", "t2_ctx_per_drug"),
                ("ctx_per_drug_scc", "ctx_per_drug"),
                ("dg_aux_per_drug_scc", "dg_aux_per_drug"),
            )
            if any(metric in result["val"] for result in results)
        },
    }
    if all("test" in result for result in results):
        summary["mean_test"] = (
            {
                key: float(np.nanmean([result["test"]["regression"][key] for result in results]))
                for key in ("r2", "pcc", "scc", "rmse")
            }
            | {
                key: float(
                    np.nanmean([result["test"]["classification"][key] for result in results])
                )
                for key in ("auroc", "auprc", "ece")
            }
            | {
                key: float(
                    np.nanmean(
                        [
                            result["test"].get(metric, {}).get("scc_mean", float("nan"))
                            for result in results
                        ]
                    )
                )
                for key, metric in (
                    ("per_drug_scc", "per_drug"),
                    ("t2_per_drug_scc", "t2_per_drug"),
                    ("t2_ctx_per_drug_scc", "t2_ctx_per_drug"),
                    ("ctx_per_drug_scc", "ctx_per_drug"),
                    ("dg_aux_per_drug_scc", "dg_aux_per_drug"),
                )
                if any(metric in result["test"] for result in results)
            }
        )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "summary": str(output_dir / "summary.json")}))


if __name__ == "__main__":
    main()
