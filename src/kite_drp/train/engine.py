"""教师训练循环：单折训练、验证、早停、指标落盘。"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from kite_drp.eval.metrics import evaluate_predictions, per_drug_metrics, regression_metrics
from kite_drp.models.teacher.common import TeacherBatch, TeacherOutput
from kite_drp.train.losses import pairwise_rank_loss


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def move_batch(batch: TeacherBatch, device: torch.device) -> TeacherBatch:
    for field, value in list(batch.__dict__.items()):
        if isinstance(value, torch.Tensor):
            setattr(batch, field, value.to(device, non_blocking=True))
    return batch


def _loss(
    model_output: TeacherOutput,
    batch: TeacherBatch,
    config: dict[str, Any],
    *,
    rank_weight: float = 0.0,
) -> torch.Tensor:
    delta = float(config.get("huber_delta", 1.0))
    regression = F.huber_loss(model_output.y_hat, batch.y, delta=delta, reduction="none")
    if batch.label_mask is not None:
        label_mask = batch.label_mask.to(regression.dtype)
        regression = (regression * label_mask).sum() / label_mask.sum().clamp_min(1.0)
    else:
        regression = regression.mean()
    mask = batch.cls_mask.to(model_output.logits.dtype)
    bce = F.binary_cross_entropy_with_logits(model_output.logits, batch.y_cls, reduction="none")
    classification = (bce * mask).sum() / mask.sum().clamp_min(1.0)
    weight = float(config.get("cls_weight", 0.5))
    loss = regression + weight * classification
    local_gate = model_output.aux.get("local_gate")
    graph_valid = (
        local_gate.float() > 0
        if local_gate is not None
        else torch.ones_like(batch.y, dtype=torch.bool)
    )
    graph_weight = float(config.get("graph_weight", 0.0))
    if graph_weight > 0 and "y_graph" in model_output.aux:
        graph_reg = F.huber_loss(
            model_output.aux["y_graph"], batch.y, delta=delta, reduction="none"
        )
        mask_reg = graph_valid
        if batch.label_mask is not None:
            mask_reg = mask_reg & batch.label_mask.to(torch.bool)
        mask_reg = mask_reg.to(graph_reg.dtype)
        graph_reg = (graph_reg * mask_reg).sum() / mask_reg.sum().clamp_min(1.0)
        loss = loss + graph_weight * graph_reg
        graph_cls_weight = float(config.get("graph_cls_weight", 0.0))
        if graph_cls_weight > 0 and "logits_graph" in model_output.aux:
            graph_bce = F.binary_cross_entropy_with_logits(
                model_output.aux["logits_graph"], batch.y_cls, reduction="none"
            )
            graph_mask = mask_reg * mask.to(graph_bce.dtype)
            graph_bce = (graph_bce * graph_mask).sum() / graph_mask.sum().clamp_min(1.0)
            loss = loss + graph_cls_weight * graph_bce
    tower_weight = float(config.get("tower_weight", 0.0))
    if tower_weight > 0 and "y_t2" in model_output.aux:
        tower_reg = F.huber_loss(model_output.aux["y_t2"], batch.y, delta=delta, reduction="none")
        tower_mask = (
            batch.label_mask.to(tower_reg.dtype)
            if batch.label_mask is not None
            else torch.ones_like(tower_reg)
        )
        tower_reg = (tower_reg * tower_mask).sum() / tower_mask.sum().clamp_min(1.0)
        loss = loss + tower_weight * tower_reg
        tower_cls_weight = float(config.get("tower_cls_weight", 0.0))
        if tower_cls_weight > 0 and "logits_t2" in model_output.aux:
            tower_bce = F.binary_cross_entropy_with_logits(
                model_output.aux["logits_t2"], batch.y_cls, reduction="none"
            )
            tower_cls_mask = tower_mask * mask.to(tower_bce.dtype)
            tower_bce = (tower_bce * tower_cls_mask).sum() / tower_cls_mask.sum().clamp_min(1.0)
            loss = loss + tower_cls_weight * tower_bce
    dg_weight = float(config.get("dg_weight", 0.0))
    if dg_weight > 0 and "y_dg_aux" in model_output.aux:
        dg_reg = F.huber_loss(model_output.aux["y_dg_aux"], batch.y, delta=delta, reduction="none")
        dg_mask = (
            batch.label_mask.to(dg_reg.dtype)
            if batch.label_mask is not None
            else torch.ones_like(dg_reg)
        )
        dg_reg = (dg_reg * dg_mask).sum() / dg_mask.sum().clamp_min(1.0)
        loss = loss + dg_weight * dg_reg
        dg_cls_weight = float(config.get("dg_cls_weight", 0.0))
        if dg_cls_weight > 0 and "logits_dg_aux" in model_output.aux:
            dg_bce = F.binary_cross_entropy_with_logits(
                model_output.aux["logits_dg_aux"], batch.y_cls, reduction="none"
            )
            dg_cls_mask = dg_mask * mask.to(dg_bce.dtype)
            dg_bce = (dg_bce * dg_cls_mask).sum() / dg_cls_mask.sum().clamp_min(1.0)
            loss = loss + dg_cls_weight * dg_bce
    dg_sparsity_weight = float(config.get("dg_sparsity_weight", 0.0))
    if dg_sparsity_weight > 0 and "dg_edge_residual" in model_output.aux:
        loss = loss + dg_sparsity_weight * model_output.aux["dg_edge_residual"].float()
    dg_center_weight = float(config.get("dg_center_weight", 0.0))
    if dg_center_weight > 0 and batch.drug_idx is not None and "dg_correction" in model_output.aux:
        correction = model_output.aux["dg_correction"].float()
        center_mask = (
            batch.label_mask.to(correction.dtype)
            if batch.label_mask is not None
            else torch.ones(correction.size(0), dtype=correction.dtype, device=correction.device)
        )
        n_drugs = int(batch.drug_idx.max().item()) + 1
        sums = torch.zeros(
            (n_drugs, correction.size(1)), dtype=correction.dtype, device=correction.device
        )
        sums = sums.index_add(0, batch.drug_idx, correction * center_mask.unsqueeze(-1))
        counts = torch.zeros(n_drugs, dtype=correction.dtype, device=correction.device)
        counts = counts.index_add(0, batch.drug_idx, center_mask)
        means = sums / counts.clamp_min(1.0).unsqueeze(-1)
        valid = counts > 0
        if bool(valid.any()):
            loss = loss + dg_center_weight * (means[valid] ** 2).mean()
    ctx_weight = float(config.get("ctx_weight", 0.0))
    if ctx_weight > 0 and "y_ctx" in model_output.aux:
        ctx_reg = F.huber_loss(model_output.aux["y_ctx"], batch.y, delta=delta, reduction="none")
        ctx_mask = (
            batch.label_mask.to(ctx_reg.dtype)
            if batch.label_mask is not None
            else torch.ones_like(ctx_reg)
        )
        ctx_reg = (ctx_reg * ctx_mask).sum() / ctx_mask.sum().clamp_min(1.0)
        loss = loss + ctx_weight * ctx_reg
        ctx_cls_weight = float(config.get("ctx_cls_weight", 0.0))
        if ctx_cls_weight > 0 and "logits_ctx" in model_output.aux:
            ctx_bce = F.binary_cross_entropy_with_logits(
                model_output.aux["logits_ctx"], batch.y_cls, reduction="none"
            )
            ctx_cls_mask = ctx_mask * mask.to(ctx_bce.dtype)
            ctx_bce = (ctx_bce * ctx_cls_mask).sum() / ctx_cls_mask.sum().clamp_min(1.0)
            loss = loss + ctx_cls_weight * ctx_bce
    if rank_weight > 0 and batch.drug_idx is not None:
        rank_mask = batch.label_mask if batch.label_mask is not None else None
        ranking = pairwise_rank_loss(
            model_output.y_hat.float(),
            batch.y.float(),
            batch.drug_idx,
            mask=rank_mask,
            temperature=float(config.get("rank_temperature", 1.0)),
            min_delta=float(config.get("rank_min_delta", 0.1)),
            max_pairs_per_group=int(config.get("rank_max_pairs", 1024)),
        )
        loss = loss + float(rank_weight) * ranking
    graph_rank_weight = float(config.get("graph_rank_weight", 0.0))
    if graph_rank_weight > 0 and batch.drug_idx is not None and "y_graph" in model_output.aux:
        rank_mask = graph_valid
        if batch.label_mask is not None:
            rank_mask = rank_mask & batch.label_mask.to(torch.bool)
        graph_ranking = pairwise_rank_loss(
            model_output.aux["y_graph"].float(),
            batch.y.float(),
            batch.drug_idx,
            mask=rank_mask,
            temperature=float(config.get("graph_rank_temperature", 1.0)),
            min_delta=float(config.get("graph_rank_min_delta", 0.1)),
            max_pairs_per_group=int(config.get("graph_rank_max_pairs", 1024)),
        )
        loss = loss + graph_rank_weight * graph_ranking
    center_weight = float(config.get("center_weight", 0.0))
    if center_weight > 0 and batch.drug_idx is not None and "local_delta" in model_output.aux:
        delta = model_output.aux["local_delta"].float()
        center_mask = graph_valid.to(delta.dtype)
        if batch.label_mask is not None:
            center_mask = center_mask * batch.label_mask.to(delta.dtype)
        n_drugs = int(batch.drug_idx.max().item()) + 1
        sums = torch.zeros(n_drugs, dtype=delta.dtype, device=delta.device)
        sums = sums.index_add_(0, batch.drug_idx, delta * center_mask)
        counts = torch.zeros(n_drugs, dtype=delta.dtype, device=delta.device)
        counts = counts.index_add_(0, batch.drug_idx, center_mask)
        means = sums / counts.clamp_min(1.0)
        valid_groups = counts > 0
        if bool(valid_groups.any()):
            loss = loss + center_weight * (means[valid_groups] ** 2).mean()
    return loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    base: Any = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    predictions = []
    graph_predictions: list[np.ndarray] = []
    p1_predictions: list[np.ndarray] = []
    t2_predictions: list[np.ndarray] = []
    t2_ctx_predictions: list[np.ndarray] = []
    ctx_predictions: list[np.ndarray] = []
    dg_aux_predictions: list[np.ndarray] = []
    dg_gate_values: list[np.ndarray] = []
    dg_edge_values: list[np.ndarray] = []
    context_gate_values: list[np.ndarray] = []
    alpha_values: list[np.ndarray] = []
    coverage_values: list[np.ndarray] = []
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        graph_y = output.aux.get("y_graph")
        if graph_y is not None:
            graph_predictions.append(graph_y.float().cpu().numpy())
        if "y_p1" in output.aux:
            p1_predictions.append(output.aux["y_p1"].float().cpu().numpy())
        if "y_t2" in output.aux:
            t2_predictions.append(output.aux["y_t2"].float().cpu().numpy())
        if "y_t2_ctx" in output.aux:
            t2_ctx_predictions.append(output.aux["y_t2_ctx"].float().cpu().numpy())
        if "y_ctx" in output.aux:
            ctx_predictions.append(output.aux["y_ctx"].float().cpu().numpy())
        if "y_dg_aux" in output.aux:
            dg_aux_predictions.append(output.aux["y_dg_aux"].float().cpu().numpy())
        dg_gate = output.aux.get("dg_gate")
        if isinstance(dg_gate, torch.Tensor):
            dg_gate_values.append(dg_gate.detach().float().cpu().numpy().reshape(-1))
        dg_edge = output.aux.get("dg_edge_residual")
        if isinstance(dg_edge, torch.Tensor):
            dg_edge_values.append(
                np.full(len(batch.y), float(dg_edge.detach().cpu()), dtype=np.float32)
            )
        gate = output.aux.get("context_gate")
        if isinstance(gate, torch.Tensor):
            context_gate_values.append(gate.detach().float().cpu().numpy().reshape(-1))
        alpha = output.aux.get("t2_alpha")
        if alpha is not None:
            if isinstance(alpha, torch.Tensor):
                alpha_values.append(alpha.detach().float().cpu().numpy().reshape(-1))
            else:
                alpha_values.append(np.full(len(batch.y), float(alpha), dtype=np.float32))
        coverage = output.aux.get("ppi_coverage")
        if coverage is not None:
            coverage_values.append(coverage.detach().cpu().numpy().astype(bool))
        predictions.append(
            pd.DataFrame(
                {
                    "row_index": batch.row_index.cpu().numpy(),
                    "y_true": batch.y.cpu().numpy(),
                    "y_pred": output.y_hat.float().cpu().numpy(),
                    "y_cls": batch.y_cls.cpu().numpy(),
                    "y_prob": torch.sigmoid(output.logits.float()).cpu().numpy(),
                    "cls_mask": batch.cls_mask.cpu().numpy().astype(bool),
                    "label_mask": (
                        batch.label_mask.cpu().numpy().astype(bool)
                        if batch.label_mask is not None
                        else np.ones(len(batch.y), dtype=bool)
                    ),
                }
            )
        )
    frame = pd.concat(predictions, ignore_index=True)
    if p1_predictions:
        frame["y_p1_pred"] = np.concatenate(p1_predictions)
    if t2_predictions:
        frame["y_t2_pred"] = np.concatenate(t2_predictions)
    if t2_ctx_predictions:
        frame["y_t2_ctx_pred"] = np.concatenate(t2_ctx_predictions)
    if ctx_predictions:
        frame["y_ctx_pred"] = np.concatenate(ctx_predictions)
    if dg_aux_predictions:
        frame["y_dg_aux_pred"] = np.concatenate(dg_aux_predictions)
    if dg_gate_values:
        frame["dg_gate"] = np.concatenate(dg_gate_values)
    if dg_edge_values:
        frame["dg_edge_residual"] = np.concatenate(dg_edge_values)
    if context_gate_values:
        frame["context_gate"] = np.concatenate(context_gate_values)
    if alpha_values:
        frame["t2_alpha"] = np.concatenate(alpha_values)
    if coverage_values:
        frame["ppi_coverage"] = np.concatenate(coverage_values)
    if base is not None:
        rows = frame["row_index"].to_numpy()
        frame["cell_line_uid"] = base.pairs.iloc[rows]["cell_line_uid"].to_numpy()
        frame["compound_uid"] = base.pairs.iloc[rows]["compound_uid"].to_numpy()
    metrics = evaluate_predictions(frame)
    mask = frame["label_mask"].to_numpy(dtype=bool)
    if graph_predictions:
        graph_pred = np.concatenate(graph_predictions)
        frame["y_graph_pred"] = graph_pred
        metrics["graph_regression"] = regression_metrics(
            frame["y_true"].to_numpy()[mask],
            graph_pred[mask],
        )
    for column, key in (
        ("y_p1_pred", "p1"),
        ("y_t2_pred", "t2"),
        ("y_t2_ctx_pred", "t2_ctx"),
        ("y_ctx_pred", "ctx"),
        ("y_dg_aux_pred", "dg_aux"),
    ):
        if column not in frame.columns:
            continue
        metrics[f"{key}_regression"] = regression_metrics(
            frame["y_true"].to_numpy()[mask],
            frame[column].to_numpy()[mask],
        )
        metrics[f"{key}_per_drug"] = per_drug_metrics(frame.assign(y_pred=frame[column]))
    return metrics, frame


def _warmup_cosine(step: int, *, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(total - warmup, 1))
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters(), strict=False):
            ema_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)
        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers(), strict=False):
            ema_buffer.copy_(buffer)


def fit_teacher(
    model: nn.Module,
    *,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    run_dir: str | Path,
    base: Any = None,
    fold: int = 0,
    es_loader: DataLoader | None = None,
    es_base: Any = None,
) -> dict[str, Any]:
    """训练一个 fold，返回 history 与 best 指标。"""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(config.get("epochs", 80))
    patience = int(config.get("patience", 10))
    monitor = str(config.get("monitor", "val_scc"))
    monitor_mode = str(config.get("monitor_mode", "max"))
    grad_clip = float(config.get("grad_clip", 1.0))
    amp_enabled = bool(config.get("amp", True)) and device.type == "cuda"

    lr = float(config.get("lr", 5e-4))
    weight_decay = float(config.get("weight_decay", 1e-4))
    backbone_params = [
        parameter for name, parameter in model.named_parameters() if name.startswith("backbone.")
    ]
    other_params = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.")
    ]
    p1_lr_mult = float(config.get("p1_lr_mult", 1.0))
    if backbone_params and p1_lr_mult != 1.0:
        # T1：P1 预训练权重用小学习率，图分支用主学习率，避免把 P1 推离最优点。
        optimizer = torch.optim.AdamW(
            [
                {"params": other_params, "lr": lr, "weight_decay": weight_decay},
                {
                    "params": backbone_params,
                    "lr": lr * p1_lr_mult,
                    "weight_decay": weight_decay,
                },
            ]
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    freeze_epochs = max(int(config.get("freeze_p1_epochs", 0)), 0)
    if freeze_epochs > 0 and backbone_params:
        for parameter in backbone_params:
            parameter.requires_grad_(False)
    total_steps = max(int(config.get("warmup_steps", 200)), 0) + epochs * len(train_loader)
    warmup = int(config.get("warmup_steps", 200))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _warmup_cosine(step, warmup=warmup, total=total_steps),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    ema_decay = float(config.get("ema_decay", 0.0))
    ema_model = copy.deepcopy(model) if ema_decay > 0 else None
    if ema_model is not None:
        ema_model.eval()
    base_rank_weight = float(config.get("rank_weight", 0.0))
    rank_warmup_epochs = max(int(config.get("rank_warmup_epochs", 0)), 0)
    min_epochs = max(int(config.get("min_epochs", 0)), 0)

    history: list[dict[str, Any]] = []
    best_value = -math.inf if monitor_mode == "max" else math.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    step = 0
    started = time.time()

    for epoch in range(epochs):
        if freeze_epochs > 0 and epoch == freeze_epochs and backbone_params:
            for parameter in backbone_params:
                parameter.requires_grad_(True)
        model.train()
        if ema_model is not None:
            ema_model.eval()
        epoch_loss = 0.0
        rank_weight = base_rank_weight
        if rank_warmup_epochs > 0:
            rank_weight *= min(1.0, float(epoch + 1) / float(rank_warmup_epochs))
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                output = model(batch)
                loss = _loss(output, batch, config, rank_weight=rank_weight)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # AMP 溢出时 scaler 会跳过 optimizer.step；此时不应推进 scheduler，
            # 否则会出现 “lr_scheduler.step() before optimizer.step()” 警告。
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            if ema_model is not None:
                _update_ema(ema_model, model, ema_decay)
            epoch_loss += float(loss.detach().cpu())
            step += 1

        eval_model = ema_model if ema_model is not None else model
        val_metrics, _ = evaluate(eval_model, val_loader, device=device, base=base)
        es_metrics: dict[str, Any] | None = None
        if es_loader is not None:
            es_metrics, _ = evaluate(
                eval_model, es_loader, device=device, base=es_base if es_base is not None else base
            )
        gates = {
            name: float(torch.tanh(getattr(eval_model, name)).detach())
            for name in (
                "gene_gate",
                "cell_gate",
                "drug_gate",
                "graph_pred_gate",
                "alpha",
                "context_scale",
                "ctx_gate",
                "netgp_gate",
            )
            if hasattr(eval_model, name)
        }
        graph_alpha = getattr(eval_model, "graph_alpha", None)
        if graph_alpha is not None:
            gates["graph_alpha"] = float(torch.tanh(graph_alpha).detach())
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(len(train_loader), 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "rank_weight": rank_weight,
            "gates": gates,
            "val": val_metrics,
        }
        if es_metrics is not None:
            record["es"] = es_metrics
        history.append(record)
        select_metrics = es_metrics if es_metrics is not None else val_metrics
        value = _monitor_value(select_metrics, monitor)
        if not math.isfinite(value):
            value = -math.inf if monitor_mode == "max" else math.inf
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": round(record["train_loss"], 5),
                    "rank_weight": round(rank_weight, 4),
                    "val_r2": round(val_metrics["regression"]["r2"], 4),
                    "val_scc": round(val_metrics["regression"]["scc"], 4),
                    "val_t2_scc": round(
                        val_metrics.get("t2_per_drug", {}).get("scc_mean", float("nan")),
                        4,
                    ),
                    "val_t2_ctx_scc": round(
                        val_metrics.get("t2_ctx_per_drug", {}).get("scc_mean", float("nan")),
                        4,
                    ),
                    "val_ctx_scc": round(
                        val_metrics.get("ctx_per_drug", {}).get("scc_mean", float("nan")),
                        4,
                    ),
                    "val_dg_per_drug_scc": round(
                        val_metrics.get("per_drug", {}).get("scc_mean", float("nan")),
                        4,
                    ),
                    "es_per_drug_scc": round(
                        (es_metrics or {}).get("per_drug", {}).get("scc_mean", float("nan")),
                        4,
                    ),
                    "val_dg_aux_scc": round(
                        val_metrics.get("dg_aux_per_drug", {}).get("scc_mean", float("nan")),
                        4,
                    ),
                    "val_graph_scc": round(
                        val_metrics.get("graph_regression", {}).get("scc", float("nan")),
                        4,
                    ),
                    "val_auroc": round(val_metrics["classification"]["auroc"], 4),
                    "gates": {key: round(value, 4) for key, value in gates.items()},
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        improved = (
            (value > best_value + 1e-6) if monitor_mode == "max" else (value < best_value - 1e-6)
        )
        if improved:
            best_value = value
            best_epoch = epoch
            stale = 0
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in eval_model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience and (epoch + 1) >= min_epochs:
                print(json.dumps({"early_stop": epoch, "best_epoch": best_epoch}))
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics, final_frame = evaluate(model, val_loader, device=device, base=base)
    result = {
        "fold": fold,
        "monitor": monitor,
        "best_value": best_value,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "elapsed_sec": time.time() - started,
        "val": final_metrics,
        "history": history,
        "ema_decay": ema_decay,
        "rank_weight": base_rank_weight,
        "p1_lr_mult": p1_lr_mult,
        "freeze_p1_epochs": freeze_epochs,
    }
    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    final_frame.to_parquet(run_dir / "val_predictions.parquet", index=False)
    torch.save(
        {"model": model.state_dict(), "config": config, "fold": fold},
        run_dir / "best.pt",
    )
    return result


def _monitor_value(metrics: dict[str, Any], monitor: str) -> float:
    if monitor == "val_scc":
        return float(metrics["regression"]["scc"])
    if monitor == "val_r2":
        return float(metrics["regression"]["r2"])
    if monitor == "val_auroc":
        return float(metrics["classification"]["auroc"])
    if monitor == "val_pcc":
        return float(metrics["regression"]["pcc"])
    if monitor == "val_per_drug_scc":
        return float(metrics.get("per_drug", {}).get("scc_mean", float("nan")))
    if monitor == "val_t2_per_drug_scc":
        return float(metrics.get("t2_per_drug", {}).get("scc_mean", float("nan")))
    if monitor == "val_t2_ctx_per_drug_scc":
        return float(metrics.get("t2_ctx_per_drug", {}).get("scc_mean", float("nan")))
    if monitor == "val_ctx_per_drug_scc":
        return float(metrics.get("ctx_per_drug", {}).get("scc_mean", float("nan")))
    if monitor == "val_dg_per_drug_scc":
        return float(metrics.get("per_drug", {}).get("scc_mean", float("nan")))
    if monitor == "val_dg_aux_per_drug_scc":
        return float(metrics.get("dg_aux_per_drug", {}).get("scc_mean", float("nan")))
    raise KeyError(f"未知 monitor：{monitor}")


__all__ = ["evaluate", "fit_teacher", "move_batch", "resolve_device", "set_seed"]
