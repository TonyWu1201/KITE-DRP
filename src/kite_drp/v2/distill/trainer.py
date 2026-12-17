"""Stage 4 fold trainer, prediction helpers, calibration and deployable checkpoints."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from kite_drp.v2.distill.calibration import split_conformal_scale
from kite_drp.v2.distill.data import (
    BlockInputs,
    apply_block_dropout,
    sample_modality_dropout,
)
from kite_drp.v2.distill.losses import (
    DistillLossConfig,
    PKDTargets,
    compute_pkd_losses,
)
from kite_drp.v2.metrics import evaluate_predictions
from kite_drp.v2.models.student import StudentConfig, StudentNet, count_parameters
from kite_drp.v2.teachers import resolve_device


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 80
    batch_size: int = 64
    patience: int = 16
    eval_every: int = 2
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    warmup_epochs: int = 5
    ramp_epochs: int = 10
    modality_dropout: bool = False
    modality_dropout_probs: tuple[float, ...] = (0.08, 0.08, 0.03, 0.08, 0.30)
    allow_all_missing: float = 0.03
    calibration_coverage: float = 0.9
    seed: int = 42
    device: str = "auto"
    suppress_kd: bool = False

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1 or self.eval_every < 1:
            raise ValueError("epochs, batch_size, patience and eval_every must be positive")
        if self.lr <= 0 or self.weight_decay < 0 or self.grad_clip <= 0:
            raise ValueError("Invalid optimizer hyperparameters")
        if self.warmup_epochs < 0 or self.ramp_epochs < 1:
            raise ValueError("Invalid warmup/ramp schedule")


@dataclass
class TrainResult:
    model: StudentNet
    best_epoch: int
    best_cal_score: float
    calibration_scale: float
    history: list[dict[str, float]] = field(default_factory=list)
    parameter_count: int = 0
    student_config: StudentConfig | None = None
    device: str = "cpu"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_tensors_for_batch(
    indices: np.ndarray,
    blocks: BlockInputs,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    x = torch.as_tensor(blocks.x[indices], dtype=torch.float32, device=device)
    avail = torch.as_tensor(blocks.avail[indices], dtype=torch.float32, device=device)
    miss = torch.as_tensor(blocks.miss_rate[indices], dtype=torch.float32, device=device)
    return x, avail, miss


def _teacher_tensor(value: np.ndarray | None, device: torch.device) -> Tensor | None:
    if value is None:
        return None
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _make_targets(
    batch_positions: np.ndarray,
    global_indices: np.ndarray,
    fit_targets: dict[str, np.ndarray] | None,
    y_tensor: Tensor,
    obs_tensor: Tensor,
    drug_mean_tensor: Tensor,
    drug_std_tensor: Tensor,
    gene_groups_tensor: Tensor | None,
    device: torch.device,
    aligned_latent: Tensor | None,
) -> PKDTargets:
    teacher_mu = teacher_std = teacher_lat = hallmark = crispr = crispr_mask = None
    if fit_targets is not None:
        teacher_mu = _teacher_tensor(fit_targets["teacher_mu"][batch_positions], device)
        teacher_std = _teacher_tensor(fit_targets["teacher_std"][batch_positions], device)
        teacher_lat = _teacher_tensor(fit_targets["teacher_latent"][batch_positions], device)
        if "hallmark" in fit_targets:
            hallmark = _teacher_tensor(fit_targets["hallmark"][batch_positions], device)
        if "crispr" in fit_targets:
            crispr = _teacher_tensor(fit_targets["crispr"][batch_positions], device)
        if "crispr_mask" in fit_targets:
            crispr_mask = torch.as_tensor(
                fit_targets["crispr_mask"][batch_positions], dtype=torch.bool, device=device
            )
    return PKDTargets(
        y_true=y_tensor[global_indices],
        obs_mask=obs_tensor[global_indices],
        teacher_mu=teacher_mu,
        teacher_std=teacher_std,
        teacher_latent=teacher_lat,
        aligned_student_latent=aligned_latent,
        drug_mean=drug_mean_tensor,
        drug_std=drug_std_tensor,
        hallmark=hallmark,
        crispr=crispr,
        crispr_mask=crispr_mask,
        gene_groups=gene_groups_tensor,
    )


def _score_calibration(
    mu: np.ndarray,
    cal_idx: np.ndarray,
    y_matrix: np.ndarray,
    obs_mask: np.ndarray,
    drug_ref_mean: np.ndarray,
) -> float:
    rows = []
    for local_i, global_i in enumerate(cal_idx.tolist()):
        obs_drugs = np.flatnonzero(obs_mask[global_i])
        for drug in obs_drugs.tolist():
            rows.append(
                {
                    "cell_line_uid": f"C{global_i}",
                    "compound_uid": f"D{drug}",
                    "y_true": float(y_matrix[global_i, drug]),
                    "y_pred": float(mu[local_i, drug]),
                }
            )
    if not rows:
        return -float("inf")
    frame = pd.DataFrame(rows)
    n_cells = max(1, len(cal_idx))
    n_drugs = y_matrix.shape[1]
    metrics = evaluate_predictions(
        frame,
        drug_ref_mean={f"D{i}": float(v) for i, v in enumerate(drug_ref_mean.tolist())},
        min_cells_per_drug=min(10, max(2, n_cells // 2)),
        min_drugs_per_cell=min(10, max(2, n_drugs // 2)),
    )
    scc = metrics["per_drug_scc"]
    ndcg = metrics["centered_ndcg5"]
    score = (scc if math.isfinite(scc) else 0.0) + 0.35 * (ndcg if math.isfinite(ndcg) else 0.0)
    return float(score)


@torch.no_grad()
def predict_student(
    model: StudentNet,
    blocks: BlockInputs,
    indices: np.ndarray,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
    drop_mask: np.ndarray | None = None,
    new_drug_features: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Batched inference on selected rows; returns raw (uncalibrated) sigma."""
    dev = resolve_device(device)
    if drop_mask is not None and np.asarray(drop_mask).shape != (len(indices), blocks.n_blocks):
        raise ValueError("drop_mask must have shape (len(indices), n_blocks)")
    model.eval()
    model.to(dev)
    outputs: dict[str, list[np.ndarray]] = {}
    nd_tensor = (
        torch.as_tensor(new_drug_features, dtype=torch.float32, device=dev)
        if new_drug_features is not None
        else None
    )
    for start in range(0, len(indices), batch_size):
        idx = np.asarray(indices[start : start + batch_size], dtype=np.int64)
        x_np, avail_np, miss_np = blocks.x[idx], blocks.avail[idx], blocks.miss_rate[idx]
        if drop_mask is not None:
            x_np, avail_np, miss_np = apply_block_dropout(
                x_np, avail_np, miss_np, blocks, np.asarray(drop_mask)[start : start + len(idx)]
            )
        out = model(
            torch.as_tensor(x_np, dtype=torch.float32, device=dev),
            torch.as_tensor(avail_np, dtype=torch.float32, device=dev),
            torch.as_tensor(miss_np, dtype=torch.float32, device=dev),
            new_drug_features=nd_tensor,
        )
        for key, value in out.items():
            if isinstance(value, torch.Tensor) and key not in {
                "selector_logits",
                "selector_weights",
            }:
                outputs.setdefault(key, []).append(value.detach().cpu().numpy().astype(np.float32))
    return {key: np.concatenate(values, axis=0) for key, values in outputs.items()}


def train_student_fold(
    *,
    student_config: StudentConfig,
    blocks: BlockInputs,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    y_matrix: np.ndarray,
    obs_mask: np.ndarray,
    drug_ref_mean: np.ndarray,
    drug_ref_std: np.ndarray,
    fit_targets: dict[str, np.ndarray] | None,
    loss_config: DistillLossConfig,
    train_config: TrainConfig,
    init_teacher_lookup: np.ndarray | None = None,
    rna_gate: nn.Module | None = None,
    gene_groups: np.ndarray | None = None,
) -> TrainResult:
    """Fit one student on outer-train fit_idx, early-stop/calibrate on cal_idx only.

    The caller must guarantee fit_idx and cal_idx are disjoint subsets of the outer training
    fold. ``fit_targets`` arrays must be ordered exactly like ``fit_idx``; outer val/test
    labels and teacher predictions are never accepted by this function.
    """
    if (
        train_config.modality_dropout
        and len(train_config.modality_dropout_probs) != blocks.n_blocks
    ):
        raise ValueError("modality_dropout_probs length must match block count")
    device = resolve_device(train_config.device)
    _set_seed(train_config.seed)
    np_rng = np.random.default_rng(train_config.seed + 17)

    model = StudentNet(student_config, rna_gate=rna_gate)
    with torch.no_grad():
        # Fold-safe drug-mean baseline: an unsupervised train statistic, not privileged info.
        model.drug_bias.copy_(torch.as_tensor(drug_ref_mean, dtype=torch.float32))
    if init_teacher_lookup is not None:
        model.init_drug_bank_from_teacher(torch.as_tensor(init_teacher_lookup))
    model.to(device)
    param_count = count_parameters(model)

    y_tensor = torch.as_tensor(np.nan_to_num(y_matrix, nan=0.0), dtype=torch.float32, device=device)
    obs_tensor = torch.as_tensor(obs_mask.astype(bool), dtype=torch.bool, device=device)
    drug_mean_tensor = torch.as_tensor(drug_ref_mean, dtype=torch.float32, device=device)
    drug_std_tensor = torch.as_tensor(
        np.maximum(drug_ref_std, 1e-6), dtype=torch.float32, device=device
    )
    gene_groups_tensor = (
        torch.as_tensor(gene_groups, dtype=torch.long, device=device)
        if gene_groups is not None
        else None
    )

    teacher_latent_dim = (
        int(fit_targets["teacher_latent"].shape[1])
        if fit_targets is not None and "teacher_latent" in fit_targets
        else 0
    )
    align_proj = (
        nn.Linear(student_config.hidden_dim, teacher_latent_dim).to(device)
        if teacher_latent_dim > 0 and not train_config.suppress_kd
        else None
    )
    parameters = list(model.parameters())
    if align_proj is not None:
        parameters += list(align_proj.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=train_config.lr, weight_decay=train_config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_config.epochs)
    )

    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    cal_idx = np.asarray(cal_idx, dtype=np.int64)
    if len(set(fit_idx.tolist()) & set(cal_idx.tolist())):
        raise ValueError("fit_idx and cal_idx must be disjoint")
    best_score = -float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_align_state = (
        {k: v.detach().cpu().clone() for k, v in align_proj.state_dict().items()}
        if align_proj is not None
        else None
    )
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, train_config.epochs + 1):
        model.train()
        if align_proj is not None:
            align_proj.train()
        perm = np_rng.permutation(len(fit_idx))
        accum: dict[str, float] = {}
        n_batches = 0
        for start in range(0, len(perm), train_config.batch_size):
            pos = perm[start : start + train_config.batch_size]
            global_batch = fit_idx[pos]
            x_np, avail_np, miss_np = (
                blocks.x[global_batch],
                blocks.avail[global_batch],
                blocks.miss_rate[global_batch],
            )
            if train_config.modality_dropout:
                drop = sample_modality_dropout(
                    len(global_batch),
                    blocks.n_blocks,
                    train_config.modality_dropout_probs,
                    rng=np_rng,
                    allow_all_missing=train_config.allow_all_missing,
                )
                x_np, avail_np, miss_np = apply_block_dropout(x_np, avail_np, miss_np, blocks, drop)
            x_b = torch.as_tensor(x_np, dtype=torch.float32, device=device)
            avail_b = torch.as_tensor(avail_np, dtype=torch.float32, device=device)
            miss_b = torch.as_tensor(miss_np, dtype=torch.float32, device=device)

            outputs = model(x_b, avail_b, miss_b)
            aligned = align_proj(outputs["cell_latent"]) if align_proj is not None else None
            targets = _make_targets(
                pos,
                global_batch,
                fit_targets if not train_config.suppress_kd else None,
                y_tensor,
                obs_tensor,
                drug_mean_tensor,
                drug_std_tensor,
                gene_groups_tensor,
                device,
                aligned,
            )
            ramp = 0.0
            if epoch > train_config.warmup_epochs:
                ramp = min(
                    1.0,
                    float(epoch - train_config.warmup_epochs)
                    / float(max(1, train_config.ramp_epochs)),
                )
            components = compute_pkd_losses(
                outputs,
                targets,
                loss_config,
                ramp=ramp,
                suppress_kd=train_config.suppress_kd,
            )
            loss = components["total"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in parameters if p.grad is not None],
                train_config.grad_clip,
                error_if_nonfinite=True,
            )
            optimizer.step()
            for key, value in components.items():
                accum[key] = accum.get(key, 0.0) + float(value.detach().cpu())
            n_batches += 1
        scheduler.step()

        if epoch % train_config.eval_every == 0 or epoch == train_config.epochs:
            cal_pred = predict_student(model, blocks, cal_idx, device=device)
            score = _score_calibration(
                cal_pred["mu"],
                cal_idx,
                y_tensor.detach().cpu().numpy(),
                obs_mask.astype(bool),
                drug_ref_mean,
            )
            history_row = {
                "epoch": float(epoch),
                "cal_score": float(score),
                **{f"train_{k}": v / max(1, n_batches) for k, v in accum.items()},
            }
            history.append(history_row)
            if score > best_score + 1e-7:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if align_proj is not None:
                    best_align_state = {
                        k: v.detach().cpu().clone() for k, v in align_proj.state_dict().items()
                    }
                no_improve = 0
            else:
                no_improve += train_config.eval_every
                if no_improve >= train_config.patience:
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if align_proj is not None and best_align_state is not None:
        align_proj.load_state_dict({k: v.to(device) for k, v in best_align_state.items()})
    model.eval()
    cal_pred = predict_student(model, blocks, cal_idx, device=device)
    obs_cal = obs_mask[cal_idx]
    calibration_scale = split_conformal_scale(
        y_matrix[cal_idx],
        cal_pred["mu"],
        cal_pred["sigma"],
        mask=obs_cal,
        coverage=train_config.calibration_coverage,
    )
    return TrainResult(
        model=model,
        best_epoch=best_epoch if best_epoch > 0 else train_config.epochs,
        best_cal_score=float(best_score if math.isfinite(best_score) else 0.0),
        calibration_scale=float(calibration_scale),
        history=history,
        parameter_count=param_count,
        student_config=student_config,
        device=str(device),
    )


def save_student_checkpoint(
    path: str | Path,
    model: StudentNet,
    *,
    student_config: StudentConfig,
    calibration_scale: float,
    train_config: TrainConfig | None = None,
    loss_config: DistillLossConfig | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save only deployable student weights (training-only alignment/selector excluded)."""
    if model.rna_gate is not None:
        raise ValueError("Compact checkpoints must not include a training-only gene selector")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "student_config": asdict(student_config),
        "calibration_scale": float(calibration_scale),
        "train_config": asdict(train_config) if train_config is not None else None,
        "loss_config": asdict(loss_config) if loss_config is not None else None,
        "extra": extra or {},
    }
    with NamedTemporaryFile(
        dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def load_student_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[StudentNet, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    raw_cfg = dict(payload["student_config"])
    if raw_cfg.get("expected_blocks") is not None:
        raw_cfg["expected_blocks"] = tuple(raw_cfg["expected_blocks"])
    config = StudentConfig(**raw_cfg)
    model = StudentNet(config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(resolve_device(device))
    model.eval()
    return model, payload


def clone_train_config(config: TrainConfig, **overrides: Any) -> TrainConfig:
    data = asdict(config)
    data.update(overrides)
    return TrainConfig(**data)
