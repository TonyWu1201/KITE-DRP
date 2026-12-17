"""Four-layer OOF-PKD loss functions (supervised, response, ranking, relational, bio)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class DistillLossConfig:
    """Weights and numerical constants for Stage 4 distillation."""

    huber_delta: float = 0.1
    nll_weight: float = 0.05
    nll_detach_mu: float = 0.5
    response_weight: float = 1.0
    rank_weight: float = 0.20
    rep_weight: float = 0.05
    rel_weight: float = 0.05
    bio_weight: float = 0.05
    diversity_weight: float = 0.01
    rank_temperature: float = 0.5
    teacher_std_floor: float = 0.02
    teacher_var_weight: bool = True
    per_cell_rank_weight: float = 1.0
    per_drug_rank_weight: float = 0.5
    bio_pathway_weight: float = 0.5
    bio_crispr_weight: float = 0.5

    def __post_init__(self) -> None:
        for name in (
            "response_weight",
            "rank_weight",
            "rep_weight",
            "rel_weight",
            "bio_weight",
            "diversity_weight",
            "rank_temperature",
            "teacher_std_floor",
            "per_cell_rank_weight",
            "per_drug_rank_weight",
            "bio_pathway_weight",
            "bio_crispr_weight",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.rank_temperature <= 0 or self.teacher_std_floor <= 0:
            raise ValueError("rank_temperature and teacher_std_floor must be positive")


@dataclass(frozen=True)
class PKDTargets:
    """All training-only targets for one outer fold (already sliced to the batch)."""

    y_true: Tensor
    obs_mask: Tensor
    teacher_mu: Tensor | None = None
    teacher_std: Tensor | None = None
    teacher_latent: Tensor | None = None
    aligned_student_latent: Tensor | None = None
    drug_mean: Tensor | None = None
    drug_std: Tensor | None = None
    hallmark: Tensor | None = None
    hallmark_mask: Tensor | None = None
    crispr: Tensor | None = None
    crispr_mask: Tensor | None = None
    gene_groups: Tensor | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _mean_masked(values: Tensor, mask: Tensor) -> Tensor:
    if mask.numel() == 0:
        return values.sum() * 0.0
    return values.masked_fill(~mask, 0.0).sum() / mask.sum().clamp_min(1)


def masked_huber(pred: Tensor, target: Tensor, mask: Tensor | None, delta: float) -> Tensor:
    if mask is None:
        mask = torch.ones_like(pred, dtype=torch.bool)
    mask = mask.bool() & torch.isfinite(target)
    residual = (pred - target).masked_fill(~mask, 0.0)
    loss = F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=delta)
    return _mean_masked(loss, mask)


def supervised_loss(
    mu: Tensor,
    sigma: Tensor,
    y_true: Tensor,
    obs_mask: Tensor,
    config: DistillLossConfig,
) -> Tensor:
    """Supervised Huber plus damped heteroscedastic Gaussian NLL."""
    mask = obs_mask.bool() & torch.isfinite(y_true)
    huber = masked_huber(mu, y_true, mask, config.huber_delta)
    mean_for_nll = (1.0 - config.nll_detach_mu) * mu + config.nll_detach_mu * mu.detach()
    residual = (mean_for_nll - y_true).masked_fill(~mask, 0.0)
    var = sigma.clamp_min(1e-4).square()
    nll_el = 0.5 * (torch.log(var) + residual.square() / var)
    nll = _mean_masked(nll_el, mask)
    return huber + config.nll_weight * nll


def response_distillation_loss(
    student_mu: Tensor,
    teacher_mu: Tensor,
    teacher_std: Tensor,
    config: DistillLossConfig,
    pair_mask: Tensor | None = None,
) -> Tensor:
    """Dense OOF response distillation weighted by inverse teacher variance."""
    mask = torch.ones_like(student_mu, dtype=torch.bool) if pair_mask is None else pair_mask.bool()
    mask = mask & torch.isfinite(teacher_mu)
    residual = (student_mu - teacher_mu).masked_fill(~mask, 0.0)
    elementwise = F.huber_loss(
        residual, torch.zeros_like(residual), reduction="none", delta=config.huber_delta
    )
    if config.teacher_var_weight:
        safe_std = teacher_std.clamp_min(config.teacher_std_floor)
        weights = 1.0 / safe_std.square()
        weights = weights.masked_fill(~mask, 0.0)
        total_weight = weights.sum()
        if float(total_weight.detach()) <= 1e-8:
            return student_mu.sum() * 0.0
        return (elementwise * weights).sum() / total_weight
    return _mean_masked(elementwise, mask)


def _centered_standardized(
    values: Tensor,
    drug_mean: Tensor | None,
    drug_std: Tensor | None,
) -> Tensor:
    if drug_mean is not None:
        values = values - drug_mean[None, :].to(values.dtype)
    if drug_std is not None:
        values = values / drug_std[None, :].clamp_min(1e-6).to(values.dtype)
    return values


def _masked_listwise_kl(
    student_scores: Tensor,
    teacher_scores: Tensor,
    valid: Tensor,
    temperature: float,
) -> Tensor:
    """KL over the last dimension; rows with <2 valid entries are skipped."""
    valid_count = valid.sum(dim=-1)
    usable = valid_count >= 2
    if not bool(usable.any()):
        return student_scores.sum() * 0.0
    negative = torch.finfo(student_scores.dtype).min / 4.0
    s = (student_scores / temperature).masked_fill(~valid, negative)
    t = (teacher_scores / temperature).masked_fill(~valid, negative)
    log_p = F.log_softmax(s, dim=-1)
    q = F.softmax(t, dim=-1)
    kl = F.kl_div(log_p, q, reduction="none").sum(dim=-1)
    return kl.masked_fill(~usable, 0.0).sum() / usable.sum().clamp_min(1)


def listwise_ranking_loss(
    student_mu: Tensor,
    teacher_mu: Tensor,
    obs_mask: Tensor | None,
    drug_mean: Tensor | None,
    drug_std: Tensor | None,
    config: DistillLossConfig,
) -> Tensor:
    """Bidirectional listwise KL: per-cell over drugs and per-drug over cells."""
    student_c = _centered_standardized(student_mu, drug_mean, drug_std)
    teacher_c = _centered_standardized(teacher_mu, drug_mean, drug_std)
    valid = (
        torch.ones_like(student_mu, dtype=torch.bool)
        if obs_mask is None
        else obs_mask.bool() & torch.isfinite(teacher_mu)
    )
    per_cell = _masked_listwise_kl(student_c, teacher_c, valid, config.rank_temperature)
    # Transpose so each column (drug) is a list of batch cells.
    per_drug = _masked_listwise_kl(student_c.T, teacher_c.T, valid.T, config.rank_temperature)
    return config.per_cell_rank_weight * per_cell + config.per_drug_rank_weight * per_drug


def linear_cka_loss(student_repr: Tensor, teacher_repr: Tensor) -> Tensor:
    """1 - linear CKA between (B, d_s) and (B, d_t) representations."""
    if student_repr.ndim != 2 or teacher_repr.ndim != 2:
        raise ValueError("CKA inputs must be 2D")
    if student_repr.shape[0] != teacher_repr.shape[0]:
        raise ValueError("CKA inputs must have the same batch size")
    if student_repr.shape[0] < 4:
        return student_repr.sum() * 0.0
    x = student_repr.float()
    y = teacher_repr.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cross = torch.linalg.norm(y.T @ x, ord="fro").square()
    var_x = torch.linalg.norm(x.T @ x, ord="fro").square()
    var_y = torch.linalg.norm(y.T @ y, ord="fro").square()
    denom = torch.sqrt(var_x * var_y).clamp_min(1e-8)
    cka = cross / denom
    return 1.0 - cka.clamp(0.0, 1.0)


def relational_response_loss(
    student_mu: Tensor,
    teacher_mu: Tensor,
    drug_mean: Tensor | None,
    drug_std: Tensor | None,
) -> Tensor:
    """Match batch-wise cell-response cosine relations after removing drug means."""
    if student_mu.ndim != 2 or student_mu.shape[0] < 2 or student_mu.shape[1] < 2:
        return student_mu.sum() * 0.0
    s = _centered_standardized(student_mu.float(), drug_mean, drug_std)
    t = _centered_standardized(teacher_mu.float(), drug_mean, drug_std)
    s = s / torch.linalg.norm(s, dim=-1, keepdim=True).clamp_min(1e-6)
    t = t / torch.linalg.norm(t, dim=-1, keepdim=True).clamp_min(1e-6)
    return F.mse_loss(s @ s.T, t @ t.T)


def biological_aux_loss(
    pathway_pred: Tensor | None,
    crispr_pred: Tensor | None,
    hallmark_target: Tensor | None,
    hallmark_mask: Tensor | None,
    crispr_target: Tensor | None,
    crispr_mask: Tensor | None,
    config: DistillLossConfig,
) -> Tensor:
    """Masked Huber on z-scored Hallmark and virtual CRISPR targets."""
    terms: list[Tensor] = []
    weights: list[float] = []
    if pathway_pred is not None and hallmark_target is not None and pathway_pred.shape[1] > 0:
        target = hallmark_target.to(device=pathway_pred.device, dtype=pathway_pred.dtype)
        mask = (
            torch.isfinite(target)
            if hallmark_mask is None
            else hallmark_mask.to(device=pathway_pred.device).bool() & torch.isfinite(target)
        )
        terms.append(masked_huber(pathway_pred, target, mask, delta=1.0))
        weights.append(config.bio_pathway_weight)
    if crispr_pred is not None and crispr_target is not None and crispr_pred.shape[1] > 0:
        target = crispr_target.to(device=crispr_pred.device, dtype=crispr_pred.dtype)
        if crispr_mask is None:
            mask = torch.isfinite(target)
        else:
            mask = crispr_mask.to(device=crispr_pred.device).bool() & torch.isfinite(target)
        # Broadcast cell-level CRISPR availability onto all target genes if needed.
        if mask.ndim == 1:
            mask = mask[:, None].expand_as(target)
        elif mask.shape[1] == 1 and target.shape[1] > 1:
            mask = mask.expand_as(target)
        terms.append(masked_huber(crispr_pred, target, mask, delta=1.0))
        weights.append(config.bio_crispr_weight)
    if not terms:
        anchor = pathway_pred if pathway_pred is not None else crispr_pred
        return anchor.sum() * 0.0 if anchor is not None else torch.zeros((), dtype=torch.float32)
    total = sum(t * w for t, w in zip(terms, weights, strict=True))
    return total / sum(weights)


def cluster_concentration_penalty(probs: Tensor, gene_groups: Tensor) -> Tensor:
    """Penalize concentrating the soft gene mass in a few co-expression/pathway clusters.

    ``probs`` are softmax probabilities over genes (1D). The penalty is zero when mass is
    uniform across the active groups and positive when concentrated.
    """
    if probs.ndim != 1 or gene_groups.ndim != 1 or probs.numel() != gene_groups.numel():
        raise ValueError("probs and gene_groups must be 1D with equal length")
    groups = gene_groups.to(device=probs.device)
    valid = groups >= 0
    if not bool(valid.any()):
        return probs.sum() * 0.0
    unique = torch.unique(groups[valid])
    n_groups = int(unique.numel())
    if n_groups <= 1:
        return probs.sum() * 0.0
    mass = torch.zeros(n_groups, dtype=probs.dtype, device=probs.device)
    for i, group_id in enumerate(unique):
        mass[i] = probs.masked_fill(groups != group_id, 0.0).sum()
    return mass.square().sum() - 1.0 / float(n_groups)


def compute_pkd_losses(
    outputs: dict[str, Any],
    targets: PKDTargets,
    config: DistillLossConfig,
    *,
    ramp: float = 1.0,
    suppress_kd: bool = False,
) -> dict[str, Tensor]:
    """Combine supervised and four privileged-distillation layers.

    ``ramp`` scales all privileged terms (not the supervised loss) for KD warm-up.
    ``suppress_kd=True`` gives the matched scratch/negative-control objective.
    """
    if ramp < 0:
        raise ValueError("ramp must be non-negative")
    zero = outputs["mu"].sum() * 0.0
    components: dict[str, Tensor] = {
        "sup": supervised_loss(
            outputs["mu"], outputs["sigma"], targets.y_true, targets.obs_mask, config
        )
    }
    components["resp"] = zero
    components["rank"] = zero
    components["rep"] = zero
    components["rel"] = zero
    components["bio"] = zero
    components["div"] = zero

    kd_scale = 0.0 if suppress_kd else float(ramp)
    if kd_scale > 0 and targets.teacher_mu is not None and targets.teacher_std is not None:
        components["resp"] = response_distillation_loss(
            outputs["mu"], targets.teacher_mu, targets.teacher_std, config
        )
        components["rank"] = listwise_ranking_loss(
            outputs["mu"],
            targets.teacher_mu,
            targets.obs_mask,
            targets.drug_mean,
            targets.drug_std,
            config,
        )
        components["rel"] = relational_response_loss(
            outputs["mu"], targets.teacher_mu, targets.drug_mean, targets.drug_std
        )
        if targets.teacher_latent is not None:
            student_repr = (
                targets.aligned_student_latent
                if targets.aligned_student_latent is not None
                else outputs["cell_latent"]
            )
            if student_repr.shape[-1] == targets.teacher_latent.shape[-1]:
                components["rep"] = linear_cka_loss(student_repr, targets.teacher_latent)
        components["bio"] = biological_aux_loss(
            outputs.get("pathway"),
            outputs.get("crispr"),
            targets.hallmark,
            targets.hallmark_mask,
            targets.crispr,
            targets.crispr_mask,
            config,
        )
        if "selector_probs" in outputs and targets.gene_groups is not None:
            components["div"] = cluster_concentration_penalty(
                outputs["selector_probs"], targets.gene_groups
            )

    total = components["sup"] + kd_scale * (
        config.response_weight * components["resp"]
        + config.rank_weight * components["rank"]
        + config.rep_weight * components["rep"]
        + config.rel_weight * components["rel"]
        + config.bio_weight * components["bio"]
        + config.diversity_weight * components["div"]
    )
    components["total"] = total
    return components
