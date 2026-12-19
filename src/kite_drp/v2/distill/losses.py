"""Observed supervision and the four independently ablatable OOF-PKD signals."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class LossConfig:
    response: float = 0.65
    rank: float = 0.0
    profile: float = 0.0
    cka: float = 0.0
    bio: float = 0.0
    nll: float = 0.005
    use_teacher_var_weight: bool = False
    temperature: float = 0.5
    drug_rank_ratio: float = 0.15
    crispr_ratio: float = 1.0

    def __post_init__(self) -> None:
        if (
            not 0 <= self.response <= 1
            or self.temperature <= 0
            or min(
                self.rank,
                self.profile,
                self.cka,
                self.bio,
                self.nll,
                self.drug_rank_ratio,
                self.crispr_ratio,
            )
            < 0
        ):
            raise ValueError("Invalid OOF-PKD loss configuration")


def recipe(name: str) -> LossConfig:
    """Preregistered ablations. One branch adds a term, the other substitutes CKA for RKD."""
    response = LossConfig()
    rank = replace(response, rank=0.006)
    profile = replace(rank, profile=0.15)
    both = replace(profile, cka=0.01)
    variants = {
        "scratch": LossConfig(response=0.0),
        "response": response,
        "variance": replace(response, use_teacher_var_weight=True),
        "rank": rank,
        "profile": profile,
        "cka": replace(rank, cka=0.01),
        "both": both,
        "hallmark": replace(both, bio=0.02, crispr_ratio=0.0),
        "bio": replace(both, bio=0.02),
        "s0_anchor": replace(profile, response=0.70),
        "bio_profile": replace(profile, bio=0.02),
    }
    return variants[name]


def balanced_huber(
    pred: Tensor,
    target: Tensor,
    sd: Tensor,
    mask: Tensor | None = None,
    weight: Tensor | None = None,
) -> Tensor:
    """NaNs in unobserved pairs must be eliminated before any arithmetic."""
    valid = torch.ones_like(pred, dtype=torch.bool) if mask is None else mask.bool()
    diff = torch.where(valid, pred - target.detach(), 0.0)
    zero = torch.zeros_like(diff)
    loss = F.huber_loss(diff, zero, reduction="none", delta=0.1)
    loss = loss + 0.15 * F.huber_loss(diff / sd, zero, reduction="none", delta=1.5)
    w = valid.float() if weight is None else valid.float() * weight.detach()
    return (loss * w).sum() / w.sum().clamp_min(1.0)


def _ranking(p: Tensor, t: Tensor, temperature: float) -> Tensor:
    return F.kl_div(
        F.log_softmax(p / temperature, dim=1),
        F.softmax(t.detach() / temperature, dim=1),
        reduction="batchmean",
    )


def relation_loss(z: Tensor, target_profile: Tensor) -> Tensor:
    p = F.normalize(z, dim=1)
    t = F.normalize(target_profile.detach(), dim=1)
    return F.smooth_l1_loss(p @ p.T, t @ t.T)


def linear_cka_loss(projected: Tensor, latent: Tensor) -> Tensor:
    def gram(x: Tensor) -> Tensor:
        xc = x - x.mean(dim=0, keepdim=True)
        return (xc @ xc.T).flatten()

    return 1 - F.cosine_similarity(gram(projected), gram(latent.detach()), dim=0)


class BatchLoss:
    """The caller supplies only the rows of the current training partition."""

    def __init__(
        self,
        y: np.ndarray,
        observed: np.ndarray,
        drug_std: np.ndarray,
        targets: dict[str, np.ndarray] | None,
        config: LossConfig,
        device: torch.device,
        *,
        shuffle_seed: int | None = None,
    ):
        self.config = config
        self.y = torch.as_tensor(y, device=device, dtype=torch.float32)
        self.mask = torch.as_tensor(observed, device=device, dtype=torch.bool)
        self.sd = torch.as_tensor(drug_std, device=device, dtype=torch.float32)
        if (
            y.shape != observed.shape
            or not np.isfinite(y[observed]).all()
            or not np.isfinite(drug_std).all()
            or (drug_std <= 0).any()
        ):
            raise ValueError("Invalid observed training data")
        self.teacher: dict[str, Tensor] = {}
        if not any((config.response, config.rank, config.profile, config.cka, config.bio)):
            return
        if targets is None:
            raise ValueError("Missing OOF targets")
        required = {"oof_pred_super", "profile_mean", "profile_std"}
        if config.use_teacher_var_weight:
            required.add("oof_std_super")
        if config.cka:
            required.add("oof_cell_latent")
        if config.bio:
            required.add("hallmark_train")
            if config.crispr_ratio:
                required.update(("crispr_train", "crispr_mask_train"))
        order = np.arange(len(y))
        if shuffle_seed is not None:
            order = np.random.default_rng(shuffle_seed).permutation(order)
        for name in sorted(required):
            data = targets[name]
            if len(data) != len(y) or not np.isfinite(data).all():
                raise ValueError(f"Invalid OOF target {name}")
            self.teacher[name] = torch.as_tensor(data[order], dtype=torch.float32, device=device)
        if (targets["profile_std"] <= 0).any() or targets["oof_pred_super"].shape != y.shape:
            raise ValueError("Invalid OOF scale or response shape")

    def __call__(self, out: dict[str, Tensor], rows: Tensor, ramp: float) -> Tensor:
        c = self.config
        mu, sigma = out["mu"].float(), out["sigma"].float().clamp_min(1e-5)
        y, mask = self.y[rows], self.mask[rows]
        sup = balanced_huber(mu, y, self.sd, mask)
        error = torch.where(mask, y - mu.detach(), 0.0)
        nll = (torch.log(sigma) + 0.5 * (error / sigma).square()) * mask
        total = sup + c.nll * nll.sum() / mask.sum().clamp_min(1)
        if not self.teacher or ramp == 0:
            return total
        t = {key: value[rows] for key, value in self.teacher.items()}
        y_soft = t["oof_pred_super"]
        weight = None
        if c.use_teacher_var_weight:
            weight = t["oof_std_super"].clamp_min(0.02).square().reciprocal()
            weight = (weight / weight.mean()).clamp(0.1, 10.0)
        response = balanced_huber(mu, y_soft, t["profile_std"], weight=weight)
        total = total + ramp * c.response * (response - sup)
        if c.rank or c.profile:
            profile = (y_soft - t["profile_mean"]) / t["profile_std"]
            if c.rank:
                p = (mu - t["profile_mean"]) / t["profile_std"]
                rank = _ranking(p, profile, c.temperature)
                rank += c.drug_rank_ratio * _ranking(p.T, profile.T, c.temperature)
                total = total + ramp * c.rank * rank
            if c.profile:
                total = total + ramp * c.profile * relation_loss(out["z"].float(), profile)
        if c.cka:
            total = total + ramp * c.cka * linear_cka_loss(
                out["aligned"].float(), t["oof_cell_latent"]
            )
        if c.bio:
            bio = F.smooth_l1_loss(out["hallmark"].float(), t["hallmark_train"])
            if c.crispr_ratio:
                valid = t["crispr_mask_train"]
                gene_loss = F.smooth_l1_loss(
                    out["crispr"].float(), t["crispr_train"], reduction="none"
                )
                bio += c.crispr_ratio * (gene_loss * valid).sum() / valid.sum().clamp_min(1)
            total = total + ramp * c.bio * bio
        return total
