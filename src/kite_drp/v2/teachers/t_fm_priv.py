"""Stage 3 dual-tower teachers with optional training-only auxiliary supervision."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kite_drp.v2.metrics import evaluate_predictions
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.teachers import bf16_enabled, resolve_device

type TeacherMode = Literal["t_fm", "t_priv_cross", "t_priv_full"]
type ScreenData = dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
_SCREENS = ("ctrpv2", "prism")


@dataclass(frozen=True)
class TeacherLossConfig:
    listwise_weight: float = 0.05
    temperature: float = 0.05
    nll_weight: float = 0.01
    detach_mu_weight: float = 0.5
    cross_screen_weight: float = 0.2
    crispr_weight: float = 0.1


@dataclass(frozen=True)
class NeuralTeacherConfig:
    hidden_dim: int = 384
    latent_dim: int = 192
    interaction_rank: int = 32
    dropout: float = 0.30
    epochs: int = 120
    batch_size: int = 64
    patience: int = 22
    lr: float = 1e-3
    weight_decay: float = 0.02
    loss: TeacherLossConfig = field(default_factory=TeacherLossConfig)
    eval_every: int = 3

    def __post_init__(self) -> None:
        if self.eval_every < 1:
            raise ValueError("eval_every must be positive")


class TeacherResult(TypedDict):
    eval_mu: list[np.ndarray]
    eval_std: list[np.ndarray]
    eval_latent: list[np.ndarray]
    drug_lookup: np.ndarray
    best_epoch: int
    best_val_score: float
    mode: TeacherMode


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class PrivilegedFMTeacher(nn.Module):
    """Cell and drug embeddings are computed without any auxiliary labels."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        drug_dim: int,
        n_drugs: int,
        *,
        enable_cross_screen: bool = False,
        n_crispr: int = 0,
        config: NeuralTeacherConfig = NeuralTeacherConfig(),
    ) -> None:
        super().__init__()
        h, z = config.hidden_dim, config.latent_dim
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(width, h), nn.LayerNorm(h), nn.GELU())
                for name, width in modality_dims.items()
            }
        )
        self.modality_gate = nn.Linear(h, 1)
        self.cell_encoder = nn.Sequential(
            _ResidualBlock(h, config.dropout),
            _ResidualBlock(h, config.dropout),
            nn.LayerNorm(h),
            nn.Linear(h, z),
        )
        self.drug_encoder = nn.Sequential(
            nn.LayerNorm(drug_dim), nn.Linear(drug_dim, z), nn.GELU(), nn.Linear(z, z)
        )
        self.drug_embed = nn.Parameter(torch.zeros(n_drugs, z))
        self.drug_bias = nn.Parameter(torch.zeros(n_drugs))
        self.cell_factors = nn.Linear(z, 2 * config.interaction_rank)
        self.drug_factors = nn.Linear(z, 2 * config.interaction_rank)
        self.readout = nn.Linear(config.interaction_rank, 2)
        with torch.no_grad():
            self.readout.bias.copy_(torch.tensor([0.0, -4.0]))

        screens = _SCREENS if enable_cross_screen else ()
        self.scale = nn.ParameterDict({s: nn.Parameter(torch.ones(n_drugs)) for s in screens})
        self.shift = nn.ParameterDict({s: nn.Parameter(torch.zeros(n_drugs)) for s in screens})
        self.crispr_head = (
            nn.Sequential(nn.Linear(z, 256), nn.GELU(), nn.Linear(256, n_crispr))
            if n_crispr > 0
            else None
        )

    def encode_drugs(self, drug_fused: Tensor) -> Tensor:
        return self.drug_encoder(drug_fused) + self.drug_embed

    def calibrate(self, screen: str, mu: Tensor) -> Tensor:
        return self.scale[screen].clamp(0.25, 4.0) * mu + self.shift[screen]

    def forward(
        self, streams: Mapping[str, Tensor], drug_fused: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return response, log variance in response units and cell latent."""
        projected = torch.stack(
            [layer(streams[key]) for key, layer in self.projections.items()], dim=1
        )
        gates = self.modality_gate(projected).softmax(dim=1)
        cell = self.cell_encoder((projected * gates).sum(dim=1))
        drug = self.encode_drugs(drug_fused)
        base = (cell @ drug.T) / math.sqrt(cell.shape[-1]) + self.drug_bias
        factors = self.cell_factors(cell)[:, None, :] * self.drug_factors(drug)[None, :, :]
        delta, log_var = self.readout(F.glu(factors, dim=-1)).float().unbind(dim=-1)
        return base + delta, log_var.clamp(-8.0, 2.0), cell


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return values.masked_fill(~mask, 0.0).sum() / mask.sum().clamp_min(1)


def balanced_huber_loss(
    pred: Tensor, target: Tensor, mask: Tensor, drug_std: Tensor
) -> Tensor:
    residual = (pred - target).masked_fill(~mask, 0.0)
    zero = torch.zeros_like(residual)
    raw = F.huber_loss(residual, zero, reduction="none", delta=0.1)
    scaled = F.huber_loss(residual / drug_std.clamp_min(1e-6), zero, reduction="none", delta=1.5)
    return _masked_mean(raw + 0.15 * scaled, mask)


def centered_listwise_kl_loss(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    drug_means: Tensor,
    temperature: float = 0.05,
) -> Tensor:
    """Center both lists on the same training reference and skip empty rows."""

    def logits(x: Tensor) -> Tensor:
        return ((x - drug_means) / temperature).masked_fill(~mask, torch.finfo(x.dtype).min)

    log_p = F.log_softmax(logits(pred), dim=-1)
    q = F.softmax(logits(target), dim=-1)
    kl = F.kl_div(log_p, q, reduction="none").sum(dim=-1)
    return _masked_mean(kl, mask.any(dim=-1))


def heteroscedastic_nll_loss(
    mu: Tensor,
    log_var: Tensor,
    target: Tensor,
    mask: Tensor,
    drug_std: Tensor,
    detach_mu_weight: float = 0.5,
) -> Tensor:
    """Damp gradients to the mean and add a small fold-relative noise floor."""
    mean = (1.0 - detach_mu_weight) * mu + detach_mu_weight * mu.detach()
    residual = (mean - target).masked_fill(~mask, 0.0)
    variance = log_var.clamp(-8.0, 2.0).exp() + (0.1 * drug_std).square()
    return 0.5 * _masked_mean(variance.log() + residual.square() / variance, mask)


def cross_screen_pair_loss(
    screen_pred_mat: Tensor, cell_rel_idx: Tensor, drug_idx: Tensor, y_obs: Tensor
) -> Tensor:
    pred = screen_pred_mat[cell_rel_idx, drug_idx]
    return F.huber_loss(pred, y_obs, reduction="sum", delta=0.1) / max(1, y_obs.numel())


def crispr_aux_loss(
    crispr_pred: Tensor, crispr_target: Tensor, crispr_obs_mask: Tensor
) -> Tensor:
    mask = crispr_obs_mask
    if mask.ndim == 1:
        mask = mask[:, None]
    mask = mask & torch.isfinite(crispr_target)
    residual = (crispr_pred - crispr_target).masked_fill(~mask, 0.0)
    return _masked_mean(F.huber_loss(residual, torch.zeros_like(residual), reduction="none"), mask)


def _validation_score(
    pred: np.ndarray, target: np.ndarray, mask: np.ndarray, drug_means: np.ndarray
) -> float:
    rows, cols = np.nonzero(mask)
    frame = pd.DataFrame(
        {
            "cell_line_uid": rows,
            "compound_uid": cols,
            "y_true": target[rows, cols],
            "y_pred": pred[rows, cols],
        }
    )
    metrics = evaluate_predictions(
        frame,
        drug_ref_mean={str(i): float(m) for i, m in enumerate(drug_means)},
        min_cells_per_drug=10 if len(target) >= 10 else 2,
        min_drugs_per_cell=10 if target.shape[1] >= 10 else 2,
    )
    # Tiny or sparse validation folds can have no eligible groups for one metric.
    scc = metrics["per_drug_scc"]
    ndcg = metrics["centered_ndcg5"]
    return (scc if math.isfinite(scc) else 0.0) + 0.35 * (ndcg if math.isfinite(ndcg) else 0.0)


def fit_predict_neural_fm_teacher(
    views: dict[str, np.ndarray],
    drug_fused: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    in_tr: np.ndarray,
    in_va: np.ndarray,
    eval_indices: list[np.ndarray],
    *,
    cross_screen_data: ScreenData | None = None,
    crispr_scores: np.ndarray | None = None,
    crispr_mask: np.ndarray | None = None,
    mode: TeacherMode = "t_fm",
    config: NeuralTeacherConfig = NeuralTeacherConfig(),
    device: str | torch.device = "auto",
    seed: int = 42,
) -> TeacherResult:
    """Train on global cell indices and return predictions in requested row order.

    Screen triples use global cell and drug indices. Only training rows may occur,
    even for modes that ignore the supplied triples. Best epochs are one-based.
    """
    screens = cross_screen_data or {}
    for name, (cells, _, _) in screens.items():
        if not np.isin(cells, in_tr).all():
            raise ValueError(f"{name}: cross-screen leakage, cell outside in_tr")
    if mode not in ("t_fm", "t_priv_cross", "t_priv_full"):
        raise ValueError(f"Unknown teacher mode: {mode}")
    if not len(in_tr) or not len(in_va) or np.intersect1d(in_tr, in_va).size:
        raise ValueError("in_tr and in_va must be nonempty and disjoint")
    n_cells, n_drugs = y_mat.shape
    for idx in (in_tr, in_va, *eval_indices):
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or np.any((idx < 0) | (idx >= n_cells)):
            raise ValueError("Invalid inner-fold cell index")
    if len(drug_fused) != n_drugs or obs_mask.shape != y_mat.shape:
        raise ValueError("Drug embeddings, labels and observation mask must align")
    if min(config.epochs, config.batch_size, config.patience) < 1:
        raise ValueError("epochs, batch_size and patience must be positive")

    torch.manual_seed(seed)
    dev = resolve_device(device)
    amp = bf16_enabled(dev)

    def tensor(arr: np.ndarray, dtype: torch.dtype = torch.float32) -> Tensor:
        return torch.as_tensor(arr, dtype=dtype, device=dev)

    keys = ["bulk_fm_std", "top_hvg_nn", "cnv_pca", "panel_dna", "lineage"]
    if "hallmark_std" in views:
        keys.append("hallmark_std")
    streams = {k: tensor(views[k]) for k in keys if views[k].shape[1] > 0}

    def select(idx: Tensor) -> dict[str, Tensor]:
        return {k: x[idx] for k, x in streams.items()}

    drugs = tensor(drug_fused)
    train = tensor(in_tr, torch.long)
    val = select(tensor(in_va, torch.long))
    target = tensor(y_mat[in_tr])
    observed = tensor(obs_mask[in_tr], torch.bool)
    val_y, val_mask = y_mat[in_va], obs_mask[in_va]
    if not val_mask.any():
        raise ValueError("No observed validation labels")
    means, stds = _drug_stats(y_mat, obs_mask, in_tr)
    drug_means, drug_std = tensor(means), tensor(stds)

    pairs: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    if mode != "t_fm":
        for name, (cells, cols, values) in screens.items():
            if cells.ndim != 1 or cells.shape != cols.shape or cells.shape != values.shape:
                raise ValueError(f"Misaligned cross-screen observations in {name}")
            if name not in _SCREENS or np.any((cols < 0) | (cols >= n_drugs)):
                raise ValueError(f"Invalid screen or drug index in {name}")
            pairs[name] = tensor(cells, torch.long), tensor(cols, torch.long), tensor(values)

    crispr = None
    if mode == "t_priv_full":
        if (crispr_scores is None) != (crispr_mask is None):
            raise ValueError("Supply both crispr_scores and crispr_mask")
        if crispr_scores is not None and crispr_mask is not None:
            crispr = tensor(crispr_scores[in_tr]), tensor(crispr_mask[in_tr], torch.bool)

    model = PrivilegedFMTeacher(
        {k: x.shape[1] for k, x in streams.items()},
        drug_fused.shape[1],
        n_drugs,
        enable_cross_screen=mode != "t_fm",
        n_crispr=0 if crispr is None else crispr[0].shape[1],
        config=config,
    ).to(dev)
    with torch.no_grad():
        model.drug_bias.copy_(drug_means)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    weights = config.loss

    def batch_loss(batch: Tensor) -> Tensor:
        rows = train[batch]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            mu, log_var, latent = model(select(rows), drugs)
            aux = model.crispr_head(latent) if model.crispr_head is not None else None

        y, mask = target[batch], observed[batch]
        loss = balanced_huber_loss(mu, y, mask, drug_std)
        loss = loss + weights.listwise_weight * centered_listwise_kl_loss(
            mu, y, mask, drug_means, weights.temperature
        )
        loss = loss + weights.nll_weight * heteroscedastic_nll_loss(
            mu, log_var, y, mask, drug_std, weights.detach_mu_weight
        )
        if pairs:
            # Translate global cell IDs to row offsets in this shuffled minibatch.
            relative = train.new_full((n_cells,), -1)
            relative[rows] = torch.arange(len(rows), device=dev)
            for name, (cells, cols, values) in pairs.items():
                offsets = relative[cells]
                keep = offsets >= 0
                loss = loss + weights.cross_screen_weight * cross_screen_pair_loss(
                    model.calibrate(name, mu), offsets[keep], cols[keep], values[keep]
                )
        if aux is not None and crispr is not None:
            loss = loss + weights.crispr_weight * crispr_aux_loss(
                aux.float(), crispr[0][batch], crispr[1][batch]
            )
        return loss

    best_score, best_epoch = -math.inf, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(1, config.epochs + 1):
        model.train()
        for batch in torch.randperm(len(train), device=dev).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            batch_loss(batch).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        if epoch % config.eval_every and epoch != config.epochs:
            continue
        model.eval()
        with torch.no_grad():
            val_pred = model(val, drugs)[0].cpu().numpy()
        score = _validation_score(val_pred, val_y, val_mask, means)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    eval_mu, eval_std, eval_latent = [], [], []
    with torch.no_grad():
        drug_lookup = model.encode_drugs(drugs).cpu().numpy()
        for idx in eval_indices:
            mu, log_var, latent = model(select(tensor(idx, torch.long)), drugs)
            eval_mu.append(mu.cpu().numpy())
            eval_std.append((0.5 * log_var).exp().cpu().numpy())
            eval_latent.append(latent.cpu().numpy())
    return TeacherResult(
        eval_mu=eval_mu,
        eval_std=eval_std,
        eval_latent=eval_latent,
        drug_lookup=drug_lookup,
        best_epoch=best_epoch,
        best_val_score=best_score,
        mode=mode,
    )
