"""Compact Stage 4 cell–drug predictors.

The packed cell order is MUT, CNA, TMB, lineage, RNA. Availability always has
five columns, including a dummy RNA flag for S0. The training fold owns all
normalization, panel selection, drug means and optional lookup initialization.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

type Interaction = Literal["bilinear64", "bilinear128", "gated128"]


@dataclass(frozen=True)
class StudentConfig:
    rna_dim: int = 128
    capacity: Literal["lite", "standard"] = "lite"
    interaction: Interaction = "gated128"
    d: int | None = None
    layers: int | None = None
    n_drugs: int = 286
    mut_dim: int = 462
    cna_dim: int = 462
    tmb_dim: int = 1
    lin_dim: int = 27
    n_hallmark: int = 67
    n_crispr: int = 400
    latent_dim: int = 192
    dropout: float = 0.10

    def __post_init__(self) -> None:
        if self.capacity not in ("lite", "standard"):
            raise ValueError("Unknown student capacity")
        if self.interaction not in ("bilinear64", "bilinear128", "gated128"):
            raise ValueError("Unknown drug interaction")
        dims = (
            self.width,
            self.depth,
            self.n_drugs,
            self.n_hallmark,
            self.n_crispr,
            self.latent_dim,
        )
        if min(*dims, *self.block_dims) < 1 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid student dimensions or dropout")

    @property
    def block_dims(self) -> tuple[int, ...]:
        blocks = (self.mut_dim, self.cna_dim, self.tmb_dim, self.lin_dim)
        return (*blocks, self.rna_dim) if self.rna_dim else blocks

    @property
    def input_dim(self) -> int:
        return sum(self.block_dims)

    @property
    def width(self) -> int:
        return self.d if self.d is not None else (224 if self.capacity == "lite" else 320)

    @property
    def depth(self) -> int:
        return self.layers if self.layers is not None else (2 if self.capacity == "lite" else 3)

    @property
    def drug_dim(self) -> int:
        return 64 if self.interaction == "bilinear64" else 128

    @property
    def deploy_limits(self) -> tuple[int, int]:
        """Maximum parameter count and serialized INT8 bytes, in decimal units."""
        return (650_000, 850_000) if self.capacity == "lite" else (1_350_000, 1_500_000)


class _Residual(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(x)


class _MonotoneScale(nn.Module):
    """Rank-16 uncertainty with nonnegative evidence per observed feature.

    A row's attention representation changes when a modality disappears. A
    penalty added to a free function of that representation does not guarantee
    monotonicity. Instead, each observed value supplies independent positive
    evidence. Removing features can only decrease confidence, before the
    positive block and feature-coverage penalties are added.
    """

    def __init__(self, dims: tuple[int, ...], n_drugs: int):
        super().__init__()
        rank = 16
        n = sum(dims)
        self.slope = nn.Parameter(torch.randn(n) * 0.5)
        self.offset = nn.Parameter(torch.zeros(n))
        self.cell = nn.Parameter(torch.randn(rank, n) * 0.5)
        self.drug = nn.Parameter(torch.randn(n_drugs, rank) * 0.5)
        self.frozen = False
        self.bias = nn.Parameter(torch.full((n_drugs,), -1.9))
        self.block_penalty = nn.Parameter(torch.full((len(dims),), -6.0))
        self.mask_penalty = nn.Parameter(torch.tensor(-6.0))
        # Give a complete block the same initial influence regardless of size.
        self.register_buffer(
            "norm", torch.cat([torch.full((d,), 1 / (d * len(dims))) for d in dims])
        )

    @torch.no_grad()
    def freeze_factors(self) -> None:
        # Materialize the positive matrices so static QDQ sees two constant
        # weights rather than two runtime softplus operations on FP32 matrices.
        if not self.frozen:
            self.cell.copy_(F.softplus(self.cell))
            self.drug.copy_(F.softplus(self.drug) / 16)
            self.frozen = True

    def forward(self, x: Tensor, observed: Tensor, present: Tensor, coverage: Tensor) -> Tensor:
        evidence = torch.sigmoid(x * self.slope + self.offset) * observed * self.norm
        cell = self.cell if self.frozen else F.softplus(self.cell)
        drug = self.drug if self.frozen else F.softplus(self.drug) / 16
        r = F.linear(evidence, cell)
        logit = F.linear(-r, drug, self.bias) - r.mean(1, keepdim=True)
        block = ((1 - present) * F.softplus(self.block_penalty)).sum(1, keepdim=True)
        partial = (1 - coverage.mean(1, keepdim=True)) * F.softplus(self.mask_penalty)
        return F.softplus(logit) + 1e-4 + block + partial


class _StudentCore(nn.Module):
    def __init__(self, cfg: StudentConfig):
        super().__init__()
        self.dims = cfg.block_dims
        blocks = len(self.dims)
        d, e = cfg.width, cfg.drug_dim
        rank = 64 if cfg.capacity == "lite" else 96
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(size, rank), nn.GELU(), nn.Linear(rank, d), nn.LayerNorm(d))
            for size in self.dims
        )
        self.kind = nn.Parameter(torch.randn(blocks, d) * 0.02)
        self.missing = nn.Parameter(torch.randn(blocks, d) * 0.02)
        self.null = nn.Parameter(torch.randn(d) * 0.02)
        self.gate = nn.Linear(d, 1, bias=False)
        self.mask_bias = nn.Linear(2 * blocks, d, bias=False)
        self.trunk = nn.Sequential(
            *(_Residual(d, cfg.dropout) for _ in range(cfg.depth)), nn.LayerNorm(d)
        )
        self.hallmark = nn.Linear(d, cfg.n_hallmark)
        self.cell = nn.Linear(d, e)
        self.inject = nn.Linear(cfg.n_hallmark, e, bias=False)
        self.drug_head = nn.Linear(e, cfg.n_drugs)
        self.intercept = nn.Linear(d, 1, bias=False)
        self.gated = cfg.interaction == "gated128"
        if self.gated:
            self.phi = nn.Linear(e, 32)
            self.modulator = nn.Linear(d, 32)
            self.residual = nn.Linear(32, cfg.n_drugs, bias=False)
            nn.init.normal_(self.residual.weight, std=0.01)
        self.scale = _MonotoneScale(self.dims, cfg.n_drugs)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.intercept.weight)
        nn.init.normal_(self.drug_head.weight, std=0.01)
        nn.init.zeros_(self.drug_head.bias)

    def _encode(
        self, x: Tensor, available: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        valid = (mask > 0) & torch.isfinite(x)
        xs = torch.where(valid, x, 0.0).split(self.dims, dim=1)
        masks = valid.float().split(self.dims, dim=1)
        # Unknown lineage is a zero one-hot vector. A zero mutation panel,
        # in contrast, is a valid observation.
        flags = available[:, : len(self.dims)] > 0
        tokens, measured, present, coverage = [], [], [], []
        for i, encoder in enumerate(self.encoders):
            fraction = masks[i].mean(dim=1, keepdim=True)
            active = flags[:, i : i + 1] & (fraction > 0)
            if i == 3:
                active = active & (xs[i].abs().sum(dim=1, keepdim=True) > 0)
            present.append(active.float())
            measured.append(masks[i] * active)
            coverage.append(fraction * active)
            tokens.append(encoder(torch.where(active, xs[i], 0.0)))
        a = torch.cat(present, dim=1)
        m = torch.cat(measured, dim=1)
        frac = torch.cat(coverage, dim=1)
        blocks = torch.stack(tokens, dim=1) + self.kind
        tokens_fused = torch.where(a.unsqueeze(-1) > 0, blocks, self.missing)
        weights = self.gate(tokens_fused).softmax(dim=1)
        h = (weights * tokens_fused).sum(dim=1)
        h = h + self.mask_bias(1 - torch.cat([a, frac], dim=1))
        h = torch.where(a.sum(dim=1, keepdim=True) > 0, h, self.null)
        h = self.trunk(h)
        pathways = self.hallmark(h)
        z = self.cell(h) + self.inject(pathways)
        sigma = self.scale(torch.where(m > 0, x, 0.0), m, a, frac)
        return h, z, pathways, sigma

    def interaction_factors(self, h: Tensor, z: Tensor) -> Tensor:
        return F.gelu(self.phi(z)) * self.modulator(h).sigmoid()

    def forward(
        self, x: Tensor, availability: Tensor, feature_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        h, z, hallmark, sigma = self._encode(x, availability, feature_mask)
        mu = self.drug_head(z) + self.intercept(h)
        if self.gated:
            mu = mu + self.residual(self.interaction_factors(h, z))
        return mu, sigma, hallmark, z, h


class DeployStudent(nn.Module):
    """Single-weight, known-drug inference graph with explicit mask inputs."""

    def __init__(self, core: _StudentCore):
        super().__init__()
        self.core = copy.deepcopy(core).requires_grad_(False)
        self.core.scale.freeze_factors()
        for layer in self.core.trunk:
            if isinstance(layer, _Residual):
                layer.mlp[3] = nn.Identity()

    def forward(
        self, x: Tensor, availability: Tensor, feature_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.core(x, availability, feature_mask)[:3]


class StudentNet(nn.Module):
    """Missing-aware clinical student. Only the core is deployed for LCO/LTO."""

    def __init__(
        self,
        config: StudentConfig,
        drug_ref_mean: np.ndarray | Tensor | None = None,
        drug_lookup_table: np.ndarray | Tensor | None = None,
    ):
        super().__init__()
        self.config = config
        self.core = _StudentCore(config)
        self.crispr_head = nn.Linear(config.width, config.n_crispr)
        self.align_projector = nn.Linear(config.width, config.latent_dim, bias=False)
        # The optional LDO/scaffold head is supervised only by new-drug runs.
        self.new_drug = nn.Sequential(
            nn.Linear(288, 128),
            nn.GELU(),
            nn.Linear(128, config.drug_dim + (32 if self.core.gated else 0) + 1),
        )
        with torch.no_grad():
            if drug_ref_mean is not None:
                ref = torch.as_tensor(drug_ref_mean, dtype=torch.float32)
                if ref.shape != (config.n_drugs,) or not torch.isfinite(ref).all():
                    raise ValueError("Expected one finite training mean per drug")
                self.core.drug_head.bias.copy_(ref)
            if drug_lookup_table is not None:
                self._initialize_drugs(drug_lookup_table)

    def _initialize_drugs(self, table: np.ndarray | Tensor) -> None:
        # Fold-specific PCA scores, oriented deterministically and rescaled
        # to the same initial RMS as the random interaction table.
        mat = torch.as_tensor(table, dtype=torch.float64, device="cpu")
        if mat.ndim != 2 or mat.size(0) != self.config.n_drugs or not torch.isfinite(mat).all():
            raise ValueError("Invalid training drug lookup")
        u, s, vt = torch.linalg.svd(mat - mat.mean(0), full_matrices=False)
        k = min(s.numel(), self.config.drug_dim)
        signs = vt[torch.arange(k), vt[:k].abs().argmax(1)].sign()
        scores = (u[:, :k] * s[:k]) * signs
        weight = self.core.drug_head.weight
        if not k or scores.norm() < 1e-12:
            raise ValueError("Training drug lookup has no variation")
        weight.zero_()
        weight[:, :k].copy_(scores * (0.01 * weight.numel() ** 0.5 / scores.norm()))

    @property
    def rna_weight(self) -> Tensor:
        """Input projection columns for Group-L1 and gene attribution."""
        if not self.config.rna_dim:
            raise ValueError("S0 has no RNA features")
        return self.core.encoders[-1][0].weight

    def _inputs(
        self, x: Tensor, availability: Tensor | None, feature_mask: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        if x.ndim != 2 or x.size(1) != self.config.input_dim:
            raise ValueError("Incorrect packed input width")
        if availability is None:
            availability = x.new_ones(x.size(0), 5)
        if feature_mask is None:
            feature_mask = torch.ones_like(x)
        if availability.shape != (x.size(0), 5) or feature_mask.shape != x.shape:
            raise ValueError("Expected [N,5] availability and feature mask matching x")
        return x, availability, feature_mask

    def forward(
        self, x: Tensor, availability: Tensor | None = None, feature_mask: Tensor | None = None
    ) -> dict[str, Tensor]:
        mu, sigma, hallmark, z, h = self.core(*self._inputs(x, availability, feature_mask))
        return {
            "mu": mu,
            "sigma": sigma,
            "hallmark": hallmark,
            "z": z,
            "h": h,
            "crispr": self.crispr_head(h),
            "aligned": self.align_projector(h),
        }

    def predict_new_drugs(
        self,
        x: Tensor,
        drug_features: Tensor,
        availability: Tensor | None = None,
        feature_mask: Tensor | None = None,
    ) -> Tensor:
        """LDO/scaffold prediction given offline sketch and train-drug SVD features."""
        if drug_features.ndim != 2 or drug_features.size(1) != 288:
            raise ValueError("Expected a 256-bin Morgan sketch and 32 DTI coordinates")
        h, z, _, _ = self.core._encode(*self._inputs(x, availability, feature_mask))
        if self.core.gated:
            z = torch.cat([z, self.core.interaction_factors(h, z)], dim=1)
        drugs = self.new_drug(drug_features)
        return F.linear(z, drugs[:, :-1], drugs[:, -1]) + self.core.intercept(h)

    def export_deploy_model(self) -> DeployStudent:
        return DeployStudent(self.core).eval()

    def count_deploy_params(self) -> int:
        return sum(p.numel() for p in self.core.parameters())


def new_drug_features(
    morgan: np.ndarray, targets: np.ndarray, train_drug_idx: np.ndarray, *, seed: int = 0
) -> np.ndarray:
    """Compute deterministic CountSketch-256 and fit DTI-SVD-32 on train drugs only."""
    from sklearn.decomposition import TruncatedSVD

    fp = np.asarray(morgan, dtype=np.float32)
    dti = np.asarray(targets, dtype=np.float32)
    rows = np.asarray(train_drug_idx)
    if fp.ndim != 2 or dti.ndim != 2 or len(fp) != len(dti):
        raise ValueError("Expected aligned Morgan and DTI matrices")
    if not np.isfinite(fp).all() or not np.isfinite(dti).all():
        raise ValueError("Non-finite drug features")
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or not len(rows)
        or np.any((rows < 0) | (rows >= len(fp)))
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("Invalid training drug indices")
    rng = np.random.default_rng(seed)
    bins = rng.integers(0, 256, size=fp.shape[1])
    signs = rng.choice([-1.0, 1.0], size=fp.shape[1]).astype(np.float32)
    result = np.zeros((len(fp), 288), dtype=np.float32)
    np.add.at(result.T, bins, (fp * signs).T)
    n = min(32, len(rows), dti.shape[1])
    if n and np.any(dti[rows]):
        if dti.shape[1] == 1:
            result[:, 256] = dti[:, 0]
        else:
            svd = TruncatedSVD(n_components=n, random_state=seed)
            with np.errstate(divide="ignore", invalid="ignore"):
                svd.fit(dti[rows])
            result[:, 256 : 256 + n] = svd.transform(dti)
    return result
