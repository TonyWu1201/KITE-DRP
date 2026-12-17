"""Missing-aware, zero-GNN student family for KITE-DRP Stage 4.

The network is intentionally composed of dense tensor ops only (Linear, LayerNorm,
GELU, Softplus, elementwise ops), so that it can be exported to ONNX later without
any teacher, GNN, Transformer or VAE dependency.

Input contract
--------------
``x``          : ``(B, D_total)`` flattened blocks in the order returned by
                 ``StudentConfig.block_specs()``. Missing features are zero-filled.
``avail``      : ``(B, n_blocks)`` 1 when a block has at least one valid feature.
``miss_rate``  : ``(B, n_blocks)`` fraction of missing features in each block.

For the known drug library, all scores are produced by one matrix multiply through
the static ``drug_embedding`` table (286 x 64 for the real model). A lightweight
new-drug encoder produces an equivalent 64-d embedding for LDO/scaffold transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class BlockSpec:
    """Description of one input block (flattened in model input order)."""

    name: str
    dim: int
    rank: int = 0
    expected: bool = True


@dataclass(frozen=True)
class StudentConfig:
    """Architecture hyperparameters. Defaults are the real M-716 dimensions."""

    mut_dim: int = 462
    cna_dim: int = 462
    tmb_dim: int = 1
    lineage_dim: int = 27
    rna_dim: int = 64
    block_rank: int = 64
    hidden_dim: int = 192
    depth: int = 2
    dropout: float = 0.15
    n_drugs: int = 286
    drug_dim: int = 64
    n_pathways: int = 67
    pathway_inject: bool = True
    crispr_dim: int = 400
    crispr_hidden: int = 96
    sigma_rank: int = 16
    sigma_min: float = 0.01
    new_drug_input_dim: int = 289
    new_drug_hidden: int = 96
    expected_blocks: tuple[bool, ...] | None = None

    def __post_init__(self) -> None:
        positive = {
            "mut_dim": self.mut_dim,
            "cna_dim": self.cna_dim,
            "tmb_dim": self.tmb_dim,
            "lineage_dim": self.lineage_dim,
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "n_drugs": self.n_drugs,
            "drug_dim": self.drug_dim,
            "sigma_rank": self.sigma_rank,
        }
        for name, value in positive.items():
            if int(value) < 1:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.rna_dim < 0 or self.n_pathways < 0 or self.crispr_dim < 0:
            raise ValueError("rna_dim, n_pathways and crispr_dim must be non-negative")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.sigma_min <= 0.0:
            raise ValueError("sigma_min must be positive")
        if self.new_drug_input_dim < 1 or self.new_drug_hidden < 1:
            raise ValueError("new-drug branch dimensions must be positive")

    def block_specs(self) -> tuple[BlockSpec, ...]:
        specs: list[BlockSpec] = [
            BlockSpec("mut", self.mut_dim, self.block_rank),
            BlockSpec("cna", self.cna_dim, self.block_rank),
            BlockSpec("tmb", self.tmb_dim, 0),
            BlockSpec("lineage", self.lineage_dim, 0),
        ]
        if self.rna_dim > 0:
            specs.append(BlockSpec("rna", self.rna_dim, self.block_rank))
        if self.expected_blocks is not None:
            if len(self.expected_blocks) != len(specs):
                raise ValueError("expected_blocks length does not match present blocks")
            specs = [
                BlockSpec(spec.name, spec.dim, spec.rank, bool(expected))
                for spec, expected in zip(specs, self.expected_blocks, strict=True)
            ]
        return tuple(specs)

    @property
    def n_blocks(self) -> int:
        return len(self.block_specs())

    @property
    def total_input_dim(self) -> int:
        return sum(spec.dim for spec in self.block_specs())

    def block_slices(self) -> dict[str, slice]:
        slices: dict[str, slice] = {}
        offset = 0
        for spec in self.block_specs():
            slices[spec.name] = slice(offset, offset + spec.dim)
            offset += spec.dim
        return slices


def make_student_config(tier: str, *, rna_dim: int, **overrides: Any) -> StudentConfig:
    """Return the locked Lite/Standard capacity points plus an explicit tiny test tier."""
    tiers: dict[str, dict[str, Any]] = {
        "lite": {
            "hidden_dim": 192,
            "depth": 2,
            "block_rank": 64,
            "crispr_hidden": 96,
            "new_drug_hidden": 96,
            "dropout": 0.15,
        },
        "standard": {
            "hidden_dim": 352,
            "depth": 3,
            "block_rank": 96,
            "crispr_hidden": 176,
            "new_drug_hidden": 128,
            "dropout": 0.20,
        },
        "tiny": {
            "hidden_dim": 32,
            "depth": 1,
            "block_rank": 8,
            "crispr_hidden": 12,
            "new_drug_hidden": 16,
            "dropout": 0.0,
        },
    }
    if tier not in tiers:
        raise ValueError(f"Unknown student tier: {tier}")
    params = {**tiers[tier], "rna_dim": rna_dim, **overrides}
    return StudentConfig(**params)


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    """Count scalar parameters (used as a hard budget assertion in tests)."""
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = self.fc1(h)
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.dropout(h)
        return x + h


class _BlockEncoder(nn.Module):
    """Factorized encoder for high-dimensional blocks, direct encoder for small blocks."""

    def __init__(self, dim: int, out_dim: int, rank: int) -> None:
        super().__init__()
        if rank > 0 and dim > 1:
            self.net = nn.Sequential(
                nn.Linear(dim, rank),
                nn.LayerNorm(rank),
                nn.GELU(),
                nn.Linear(rank, out_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class StudentNet(nn.Module):
    """Missing-aware dual-tower student with a static drug bank and biological readouts."""

    def __init__(self, config: StudentConfig, rna_gate: nn.Module | None = None) -> None:
        super().__init__()
        self.config = config
        self.specs = config.block_specs()
        self.block_names = tuple(spec.name for spec in self.specs)
        self.slices = config.block_slices()
        d = config.hidden_dim
        n_blocks = len(self.specs)

        self.block_encoders = nn.ModuleList(
            [_BlockEncoder(spec.dim, d, spec.rank) for spec in self.specs]
        )
        self.type_embeddings = nn.Parameter(torch.zeros(n_blocks, d))
        self.missing_tokens = nn.Parameter(torch.zeros(n_blocks, d))
        self.block_gates = nn.ModuleList([nn.Linear(d + 2, 1) for _ in range(n_blocks)])
        self.meta_net = nn.Linear(2 * n_blocks, d)
        self.null_token = nn.Parameter(torch.zeros(d))
        self.register_buffer(
            "expected_blocks",
            torch.tensor([float(spec.expected) for spec in self.specs], dtype=torch.float32),
            persistent=True,
        )
        self.fusion_norm = nn.LayerNorm(d)
        self.trunk = nn.ModuleList([_ResidualBlock(d, config.dropout) for _ in range(config.depth)])
        self.final_norm = nn.LayerNorm(d)

        # A selector/gate module is optional and only attached during sentinel selection.
        # It is never present in the compact deployable model.
        self.rna_gate = rna_gate

        self.z_project = nn.Linear(d, config.drug_dim)
        self.pathway_head = nn.Linear(d, config.n_pathways) if config.n_pathways > 0 else None
        self.pathway_to_z = (
            nn.Linear(config.n_pathways, config.drug_dim, bias=False)
            if config.pathway_inject and config.n_pathways > 0
            else None
        )
        self.crispr_head = (
            nn.Sequential(
                nn.Linear(d, config.crispr_hidden),
                nn.GELU(),
                nn.Linear(config.crispr_hidden, config.crispr_dim),
            )
            if config.crispr_dim > 0
            else None
        )

        # Static drug bank: response and low-rank uncertainty embeddings.
        self.drug_embedding = nn.Parameter(torch.randn(config.n_drugs, config.drug_dim) * 0.05)
        self.drug_bias = nn.Parameter(torch.zeros(config.n_drugs))
        self.sigma_drug_embedding = nn.Parameter(
            torch.randn(config.n_drugs, config.sigma_rank) * 0.05
        )
        self.sigma_drug_bias = nn.Parameter(torch.zeros(config.n_drugs))

        self.cell_bias = nn.Linear(d, 1)
        self.sigma_cell = nn.Linear(d, config.sigma_rank)
        self.sigma_cell_bias = nn.Linear(d, 1)
        self.missing_gamma = nn.Parameter(torch.full((n_blocks,), -2.0))
        self.partial_gamma = nn.Parameter(torch.tensor(-3.0))

        # New-drug branch: turns fixed fingerprint + optional DTI features into the same
        # 64-d response embedding and low-rank uncertainty embedding.
        self.new_drug_encoder = nn.Sequential(
            nn.Linear(config.new_drug_input_dim, config.new_drug_hidden),
            nn.GELU(),
        )
        self.new_drug_mean_head = nn.Linear(config.new_drug_hidden, config.drug_dim + 1)
        self.new_drug_sigma_head = nn.Linear(config.new_drug_hidden, config.sigma_rank + 1)

    # ------------------------------------------------------------------ helpers
    def encode_drugs(self, new_drug_features: Tensor | None = None) -> dict[str, Tensor]:
        """Return known-drug tables, and optionally embeddings for arbitrary new drugs."""
        out = {
            "embedding": self.drug_embedding,
            "bias": self.drug_bias,
            "sigma_embedding": self.sigma_drug_embedding,
            "sigma_bias": self.sigma_drug_bias,
        }
        if new_drug_features is not None:
            hidden = self.new_drug_encoder(new_drug_features)
            mean_head = self.new_drug_mean_head(hidden)
            sigma_head = self.new_drug_sigma_head(hidden)
            out["new_embedding"] = mean_head[:, : self.config.drug_dim]
            out["new_bias"] = mean_head[:, -1]
            out["new_sigma_embedding"] = sigma_head[:, : self.config.sigma_rank]
            out["new_sigma_bias"] = sigma_head[:, -1]
        return out

    def init_drug_bank_from_teacher(self, teacher_lookup: Tensor) -> None:
        """Initialize the 64-d static table from the 192-d teacher lookup via truncated SVD.

        The teacher table is used only as an initialization; Stage 4 distillation still
        updates the student table end-to-end from OOF response soft targets.
        """
        if teacher_lookup.ndim != 2 or teacher_lookup.shape[0] != self.config.n_drugs:
            raise ValueError(
                f"teacher_lookup must have shape ({self.config.n_drugs}, d), "
                f"got {tuple(teacher_lookup.shape)}"
            )
        with torch.no_grad():
            lookup = teacher_lookup.detach().float().cpu()
            lookup = lookup - lookup.mean(dim=0, keepdim=True)
            u, s, _ = torch.linalg.svd(lookup, full_matrices=False)
            rank = min(self.config.drug_dim, u.shape[1], s.shape[0])
            table = torch.zeros(self.config.n_drugs, self.config.drug_dim, dtype=torch.float32)
            table[:, :rank] = u[:, :rank] * s[:rank]
            self.drug_embedding.copy_(table.to(self.drug_embedding.device))

    def _missing_offset(self, avail: Tensor, miss_rate: Tensor) -> Tensor:
        expected = self.expected_blocks.to(device=avail.device, dtype=avail.dtype)
        block_penalty = (
            F.softplus(self.missing_gamma).to(dtype=avail.dtype) * expected * (1.0 - avail)
        ).sum(dim=-1, keepdim=True)
        expected_count = expected.sum().clamp_min(1.0)
        partial = (
            F.softplus(self.partial_gamma).to(dtype=avail.dtype)
            * (miss_rate * expected).sum(dim=-1, keepdim=True)
            / expected_count
        )
        return block_penalty + partial

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        x: Tensor,
        avail: Tensor | None = None,
        miss_rate: Tensor | None = None,
        new_drug_features: Tensor | None = None,
    ) -> dict[str, Any]:
        if x.ndim != 2 or x.shape[1] != self.config.total_input_dim:
            raise ValueError(
                f"x must have shape (B, {self.config.total_input_dim}), got {tuple(x.shape)}"
            )
        batch = x.shape[0]
        n_blocks = len(self.specs)
        if avail is None:
            avail = x.new_ones(batch, n_blocks)
        if miss_rate is None:
            miss_rate = x.new_zeros(batch, n_blocks)
        if avail.shape != (batch, n_blocks) or miss_rate.shape != (batch, n_blocks):
            raise ValueError(f"avail/miss_rate must have shape ({batch}, {n_blocks})")

        block_outputs: list[Tensor] = []
        block_gates: list[Tensor] = []
        selector_info: dict[str, Tensor] | None = None
        for i, spec in enumerate(self.specs):
            block_x = x[:, self.slices[spec.name]]
            if spec.name == "rna" and self.rna_gate is not None:
                block_x, selector_info = self.rna_gate(block_x)
            encoded = self.block_encoders[i](block_x)
            avail_i = avail[:, i : i + 1]
            miss_i = miss_rate[:, i : i + 1]
            present = avail_i > 0.5
            unit = torch.where(
                present, encoded + self.type_embeddings[i], self.missing_tokens[i].expand(batch, -1)
            )
            gate_input = torch.cat([unit, avail_i, miss_i], dim=-1)
            gate = torch.sigmoid(self.block_gates[i](gate_input))
            block_gates.append(gate)
            block_outputs.append(gate * unit)

        meta = torch.cat([avail, miss_rate], dim=-1)
        h = self.fusion_norm(
            torch.stack(block_outputs, dim=1).sum(dim=1) + self.meta_net(meta) + self.null_token
        )
        for block in self.trunk:
            h = block(h)
        h = self.final_norm(h)

        pathways = (
            self.pathway_head(h) if self.pathway_head is not None else h.new_zeros((batch, 0))
        )
        z = self.z_project(h)
        if self.pathway_to_z is not None:
            z = z + self.pathway_to_z(pathways)
        crispr = self.crispr_head(h) if self.crispr_head is not None else h.new_zeros((batch, 0))

        cell_bias = self.cell_bias(h)
        mu = z @ self.drug_embedding.T + self.drug_bias + cell_bias
        sigma_cell = self.sigma_cell(h)
        raw_sigma = (
            sigma_cell @ self.sigma_drug_embedding.T
            + self.sigma_drug_bias
            + self.sigma_cell_bias(h)
        )
        sigma = (
            F.softplus(raw_sigma) + self.config.sigma_min + self._missing_offset(avail, miss_rate)
        )
        raw_block_weights = torch.cat(block_gates, dim=-1)
        block_weights = raw_block_weights / raw_block_weights.sum(dim=-1, keepdim=True).clamp_min(
            1e-6
        )

        outputs: dict[str, Any] = {
            "mu": mu,
            "sigma": sigma,
            "pathway": pathways,
            "crispr": crispr,
            "cell_latent": h,
            "z": z,
            "block_weights": block_weights,
        }

        # Keep selection metadata attached for the training-only sentinel surrogate.
        if selector_info is not None:
            for key, value in selector_info.items():
                outputs[f"selector_{key}"] = value

        if new_drug_features is not None:
            drug = self.encode_drugs(new_drug_features)
            e_new = drug["new_embedding"]
            s_new = drug["new_sigma_embedding"]
            mu_new = z @ e_new.T + drug["new_bias"][None, :] + cell_bias
            raw_new = (
                sigma_cell @ s_new.T + drug["new_sigma_bias"][None, :] + self.sigma_cell_bias(h)
            )
            sigma_new = (
                F.softplus(raw_new) + self.config.sigma_min + self._missing_offset(avail, miss_rate)
            )
            outputs.update(
                {
                    "new_drug_mu": mu_new,
                    "new_drug_sigma": sigma_new,
                    "new_drug_embedding": e_new,
                }
            )
        return outputs
