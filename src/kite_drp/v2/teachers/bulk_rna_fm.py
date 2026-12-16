"""Self-supervised pretraining on unlabeled Pan-Cancer RNA and frozen cohort export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.student_inputs import V2DatasetBundle
from kite_drp.v2.teachers import atomic_output, bf16_enabled, resolve_device, write_summary
from kite_drp.v2.teachers.data_bridge import load_hallmark, resolve_v2_asset_path

UNLABELED = "tcga_pancancer/tcga_pancan_unlabeled_ge.npz"
COHORTS = {
    "external": ("external_cell_inputs.npz", "cell_ids"),
    "tcga": ("tcga_pancancer/tcga_8cancer_clinical.npz", "patient_ids"),
    "ispy2": ("clinical_ispy2/ispy2_clinical.npz", "sample_ids"),
}


def sample_robust_standardize(
    ge: np.ndarray, gene_mask: np.ndarray | None = None, clip: float = 5.0, impute_nan: bool = False
) -> np.ndarray:
    """Select active columns and scale each row independently by its median and IQR."""
    if ge.ndim != 2 or clip <= 0:
        raise ValueError("Expected a samples x genes matrix and positive clip")
    if gene_mask is not None and gene_mask.shape != (ge.shape[1],):
        raise ValueError("Gene mask length mismatch")
    width = ge.shape[1] if gene_mask is None else int(gene_mask.sum())
    if not width:
        raise ValueError("No active genes")
    # Bound percentile scratch memory on the full float16 Pan-Cancer pool.
    result = np.empty((len(ge), width), dtype=np.float32)
    for start in range(0, len(ge), 256):
        block = ge[start : start + 256]
        if gene_mask is not None:
            block = block[:, gene_mask]
        x = block.astype(np.float32)
        finite = np.isfinite(x)
        if not finite.all():
            if not impute_nan:
                raise ValueError("Non-finite expression")
            for i in np.flatnonzero(~finite.all(axis=1)):
                values = x[i, finite[i]]
                x[i, ~finite[i]] = np.median(values) if values.size else 0.0
        q1, median, q3 = np.percentile(x, [25, 50, 75], axis=1, keepdims=True)
        scaled = (x - median) / np.maximum(q3 - q1, 1e-6)
        result[start : start + len(x)] = np.clip(scaled, -clip, clip)
    return result


class _ResidualMLP(nn.Module):
    def __init__(self, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 1024),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class BulkRNAMaskedAutoencoder(nn.Module):
    """Reconstruct hidden expression values and optional Hallmark activities."""

    def __init__(
        self, in_dim: int, latent_dim: int = 256, n_hallmark: int = 0, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim)
        self.mask_token = nn.Parameter(torch.zeros(1))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            _ResidualMLP(dropout),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.GELU(),
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, in_dim),
        )
        self.hallmark_head = nn.Linear(latent_dim, n_hallmark) if n_hallmark else None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a complete standardized batch without random masking."""
        return self.encoder(self.input_norm(x))

    def forward(
        self,
        x: torch.Tensor,
        mask_ratio: float = 0.30,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not 0 <= mask_ratio <= 1:
            raise ValueError("mask_ratio must lie in [0, 1]")
        noise = torch.rand(x.shape, generator=generator, device=x.device)
        mask = noise < mask_ratio
        if mask_ratio > 0:
            # Ensure even tiny synthetic samples contribute to the masked objective.
            mask.scatter_(1, noise.argmin(dim=1, keepdim=True), True)
        z = self.encoder(torch.where(mask, self.mask_token, self.input_norm(x)))
        pred = self.hallmark_head(z) if self.hallmark_head is not None else None
        return self.decoder(z), z, mask, pred


def _stratified_split(cancers: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Allocate 5% proportionally, keeping singleton cancer types in training."""
    rng = np.random.default_rng(seed)
    labels, counts = np.unique(cancers, return_counts=True)
    capacity = counts - 1
    n_val = min(int(np.ceil(len(cancers) * 0.05)), int(capacity.sum()))
    if not n_val:
        raise ValueError("Need at least one cancer type with two samples")
    eligible = capacity > 0
    # Cover every eligible stratum when possible, then fill the largest deficits.
    quotas = eligible.astype(int) if n_val >= eligible.sum() else np.zeros_like(counts)
    target = counts * n_val / counts.sum()
    for _ in range(n_val - int(quotas.sum())):
        quotas[np.argmax(np.where(quotas < capacity, target - quotas, -np.inf))] += 1
    val = np.concatenate(
        [
            rng.permutation(np.flatnonzero(cancers == label))[:n]
            for label, n in zip(labels, quotas, strict=True)
        ]
    )
    return np.setdiff1d(np.arange(len(cancers)), val), val


def train_bulk_rna_fm(
    tcga_path: str | Path,
    out_dir: str | Path,
    *,
    hallmark_path: str | Path | None = None,
    epochs: int = 120,
    batch_size: int = 256,
    latent_dim: int = 256,
    device: str = "auto",
    seed: int = 42,
    mask_ratio: float = 0.30,
    lr: float = 3e-4,
    patience: int = 12,
    hallmark_weight: float = 0.1,
) -> Path:
    """Fit only the Stage 2 unlabeled pool and publish the best validation state."""
    if min(epochs, batch_size, latent_dim, patience) < 1 or not 0 < mask_ratio <= 1:
        raise ValueError("Invalid training configuration")
    with np.load(tcga_path) as data:
        if set(data.files) != {"patient_ids", "cancer_types", "ge", "ge_genes"}:
            raise ValueError("Expected only the unlabeled TCGA expression schema")
        ge = data["ge"]
        genes = data["ge_genes"].astype(str).tolist()
        cancers = data["cancer_types"].astype(str)
        patients = data["patient_ids"].astype(str)
    if (
        ge.shape != (len(patients), len(genes))
        or cancers.shape != (len(ge),)
        or len(np.unique(patients)) != len(ge)
        or not np.isfinite(ge).all()
    ):
        raise ValueError("Invalid TCGA expression, patient IDs or cancer types")
    train, val = _stratified_split(cancers, seed)
    # For finite values, unequal extrema are equivalent to nonzero variance.
    active = ge.max(axis=0) > ge.min(axis=0)
    x = torch.from_numpy(sample_robust_standardize(ge, active))
    del ge
    targets = None
    names: list[str] = []
    if hallmark_path is not None:
        weights, names = load_hallmark(Path(hallmark_path), genes)
        targets = x @ torch.from_numpy(weights[:, active].T)

    torch.manual_seed(seed)
    dev = resolve_device(device)
    amp = bf16_enabled(dev)
    config = {"in_dim": x.shape[1], "latent_dim": latent_dim, "n_hallmark": len(names)}
    model = BulkRNAMaskedAutoencoder(**config).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    best_mse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}

    def run_epoch(indices: np.ndarray, training: bool) -> float:
        model.train(training)
        # Reuse identical validation masks across epochs for early stopping.
        generator = None if training else torch.Generator(device=dev).manual_seed(seed)
        totals = torch.zeros(2, dtype=torch.float64, device=dev)
        for start in range(0, len(indices), batch_size):
            rows = indices[start : start + batch_size]
            batch = x[rows].to(dev)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    recon, _, mask, predicted = model(batch, mask_ratio, generator=generator)
                squared = ((recon.float() - batch).square() * mask).sum()
                count = mask.sum()
                loss = squared / count
                if training and predicted is not None and targets is not None:
                    loss = loss + hallmark_weight * F.mse_loss(
                        predicted.float(), targets[rows].to(dev)
                    )
                if training:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
            totals[0] += squared.detach()
            totals[1] += count
        return float(totals[0] / totals[1])

    for epoch in range(1, epochs + 1):
        train_mse = run_epoch(rng.permutation(train), True)
        val_mse = run_epoch(val, False)
        if not np.isfinite([train_mse, val_mse]).all():
            raise FloatingPointError("Non-finite reconstruction error")
        history.append({"train_mse": train_mse, "val_mse": val_mse})
        scheduler.step()
        if val_mse < best_mse:
            best_epoch, best_mse = epoch, val_mse
            best_state = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break

    checkpoint = Path(out_dir) / "bulk_rna_fm_encoder.pt"
    with atomic_output(checkpoint) as stream:
        torch.save(
            {
                "active_gene_mask": torch.from_numpy(active),
                "ge_genes": genes,
                "config": config,
                "state_dict": best_state,
                "history": history,
                "best_epoch": best_epoch,
                "seed": seed,
                "mask_ratio": mask_ratio,
                "train_idx": train.tolist(),
                "val_idx": val.tolist(),
                "hallmark_names": names,
                "tcga_sha256": sha256_file(tcga_path),
                "hallmark_sha256": sha256_file(hallmark_path) if hallmark_path else None,
            },
            stream,
        )
    return checkpoint


def _load_frozen(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[BulkRNAMaskedAutoencoder, dict[str, Any]]:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = BulkRNAMaskedAutoencoder(**state["config"])
    model.load_state_dict(state.pop("state_dict"))
    return model.requires_grad_(False).eval().to(device), state


@torch.inference_mode()
def _infer(
    model: BulkRNAMaskedAutoencoder,
    state: dict[str, Any],
    ge: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    active = state["active_gene_mask"].numpy()
    x = torch.from_numpy(sample_robust_standardize(ge, active, impute_nan=True))
    result = np.empty((len(x), state["config"]["latent_dim"]), dtype=np.float32)
    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size].to(device)
        result[start : start + len(batch)] = model.encode(batch).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite bulk RNA embedding")
    return result


def infer_bulk_rna_embeddings(
    checkpoint_path: str | Path, ge_matrix: np.ndarray, batch_size: int = 256, device: str = "auto"
) -> np.ndarray:
    """Infer frozen embeddings from raw rows in the checkpoint's full gene order."""
    dev = resolve_device(device)
    model, state = _load_frozen(checkpoint_path, dev)
    return _infer(model, state, ge_matrix, batch_size, dev)


def export_all_cohort_embeddings(
    checkpoint_path: str | Path,
    bundle: V2DatasetBundle,
    out_dir: str | Path,
    *,
    v2_data_dir: str | Path = "data/processed/v2",
    local_v2_dir: str | Path | None = None,
    batch_size: int = 256,
    device: str = "auto",
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export each available cohort with its native IDs in unmodified row order."""
    dev = resolve_device(device)
    model, state = _load_frozen(checkpoint_path, dev)
    arrays: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}

    def add(name: str, ids: np.ndarray, ge: np.ndarray, genes: list[str]) -> None:
        if genes != state["ge_genes"]:
            raise ValueError(f"{name}: gene order mismatch")
        if ids.shape != (len(ge),) or len(np.unique(ids)) != len(ge):
            raise ValueError(f"{name}: invalid sample IDs")
        arrays[f"{name}_ids"] = ids
        arrays[f"{name}_embeddings"] = _infer(model, state, ge, batch_size, dev)
        counts[name] = len(ids)

    add("gdsc2", np.asarray(bundle.cell_ids), bundle.ge, bundle.ge_genes)
    for name, (relpath, id_key) in COHORTS.items():
        path = resolve_v2_asset_path(relpath, v2_data_dir, local_v2_dir)
        if path is not None:
            with np.load(path) as data:
                add(name, data[id_key].astype(str), data["ge"], data["ge_genes"].tolist())

    dest = Path(out_dir) / "bulk_rna_cell_embs.npz"
    with atomic_output(dest) as stream:
        np.savez_compressed(stream, **arrays)
    summary = {
        "path": dest.as_posix(),
        "sha256": sha256_file(dest),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "cohorts": counts,
        "config": state["config"],
        "best_epoch": state["best_epoch"],
        "best_val_mse": state["history"][state["best_epoch"] - 1]["val_mse"],
        "tcga_sha256": state["tcga_sha256"],
        "hallmark_sha256": state["hallmark_sha256"],
        "provenance": provenance or {},
    }
    write_summary(dest.with_name("bulk_rna_fm_summary.json"), summary)
    return summary
