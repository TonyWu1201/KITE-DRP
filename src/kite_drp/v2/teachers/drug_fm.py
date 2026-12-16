"""Build label-free drug embeddings in the original M-716 compound order."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.teachers import atomic_output, bf16_enabled, resolve_device, write_summary

MODEL_CANDIDATES = ("DeepChem/ChemBERTa-77M-MTR", "seyonec/ChemBERTa-zinc-base-v1")


def _project(features: csr_matrix, width: int) -> np.ndarray:
    """Project sparse rows, zero-padding small datasets to a stable output width."""
    n, p = features.shape
    result = np.zeros((n, width), dtype=np.float64)
    if not features.nnz:
        return result
    if min(n, p) == 1:
        result[:, 0] = np.sqrt(features.multiply(features).sum(axis=1)).A1
    else:
        svd = TruncatedSVD(n_components=min(n, p, width), random_state=42)
        # Explained variance ratios are undefined for identical input rows.
        with np.errstate(divide="ignore", invalid="ignore"):
            result[:, : svd.n_components] = svd.fit_transform(features)
    return result


@torch.inference_mode()
def _encode_hf(
    smiles: list[str],
    model_name: str,
    device: torch.device,
    batch_size: int,
    local_files_only: bool = False,
) -> np.ndarray:
    """Pool non-padding tokens from a ChemBERTa checkpoint."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = (
        AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(device).eval()
    )
    rows: list[np.ndarray] = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_enabled(device)):
        for start in range(0, len(smiles), batch_size):
            tokens = tokenizer(
                smiles[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in tokens.items()}
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            rows.append(pooled.cpu().numpy())
    return np.concatenate(rows)


def _encode_smiles(
    smiles: list[str],
    model_candidates: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    encoder_fn: Callable[[list[str]], np.ndarray] | None,
    allow_fallback: bool,
    local_files_only: bool = False,
) -> tuple[np.ndarray, str, str | None]:
    """Try encoders in priority order, retaining a record of failed candidates."""
    failures: list[str] = []
    if not smiles:
        failures.append("No valid SMILES")
    elif encoder_fn is not None:
        return np.asarray(encoder_fn(smiles), dtype=np.float32), "encoder_fn", None
    else:
        for name in model_candidates:
            try:
                vectors = _encode_hf(smiles, name, device, batch_size, local_files_only)
                if not np.isfinite(vectors).all():
                    raise FloatingPointError("Non-finite model output")
                return vectors, name, "; ".join(failures) or None
            except Exception as exc:
                failures.append(f"{name}: {type(exc).__name__}")
    reason = "; ".join(failures) or "No model candidates"
    if not allow_fallback:
        raise RuntimeError(f"Could not extract ChemBERTa embeddings: {reason}")
    if smiles:
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False)
        vectors = _project(tfidf.fit_transform(smiles), 128)
    else:
        vectors = np.empty((0, 128))
    return vectors, "smiles_ngram_svd", reason


def extract_drug_fm_embeddings(
    drug_features_path: str | Path,
    out_dir: str | Path,
    *,
    device: str = "auto",
    batch_size: int = 32,
    encoder_fn: Callable[[list[str]], np.ndarray] | None = None,
    allow_fallback: bool = True,
    local_files_only: bool = False,
    n_target_svd: int = 64,
    model_candidates: tuple[str, ...] = MODEL_CANDIDATES,
) -> dict[str, Any]:
    """Write SMILES, Morgan and direct-target features, returning artifact provenance.

    Only valid SMILES are encoded. Missing rows have a zero SMILES vector. The
    target gene indices for drug i occupy the slice from target_gene_indptr[i]
    up to target_gene_indptr[i + 1] in target_gene_indices (CSR convention).
    """
    if batch_size < 1 or n_target_svd < 1:
        raise ValueError("batch_size and n_target_svd must be positive")
    input_sha256 = sha256_file(drug_features_path)
    with np.load(drug_features_path) as data:
        ids = data["compound_uid"].astype(str)
        smiles = np.char.strip(data["smiles"].astype(str))
        present = data["has_smiles"].astype(bool)
        morgan = data["morgan"].astype(np.float32)
        genes = data["target_genes"].astype(str)
        targets = data["targets"]
    n = len(ids)
    if ids.ndim != 1 or not n or len(np.unique(ids)) != n:
        raise ValueError("Expected nonempty, unique compound IDs")
    if smiles.shape != ids.shape or present.shape != ids.shape:
        raise ValueError("Misaligned SMILES or presence mask")
    if genes.ndim != 1 or targets.shape != (n, len(genes)):
        raise ValueError("Misaligned drug targets")
    if morgan.ndim != 2 or len(morgan) != n:
        raise ValueError("Misaligned Morgan fingerprints")
    if not np.isfinite(morgan).all() or not np.isfinite(targets).all():
        raise ValueError("Non-finite drug features")

    present &= smiles != ""
    vectors, backend, reason = _encode_smiles(
        smiles[present].tolist(),
        model_candidates,
        resolve_device(device),
        batch_size,
        encoder_fn,
        allow_fallback,
        local_files_only,
    )
    if vectors.ndim != 2 or len(vectors) != present.sum() or vectors.shape[1] == 0:
        raise ValueError("Expected one embedding per valid SMILES")
    chemberta = np.zeros((n, vectors.shape[1]), dtype=np.float32)
    chemberta[present] = vectors
    chemberta_norm = normalize(chemberta)
    morgan_norm = normalize(morgan)

    # Zero columns carry no DTI information. Keep original indices for downstream GE joins.
    dti = csr_matrix(targets, dtype=np.float64)
    projected = _project(dti[:, np.unique(dti.indices)], n_target_svd)
    projected -= projected.mean(axis=0)
    scale = projected.std(axis=0)
    dti_svd = np.divide(projected, scale, out=np.zeros_like(projected), where=scale > 1e-8).astype(
        np.float32
    )
    fused = np.concatenate([chemberta_norm, 0.5 * morgan_norm, 0.5 * dti_svd], axis=1)
    if not np.isfinite(fused).all():
        raise ValueError("Non-finite fused embeddings")

    path = Path(out_dir) / "drug_fm_embeddings.npz"
    with atomic_output(path) as fh:
        np.savez_compressed(
            fh,
            compound_uid=ids,
            has_smiles=present,
            chemberta_norm=chemberta_norm,
            morgan_norm=morgan_norm,
            dti_svd=dti_svd,
            drug_fused=fused,
            target_genes=genes,
            target_gene_indices=dti.indices,
            target_gene_indptr=dti.indptr,
        )
    summary = {
        "path": path.as_posix(),
        "sha256": sha256_file(path),
        "input_sha256": input_sha256,
        "backend": backend,
        "fallback_reason": reason,
        "n_drugs": n,
        "n_smiles": int(present.sum()),
        "smiles_dim": chemberta.shape[1],
        "n_target_svd": n_target_svd,
        "fused_dim": fused.shape[1],
    }
    write_summary(path.with_name("drug_fm_summary.json"), summary)
    return summary
