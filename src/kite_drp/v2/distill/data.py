"""Fold-safe Stage 4 data adapters for Stage 3 OOF caches and low-cost student blocks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.student_inputs import V2DatasetBundle
from kite_drp.v2.teachers.data_bridge import FoldSplit


@dataclass(frozen=True)
class OFFFoldCache:
    """Verified Stage 3 OOF cache for one outer fold, arrays aligned to train_idx."""

    fold_name: str
    protocol: str
    seed: int
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_cell_ids: list[str]
    val_cell_ids: list[str]
    test_cell_ids: list[str]
    drug_ids: list[str]
    drug_ref_mean: np.ndarray
    drug_ref_std: np.ndarray
    drug_lookup_table: np.ndarray
    oof_pred_super: np.ndarray
    oof_std_super: np.ndarray
    oof_cell_latent: np.ndarray
    hallmark: np.ndarray
    crispr: np.ndarray
    crispr_mask: np.ndarray
    val_pred_super: np.ndarray
    val_std_super: np.ndarray
    val_cell_latent: np.ndarray
    hallmark_val: np.ndarray
    crispr_val: np.ndarray
    crispr_mask_val: np.ndarray
    test_pred_super: np.ndarray
    test_std_super: np.ndarray
    test_cell_latent: np.ndarray
    hallmark_test: np.ndarray
    crispr_test: np.ndarray
    crispr_mask_test: np.ndarray
    run_contract: dict[str, Any]
    sha256: str
    path: Path


@dataclass(frozen=True)
class BlockInputs:
    """Flat student input matrix plus block masks."""

    x: np.ndarray
    avail: np.ndarray
    miss_rate: np.ndarray
    block_names: tuple[str, ...]
    slices: dict[str, slice]
    rna_gene_indices: np.ndarray | None

    @property
    def n_blocks(self) -> int:
        return len(self.block_names)


def _get(npz: Any, key: str) -> np.ndarray:
    if key not in npz.files:
        raise ValueError(f"OOF cache missing required key: {key}")
    return np.asarray(npz[key])


def load_oof_fold_cache(
    path: str | Path,
    fold: FoldSplit,
    bundle: V2DatasetBundle,
    *,
    expected_sha256: str | None = None,
) -> OFFFoldCache:
    """Load and fail-closed audit one Stage 3 ``.npz`` cache."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Stage 3 OOF cache not found: {path}")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"OOF cache SHA-256 mismatch for {path}")
    with np.load(path, allow_pickle=False) as npz:
        audit_ok = (
            "leakage_audit_passed" in npz.files and bool(npz["leakage_audit_passed"].item()) is True
        )
        if not audit_ok:
            raise ValueError(f"OOF cache lacks passed leakage audit: {path}")
        if "run_contract_json" not in npz.files:
            raise ValueError(f"OOF cache lacks run_contract_json: {path}")
        contract = json.loads(str(npz["run_contract_json"].item()))
        for key, expected in (
            ("protocol", fold.protocol),
            ("seed", int(fold.seed)),
            ("fold", int(fold.fold_id)),
        ):
            if key in contract and contract[key] != expected:
                raise ValueError(
                    f"OOF contract mismatch for {path}: {key}={contract[key]!r}, "
                    f"expected {expected!r}"
                )
        train_idx = _get(npz, "train_idx").astype(np.int64)
        val_idx = _get(npz, "val_idx").astype(np.int64)
        test_idx = _get(npz, "test_idx").astype(np.int64)
        for name, got, expected in (
            ("train_idx", train_idx, fold.train_idx),
            ("val_idx", val_idx, fold.val_idx),
            ("test_idx", test_idx, fold.test_idx),
        ):
            if not np.array_equal(got, expected):
                raise ValueError(f"OOF cache {name} does not match locked split {fold.fold_name}")
        cells = np.asarray(bundle.cell_ids)
        for name, expected_ids in (
            ("train_cell_ids", cells[train_idx].tolist()),
            ("val_cell_ids", cells[val_idx].tolist()),
            ("test_cell_ids", cells[test_idx].tolist()),
        ):
            got_ids = [str(x) for x in _get(npz, name).tolist()]
            if got_ids != expected_ids:
                raise ValueError(f"OOF cache {name} order mismatch for {fold.fold_name}")
        drug_ids = [str(x) for x in _get(npz, "drug_ids").tolist()]
        if drug_ids != list(bundle.drug_ids):
            raise ValueError("OOF drug_ids order mismatch with GDSC2 bundle")
        coverage = _get(npz, "oof_coverage")
        if coverage.shape != (len(train_idx),) or not np.all(coverage == 1):
            raise ValueError("OOF cache requires exact one-fold OOF coverage for every train cell")

        n_train, n_val, n_test = len(train_idx), len(val_idx), len(test_idx)
        n_drugs = len(bundle.drug_ids)
        ref_mean = _get(npz, "drug_ref_mean").astype(np.float32)
        ref_std = _get(npz, "drug_ref_std").astype(np.float32)
        if ref_mean.shape != (n_drugs,) or ref_std.shape != (n_drugs,):
            raise ValueError("Invalid drug reference shapes")
        if (
            not np.isfinite(ref_mean).all()
            or not np.isfinite(ref_std).all()
            or (ref_std <= 0).any()
        ):
            raise ValueError("Invalid drug reference values")
        lookup = _get(npz, "drug_lookup_table").astype(np.float32)
        if lookup.ndim != 2 or lookup.shape[0] != n_drugs or not np.isfinite(lookup).all():
            raise ValueError("Invalid drug_lookup_table")

        def pred(part: str, n_rows: int, *, std: bool = False) -> np.ndarray:
            suffix = "std_super" if std else "pred_super"
            key = f"oof_{suffix}" if part == "train" else f"{part}_{suffix}"
            arr = _get(npz, key).astype(np.float32)
            if arr.shape != (n_rows, n_drugs):
                raise ValueError(f"Invalid {key} shape {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite {key}")
            if std and np.any(arr <= 0):
                raise ValueError(f"Non-positive {key}")
            return arr

        def latent(part: str, n_rows: int) -> np.ndarray:
            key = "oof_cell_latent" if part == "train" else f"{part}_cell_latent"
            arr = _get(npz, key).astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] != n_rows or not np.isfinite(arr).all():
                raise ValueError(f"Invalid {key}")
            return arr

        def bio(name: str, part: str, n_rows: int, *, mask: bool = False) -> np.ndarray:
            key = f"{name}_{part}"
            arr = _get(npz, key)
            if mask:
                arr = arr.astype(bool)
                if arr.shape[0] != n_rows:
                    raise ValueError(f"Invalid {key} row count")
                return arr
            arr = arr.astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] != n_rows or not np.isfinite(arr).all():
                raise ValueError(f"Invalid {key}")
            return arr

        return OFFFoldCache(
            fold_name=fold.fold_name,
            protocol=fold.protocol,
            seed=int(fold.seed),
            fold_id=int(fold.fold_id),
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            train_cell_ids=[str(x) for x in _get(npz, "train_cell_ids").tolist()],
            val_cell_ids=[str(x) for x in _get(npz, "val_cell_ids").tolist()],
            test_cell_ids=[str(x) for x in _get(npz, "test_cell_ids").tolist()],
            drug_ids=drug_ids,
            drug_ref_mean=ref_mean,
            drug_ref_std=ref_std,
            drug_lookup_table=lookup,
            oof_pred_super=pred("train", n_train),
            oof_std_super=pred("train", n_train, std=True),
            oof_cell_latent=latent("train", n_train),
            hallmark=bio("hallmark", "train", n_train),
            crispr=bio("crispr", "train", n_train),
            crispr_mask=bio("crispr_mask", "train", n_train, mask=True),
            val_pred_super=pred("val", n_val),
            val_std_super=pred("val", n_val, std=True),
            val_cell_latent=latent("val", n_val),
            hallmark_val=bio("hallmark", "val", n_val),
            crispr_val=bio("crispr", "val", n_val),
            crispr_mask_val=bio("crispr_mask", "val", n_val, mask=True),
            test_pred_super=pred("test", n_test),
            test_std_super=pred("test", n_test, std=True),
            test_cell_latent=latent("test", n_test),
            hallmark_test=bio("hallmark", "test", n_test),
            crispr_test=bio("crispr", "test", n_test),
            crispr_mask_test=bio("crispr_mask", "test", n_test, mask=True),
            run_contract=contract,
            sha256=digest,
            path=path,
        )


def cache_positions(cache: OFFFoldCache, global_train_indices: np.ndarray) -> np.ndarray:
    """Map global cell indices inside outer train to row positions of OOF cache arrays."""
    lookup = {int(cell): pos for pos, cell in enumerate(cache.train_idx.tolist())}
    missing = [int(i) for i in global_train_indices if int(i) not in lookup]
    if missing:
        raise ValueError(f"Indices are outside the outer training fold: {missing[:5]}")
    return np.asarray([lookup[int(i)] for i in global_train_indices], dtype=np.int64)


def oof_targets_at(cache: OFFFoldCache, global_train_indices: np.ndarray) -> dict[str, np.ndarray]:
    """Slice only training-fold OOF targets; never touches val/test teacher arrays."""
    pos = cache_positions(cache, global_train_indices)
    return {
        "teacher_mu": cache.oof_pred_super[pos],
        "teacher_std": cache.oof_std_super[pos],
        "teacher_latent": cache.oof_cell_latent[pos],
        "hallmark": cache.hallmark[pos],
        "crispr": cache.crispr[pos],
        "crispr_mask": cache.crispr_mask[pos],
    }


def split_internal_calibration(
    train_idx: np.ndarray,
    groups: np.ndarray | list[str],
    *,
    cal_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Group-disjoint fit/calibration split strictly inside the outer training fold."""
    train_idx = np.asarray(train_idx, dtype=np.int64)
    group_arr = np.asarray(groups, dtype=object)
    if len(train_idx) < 6:
        raise ValueError("Need at least 6 outer-train cells for an internal fit/cal split")
    if not 0.05 <= cal_fraction <= 0.4:
        raise ValueError("cal_fraction must be in [0.05, 0.4]")
    unique_groups = np.unique(group_arr[train_idx])
    if len(unique_groups) >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=cal_fraction, random_state=seed)
        fit_rel, cal_rel = next(splitter.split(train_idx, groups=group_arr[train_idx]))
        fit_idx, cal_idx = train_idx[fit_rel], train_idx[cal_rel]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(train_idx)
        n_cal = max(2, int(round(len(train_idx) * cal_fraction)))
        cal_idx, fit_idx = perm[:n_cal], perm[n_cal:]
    if len(fit_idx) < 4 or len(cal_idx) < 2:
        raise ValueError("Internal calibration split is too small")
    return np.sort(fit_idx).astype(np.int64), np.sort(cal_idx).astype(np.int64)


def _standardize_block(
    values: np.ndarray,
    train_idx: np.ndarray,
    *,
    clip_quantiles: tuple[float, float] | None = None,
    clip_z: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return z-scored block and feature-valid mask; all stats use train_idx only."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Block values must be 2D")
    valid = np.isfinite(arr)
    work = np.where(valid, arr, np.nan)
    if clip_quantiles is not None:
        lo_q, hi_q = clip_quantiles
        train_vals = work[train_idx]
        if np.any(np.isfinite(train_vals)):
            lo = np.nanquantile(train_vals, lo_q, axis=0)
            hi = np.nanquantile(train_vals, hi_q, axis=0)
            work = np.clip(work, lo, hi)
    train_work = work[train_idx]
    finite_train = np.isfinite(train_work)
    count = finite_train.sum(axis=0)
    sums = np.where(finite_train, train_work, 0.0).sum(axis=0)
    mean = np.divide(sums, count, out=np.zeros_like(sums), where=count > 0)
    centered = work - mean
    sq_sum = np.where(finite_train, (train_work - mean) ** 2, 0.0).sum(axis=0)
    var = np.divide(sq_sum, np.maximum(count - 1, 1), out=np.ones_like(sq_sum), where=count > 1)
    std = np.sqrt(np.maximum(var, 0.0))
    good = std > 1e-6
    safe_std = np.where(good, std, 1.0)
    out = np.divide(centered, safe_std, out=np.zeros_like(centered), where=valid)
    out = np.where(valid & good, np.clip(out, -clip_z, clip_z), 0.0)
    return out.astype(np.float32), valid


def _binary_block(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(arr)
    out = np.where(valid, (arr > 0.5).astype(np.float32), 0.0)
    return out, valid


def zscore_gene_matrix(
    ge: np.ndarray,
    train_idx: np.ndarray,
    *,
    clip_z: float = 8.0,
) -> np.ndarray:
    """Fold-safe per-gene standardization used by sentinel selection and RNA blocks."""
    out, _ = _standardize_block(ge, train_idx, clip_z=clip_z)
    return out


def build_fold_block_inputs(
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    *,
    rna_gene_indices: np.ndarray | list[int] | None = None,
    clip_z: float = 8.0,
) -> BlockInputs:
    """Build [MUT | CNA | TMB | LIN | RNA] blocks using only outer-train statistics."""
    n = len(bundle.cell_ids)
    mut, mut_valid = _binary_block(bundle.panel_mu)
    cna, cna_valid = _standardize_block(
        bundle.panel_cna, train_idx, clip_quantiles=(0.01, 0.99), clip_z=clip_z
    )
    tmb_raw = np.log1p(np.clip(np.asarray(bundle.mut_burden, dtype=np.float32), 0.0, None))
    tmb, tmb_valid = _standardize_block(tmb_raw, train_idx, clip_z=clip_z)
    lin_raw = np.asarray(bundle.lineage_onehot, dtype=np.float32)
    lin_valid = np.isfinite(lin_raw)
    lin = np.where(lin_valid, lin_raw, 0.0).astype(np.float32)

    blocks: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("mut", mut, mut_valid),
        ("cna", cna, cna_valid),
        ("tmb", tmb, tmb_valid),
        ("lineage", lin, lin_valid),
    ]
    rna_idx: np.ndarray | None = None
    if rna_gene_indices is not None:
        rna_idx = np.asarray(rna_gene_indices, dtype=np.int64)
        if rna_idx.ndim != 1 or len(rna_idx) == 0:
            raise ValueError("rna_gene_indices must be a non-empty 1D array")
        if rna_idx.min() < 0 or rna_idx.max() >= len(bundle.ge_genes):
            raise ValueError("rna_gene_indices out of range")
        rna_raw = np.asarray(bundle.ge, dtype=np.float32)[:, rna_idx]
        rna, rna_valid = _standardize_block(rna_raw, train_idx, clip_z=clip_z)
        blocks.append(("rna", rna, rna_valid))

    x_parts: list[np.ndarray] = []
    avail_cols: list[np.ndarray] = []
    miss_cols: list[np.ndarray] = []
    slices: dict[str, slice] = {}
    offset = 0
    for name, values, valid in blocks:
        width = values.shape[1]
        slices[name] = slice(offset, offset + width)
        offset += width
        # Per-cell feature missing rate; any invalid feature contributes.
        miss = 1.0 - valid.mean(axis=1, dtype=np.float64)
        miss = np.clip(miss, 0.0, 1.0).astype(np.float32)
        x_parts.append(values.astype(np.float32, copy=False))
        miss_cols.append(miss)
        avail_cols.append((miss < 1.0 - 1e-6).astype(np.float32))
    x = np.concatenate(x_parts, axis=1).astype(np.float32)
    avail = np.stack(avail_cols, axis=1).astype(np.float32)
    miss_rate = np.stack(miss_cols, axis=1).astype(np.float32)
    if x.shape != (n, offset) or avail.shape != (n, len(blocks)):
        raise ValueError("Unexpected block input shapes")
    return BlockInputs(
        x=x,
        avail=avail,
        miss_rate=miss_rate,
        block_names=tuple(name for name, _, _ in blocks),
        slices=slices,
        rna_gene_indices=rna_idx,
    )


def apply_block_dropout(
    x: np.ndarray,
    avail: np.ndarray,
    miss_rate: np.ndarray,
    blocks: BlockInputs,
    drop_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-fill dropped blocks and mark them unavailable; does not mutate inputs."""
    x_out = np.array(x, copy=True)
    avail_out = np.array(avail, copy=True)
    miss_out = np.array(miss_rate, copy=True)
    drop = np.asarray(drop_mask, dtype=bool)
    if drop.shape != avail.shape:
        raise ValueError(f"drop_mask must have shape {avail.shape}")
    for col, name in enumerate(blocks.block_names):
        dropped = drop[:, col]
        if np.any(dropped):
            x_out[
                np.ix_(dropped, np.arange(blocks.slices[name].start, blocks.slices[name].stop))
            ] = 0.0
            avail_out[dropped, col] = 0.0
            miss_out[dropped, col] = 1.0
    return x_out, avail_out, miss_out


def sample_modality_dropout(
    batch_size: int,
    n_blocks: int,
    probabilities: tuple[float, ...] | list[float],
    *,
    rng: np.random.Generator,
    allow_all_missing: float = 0.03,
) -> np.ndarray:
    """Sample independent block-drop indicators; ensures not all-missing most of the time."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (n_blocks,) or (probs < 0).any() or (probs > 1).any():
        raise ValueError(f"probabilities must be {n_blocks} values in [0, 1]")
    drop = rng.random((batch_size, n_blocks)) < probs[None, :]
    all_missing = drop.all(axis=1)
    if np.any(all_missing):
        keep = rng.random(int(all_missing.sum())) >= allow_all_missing
        rows = np.flatnonzero(all_missing)
        for row, should_keep in zip(rows.tolist(), keep.tolist(), strict=True):
            if should_keep:
                drop[row, int(rng.integers(0, n_blocks))] = False
    return drop
