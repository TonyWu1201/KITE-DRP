"""Join locked Stage 2 assets to M-716 without admitting external holdout rows."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kite_drp.v2.contracts import (
    assert_disjoint_sets,
    assert_holdout_untouched,
    sha256_file,
    sha256_strings,
)
from kite_drp.v2.student_inputs import V2DatasetBundle, load_v2_bundle


@dataclass(frozen=True)
class FoldSplit:
    """Bundle row indices and provenance of a single cell split."""

    protocol: str
    seed: int
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    fold_name: str
    split_sha256: str


@dataclass(frozen=True)
class Stage3Assets:
    """Aligned teacher inputs. The bundle's source groups are canonical here."""

    bundle: V2DatasetBundle
    canonical_source_groups: list[str]
    hallmark_weights: np.ndarray | None
    hallmark_names: list[str] | None
    crispr_scores: np.ndarray | None
    crispr_mask: np.ndarray | None
    crispr_genes: list[str] | None
    ctrp_augment: pd.DataFrame | None
    prism_augment: pd.DataFrame | None
    holdout_lock: dict[str, Any]
    drug_smiles: list[str]
    drug_target_gene_indices: list[np.ndarray]


_CONFIG = Path(__file__).resolve().parents[4] / "configs/v2"
_META_ROOTS = (_CONFIG / "stage3_meta", _CONFIG / "stage2_meta")
_MIRRORS = {
    "gdsc2_master.parquet": "gdsc2_canonical_groups.json",
    "ctrpv2_train_augment.parquet": "ctrpv2_train_augment.csv.gz",
    "prism_train_augment.parquet": "prism_train_augment.csv.gz",
}


def resolve_v2_asset_path(
    relpath: str | Path,
    v2_data_dir: str | Path,
    local_v2_dir: str | Path | None = None,
) -> Path | None:
    """Prefer the supplied root, supporting both Stage 2 subfolders and flat copies."""
    rel = Path(relpath)
    names = [rel] if rel.parent == Path(".") else [rel, Path(rel.name)]
    if rel.name in _MIRRORS:
        names.append(Path(_MIRRORS[rel.name]))
    for root in (v2_data_dir, local_v2_dir or "data/processed/v2", *_META_ROOTS):
        for name in names:
            path = Path(root) / name
            if not path.is_file():
                continue
            # An unmaterialized Git LFS pointer is text, not an asset.
            if path.stat().st_size <= 1024:
                with path.open("rb") as stream:
                    if stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
                        continue
            return path
    return None


def load_hallmark(path: Path, genes: list[str]) -> tuple[np.ndarray, list[str]]:
    """Check pathway orientation and gene order against the expression axis."""
    with np.load(path) as data:
        weights = data["weights"].astype(np.float32)
        names = data["pathway_names"].astype(str).tolist()
        if "genes" in data and data["genes"].tolist() != genes:
            raise ValueError("Hallmark gene order mismatch")
        if weights.shape != (len(names), len(genes)) or not np.isfinite(weights).all():
            raise ValueError("Invalid Hallmark weights")
        return weights, names


def _load_lock(path: Path) -> dict[str, Any]:
    lock = json.loads(path.read_text(encoding="utf-8"))
    for key, digest in (
        ("holdout_cell_ids", "holdout_cells_hash"),
        ("holdout_source_groups", "holdout_source_groups_hash"),
    ):
        if not isinstance(lock.get(key), list) or not lock[key]:
            raise ValueError(f"Missing or empty {key} in external holdout lock")
        if digest in lock and sha256_strings(lock[key]) != lock[digest]:
            raise ValueError(f"External holdout lock hash mismatch: {digest}")
    return lock


def _canonical_groups(master_path: Path | None, bundle: V2DatasetBundle) -> list[str]:
    if master_path is None:
        return bundle.cell_source_groups
    cols = ["cell_line_uid", "canonical_source_group"]
    if master_path.suffix == ".json":
        mapping = json.loads(master_path.read_text(encoding="utf-8"))
        master = pd.DataFrame(mapping.items(), columns=cols)
    else:
        master = pd.read_parquet(master_path, columns=cols).drop_duplicates()
    if master.isna().any().any() or master["cell_line_uid"].duplicated().any():
        raise ValueError("Missing or ambiguous canonical source group in GDSC2 master")
    groups = master.set_index(cols[0])[cols[1]].reindex(bundle.cell_ids)
    if groups.isna().any() or groups.eq("").any():
        raise ValueError("GDSC2 master does not cover all bundle cells")
    return groups.astype(str).tolist()


def load_stage3_assets(
    processed_dir: str | Path = "data/processed",
    v2_data_dir: str | Path = "data/processed/v2",
    local_v2_dir: str | Path | None = None,
    *,
    require_hallmark: bool = False,
    require_crispr: bool = False,
    require_augment: bool = False,
    frozen_mirrors: bool = False,
) -> Stage3Assets:
    """Require a holdout lock even for partial builds. Never load holdout labels."""
    root = Path(processed_dir)

    def asset(name: str, required: bool = False) -> Path | None:
        if frozen_mirrors and (name in _MIRRORS or name == "external_holdout_lock.json"):
            # A Drive folder can contain older Stage 2 tables. An explicit,
            # versioned mirror takes precedence over every external copy.
            if name in _MIRRORS:
                mirror = _CONFIG / "stage3_meta" / _MIRRORS[name]
            else:
                mirror = _CONFIG / "stage2_meta" / name
            if not mirror.is_file():
                raise FileNotFoundError(mirror)
            return mirror
        path = resolve_v2_asset_path(name, v2_data_dir, local_v2_dir or root / "v2")
        if required and path is None:
            raise FileNotFoundError(name)
        return path

    lock_path = asset("external_holdout_lock.json")
    if lock_path is None:
        raise FileNotFoundError("external_holdout_lock.json")
    lock = _load_lock(lock_path)
    bundle = load_v2_bundle(root)
    groups = _canonical_groups(asset("gdsc2_master.parquet"), bundle)
    assert_holdout_untouched(bundle.cell_ids, groups, lock)
    if (
        "gdsc2_source_groups_hash" in lock
        and sha256_strings(groups) != lock["gdsc2_source_groups_hash"]
    ):
        raise ValueError("GDSC2 source groups do not match the external lock")
    bundle = replace(bundle, cell_source_groups=groups)
    group_by_cell = dict(zip(bundle.cell_ids, groups, strict=True))

    def augment(name: str) -> pd.DataFrame | None:
        path = asset(name, require_augment)
        if path is None:
            return None
        if path.name.endswith(".csv.gz"):
            frame = pd.read_csv(path, dtype={"window_valid": "string"})
            flags = frame["window_valid"].str.strip().str.lower()
            frame["window_valid"] = flags.isin(["true", "1", "1.0"])
        else:
            frame = pd.read_parquet(path)
        cells, sources = frame["cell_line_uid"], frame["canonical_source_group"]
        assert_holdout_untouched(cells.unique(), sources.unique(), lock)
        expected = cells.map(group_by_cell)
        if (
            cells.isna().any()
            or sources.isna().any()
            or (expected.notna() & expected.ne(sources)).any()
        ):
            raise ValueError(f"Invalid cross-screen cell/group mapping in {name}")
        return frame

    weights = names = scores = mask = genes = None
    hallmark = asset("hallmark_pathways.npz", require_hallmark)
    if hallmark is not None:
        weights, names = load_hallmark(hallmark, bundle.ge_genes)
    crispr = asset("crispr_chronos.npz", require_crispr)
    if crispr is not None:
        with np.load(crispr) as data:
            ids = pd.Index(data["cell_ids"].astype(str))
            if not ids.is_unique or set(ids) != set(bundle.cell_ids):
                raise ValueError("CRISPR cell IDs do not match GDSC2")
            order = ids.get_indexer(bundle.cell_ids)
            genes = data["gene_names"].astype(str).tolist()
            scores = data["crispr_scores"].astype(np.float32)
            mask = data["observed_mask"].astype(bool)
            if scores.shape != (len(ids), len(genes)) or mask.shape != (len(ids),):
                raise ValueError("Invalid CRISPR shape")
            scores, mask = scores[order], mask[order]

    with np.load(root / "drug_features.npz") as data:
        if data["target_genes"].tolist() != bundle.ge_genes:
            raise ValueError("Drug target gene order mismatch")
        smiles = np.where(data["has_smiles"], data["smiles"], "").tolist()
    targets = [np.flatnonzero(row) for row in bundle.drug_targets]
    return Stage3Assets(
        bundle,
        groups,
        weights,
        names,
        scores,
        mask,
        genes,
        augment("ctrpv2_train_augment.parquet"),
        augment("prism_train_augment.parquet"),
        lock,
        smiles,
        targets,
    )


def filter_cross_screen_for_train_groups(
    df: pd.DataFrame,
    allowed_groups: Iterable[str],
    holdout_lock: Mapping[str, Any],
    cell_to_idx: Mapping[str, int],
    drug_to_idx: Mapping[str, int],
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, int]]:
    """Return aligned training rows and cumulative counts after each filter."""
    allowed = set(allowed_groups)
    assert_disjoint_sets(
        "allowed_groups", allowed, "holdout", holdout_lock["holdout_source_groups"]
    )
    y = pd.to_numeric(df["common_window_1_minus_auc"], errors="coerce").to_numpy(
        dtype=np.float32, na_value=np.nan
    )
    keep = df["window_valid"].eq(True).fillna(False).to_numpy(dtype=bool, copy=True)
    audit = {"input": len(df), "valid_window": int(keep.sum())}
    for name, condition in (
        ("finite", np.isfinite(y)),
        ("train_groups", df["canonical_source_group"].isin(allowed).to_numpy()),
        ("known_cell", df["cell_line_uid"].isin(cell_to_idx).to_numpy()),
        ("kept", df["compound_uid"].isin(drug_to_idx).to_numpy()),
    ):
        keep &= condition
        audit[name] = int(keep.sum())
    rows = df.loc[keep]
    assert_holdout_untouched(rows["cell_line_uid"].unique(), allowed, holdout_lock)
    cells = rows["cell_line_uid"].map(cell_to_idx).to_numpy(dtype=np.int64)
    drugs = rows["compound_uid"].map(drug_to_idx).to_numpy(dtype=np.int64)
    return (cells, drugs, y[keep]), audit


def load_all_stage3_folds(
    splits_dir: str | Path,
    bundle: V2DatasetBundle,
    protocols: tuple[str, ...] = ("p1_lco", "p4_lto"),
    lco_seeds: tuple[int, ...] = (0, 1, 2),
) -> list[FoldSplit]:
    """Restrict locked splits to eligible cells. Pass load_stage3_assets().bundle."""
    lookup = {cell: i for i, cell in enumerate(bundle.cell_ids)}
    result: list[FoldSplit] = []
    for protocol in protocols:
        if protocol not in {"p1_lco", "p4_lto"}:
            raise ValueError(f"Unknown Stage 3 protocol: {protocol}")
        for seed in lco_seeds if protocol == "p1_lco" else (0,):
            path = Path(splits_dir) / f"{protocol}_s{seed}.json"
            split = json.loads(path.read_text(encoding="utf-8"))
            digest = sha256_file(path)
            if split["protocol"] != protocol or split["seed"] != seed:
                raise ValueError(f"Split metadata mismatch: {path}")
            for fold in split["folds"]:
                fid = int(fold["fold"])
                name = f"{path.stem}_f{fid}"
                indices = {}
                groups = {}
                for part in ("train", "val", "test"):
                    idx = sorted(lookup[c] for c in fold[part] if c in lookup)
                    if not idx or len(idx) != len(set(idx)):
                        raise ValueError(f"{name}: empty or duplicate cells in {part}")
                    indices[part] = np.asarray(idx, dtype=np.int64)
                    groups[part] = {bundle.cell_source_groups[i] for i in idx}
                for a, b in combinations(groups, 2):
                    assert_disjoint_sets(f"{name}/{a}", groups[a], f"{name}/{b}", groups[b])
                result.append(
                    FoldSplit(
                        protocol,
                        seed,
                        fid,
                        indices["train"],
                        indices["val"],
                        indices["test"],
                        name,
                        digest,
                    )
                )
    return result
