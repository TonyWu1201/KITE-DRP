"""Inputs and immutable contracts shared by the Stage 4 runners."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kite_drp.v2.contracts import sha256_file, sha256_strings
from kite_drp.v2.metrics import evaluate_predictions
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.teachers import atomic_output, write_summary
from kite_drp.v2.teachers.data_bridge import (
    FoldSplit,
    Stage3Assets,
    load_all_stage3_folds,
    load_stage3_assets,
)
from kite_drp.v2.teachers.oof_cache import _check_split

ROOT = Path(__file__).resolve().parents[4]
META = ROOT / "configs/v2/stage2_meta"
STAGE3 = ROOT / "experiments/v2/stage3"
# LFS object IDs from the frozen Stage 3 commit 3a56b1c.
INPUT_FILES = {
    "teacher_inputs.npz": "8fbc39dbe9512b303202f820ce9bcadc3a0da84fce7939d52233383ca5adf04a",
    "teacher_pairs.parquet": "d1aad85115bcd7c3768bcf1c981e31560e88903e20742ccad3276f425860c07f",
    "drug_features.npz": "f64c48768f50b6005ac4188059d892eb4104457f652c35697562dc19792d6552",
    "student_inputs/mut_burden.parquet": (
        "85e07e56c35317dd07a4bbb432cdbec33e0cfac79b221ecb72602cc5e7e1283e"
    ),
    "student_inputs/panel_mutations_A.npz": (
        "90d1c8fe879fa4a00c1e7edee0b60196636dc87bd1ec1d9538611e40b0630b68"
    ),
}
AUX_FILES = ("reference_gene_panels.json", "hallmark_pathways.npz", "crispr_chronos.npz")
FM_FILES = {
    "drug_fm_embeddings.npz": "drug_fm_summary.json",
    "bulk_rna_cell_embs.npz": "bulk_rna_fm_summary.json",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def cleaned(value: Any) -> Any:
    """Serialize undefined statistics as null, never a fabricated zero."""
    if isinstance(value, dict):
        return {str(k): cleaned(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [cleaned(v) for v in value]
    if isinstance(value, np.ndarray):
        return cleaned(value.tolist())
    if isinstance(value, np.generic):
        return cleaned(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def commit_id() -> str:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else "unversioned"


def write_arrays(path: Path, **arrays: np.ndarray) -> None:
    with atomic_output(path) as out:
        np.savez_compressed(out, **arrays)


def publish(path: Path, payload: dict, files: list[Path]) -> dict:
    """Write the marker last. Each artifact must live below its marker directory."""
    hashes = {f.relative_to(path.parent).as_posix(): sha256_file(f) for f in files}
    record = cleaned({**payload, "artifacts": hashes})
    write_summary(path, {**record, "record_sha256": digest(record)})
    return record


def restore(path: Path, expected: str | None = None) -> dict:
    record = read_json(path)
    if record.pop("record_sha256", None) != digest(record):
        raise ValueError(f"Damaged completion marker: {path}")
    if expected is not None and record.get("contract") != expected:
        raise ValueError(f"Resume contract mismatch: {path}")
    for name, sha in record["artifacts"].items():
        p = (path.parent / name).resolve()
        if not p.is_relative_to(path.parent.resolve()) or sha256_file(p) != sha:
            raise ValueError(f"Artifact SHA-256 mismatch: {p}")
    return record


def _check_file(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if not expected or actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def verify_stage3_oof(
    oof_dir: Path, summary: Path = STAGE3 / "stage3_teacher_summary.json"
) -> dict:
    manifest = read_json(summary)["oof_sha256_manifest"]
    expected = {f"oof/p1_lco_s{s}_f{f}.npz" for s in range(3) for f in range(5)}
    expected.update(f"oof/p4_lto_s0_f{f}.npz" for f in range(9))
    if set(manifest) != expected:
        raise ValueError("Incomplete or unexpected Stage 3 OOF manifest")
    return {Path(k).stem: _check_file(oof_dir / Path(k).name, sha) for k, sha in manifest.items()}


def verified_fm(fm: Path, assets: Stage3Assets, *, bulk_only: bool = False) -> dict:
    result = {}
    b = assets.bundle
    specs = (
        ("bulk", "bulk_rna_cell_embs.npz", "gdsc2_ids", "gdsc2_embeddings", b.cell_ids),
        ("drug", "drug_fm_embeddings.npz", "compound_uid", "drug_fused", b.drug_ids),
    )
    for name, filename, ids, key, expected in specs[:1] if bulk_only else specs:
        path = fm / filename
        result[name + "_sha"] = _check_file(path, read_json(STAGE3 / FM_FILES[filename])["sha256"])
        with np.load(path, allow_pickle=False) as data:
            if data[ids].astype(str).tolist() != expected:
                raise ValueError(f"FM ID order mismatch: {filename}")
            x = data[key]
            if x.ndim != 2 or len(x) != len(expected) or not np.isfinite(x).all():
                raise ValueError(f"Invalid FM data: {filename}")
            result[name] = x
    return result


@dataclass(frozen=True)
class Experiment:
    assets: Stage3Assets
    folds: list[FoldSplit]
    signatures: dict[str, str]
    panels: Path
    code: str


def load_experiment(
    data: Path, aux: Path, splits: Path = META, *, fm_only: bool = False
) -> Experiment:
    """Use the public tracked group/augmentation mirrors, never implicit local fallback data."""
    if aux.resolve().is_relative_to((ROOT / "data/processed/v2").resolve()):
        raise ValueError("Supply an isolated Stage 2 auxiliary directory, not local untracked data")
    manifest = read_json(META / "v2_data_manifest.json")["artifacts"]
    wanted = {item["relpath"]: item["sha256"] for item in manifest}
    required = ("hallmark_pathways.npz",) if fm_only else AUX_FILES
    signatures = {f: _check_file(aux / f, wanted[f]) for f in required}
    for f in INPUT_FILES:
        path = data / f
        if path.stat().st_size < 1024:
            raise ValueError(f"Unmaterialized input (Git LFS): {path}")
        signatures[f] = _check_file(path, INPUT_FILES[f])
    assets = load_stage3_assets(
        data,
        aux,
        ROOT / "configs/v2/stage3_meta",
        require_hallmark=True,
        require_crispr=not fm_only,
        require_augment=not fm_only,
        frozen_mirrors=True,
    )
    b = assets.bundle
    if (len(b.cell_ids), len(b.drug_ids), int(b.obs_mask.sum())) != (715, 286, 176217):
        raise ValueError("Stage 2 development cohort mismatch")
    lock = read_json(META / "external_holdout_lock.json")
    if (
        len(assets.holdout_lock["holdout_cell_ids"]) != 229
        or any(
            set(assets.holdout_lock[key]) != set(lock[key])
            for key in ("holdout_cell_ids", "holdout_source_groups")
        )
        or assets.holdout_lock["holdout_source_groups_hash"] != lock["holdout_source_groups_hash"]
    ):
        raise ValueError("External lock mismatch")
    signatures["holdout"] = digest(assets.holdout_lock)
    signatures["groups"] = digest(assets.canonical_source_groups)
    for mode in ("ctrp_augment", "prism_augment"):
        screen = getattr(assets, mode)
        if screen is not None:
            hashes = pd.util.hash_pandas_object(screen).values
            signatures[mode] = hashlib.sha256(hashes).hexdigest()
    folds = load_all_stage3_folds(splits, b)
    expected = {f"p1_lco_s{s}_f{f}" for s in range(3) for f in range(5)}
    expected.update(f"p4_lto_s0_f{f}" for f in range(9))
    if len(folds) != 24 or {f.fold_name for f in folds} != expected:
        raise ValueError("Need 15 LCO and 9 LTO folds")
    for fold in folds:
        _check_split(assets, fold)
        filename = f"{fold.protocol}_s{fold.seed}.json"
        if read_json(splits / filename) != read_json(META / filename):
            raise ValueError(f"Unfrozen split: {filename}")
        signatures[filename] = fold.split_sha256
    return Experiment(assets, folds, signatures, aux / AUX_FILES[0], commit_id())


def score_matrix(
    y: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    refs: tuple[np.ndarray, np.ndarray],
    sigma: np.ndarray | None = None,
) -> dict:
    """Only call after freezing a model. Reject evaluation-derived references."""
    row, col = np.nonzero(mask)
    df = pd.DataFrame(
        {"cell_line_uid": row, "compound_uid": col, "y_true": y[row, col], "y_pred": pred[row, col]}
    )
    if sigma is not None:
        if not np.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError("Invalid predictive uncertainty")
        df["y_std"] = sigma[row, col]
    mean, std = ({str(i): float(v) for i, v in enumerate(x)} for x in refs)
    result = evaluate_predictions(
        df,
        drug_ref_mean=mean,
        drug_ref_std=std,
        require_train_refs=True,
        y_std_col="y_std" if sigma is not None else None,
        min_cells_per_drug=10 if len(y) >= 10 else 2,
        min_drugs_per_cell=10 if y.shape[1] >= 10 else 2,
    )
    result.update(result.pop("calibration", {}))
    return cleaned({k: v for k, v in result.items() if not k.endswith("_detail")})


def read_teacher(
    path: Path,
    sha: str,
    assets: Stage3Assets,
    fold: FoldSplit,
    *,
    strict: bool = True,
    mode: str = "t_priv_full",
) -> dict[str, np.ndarray]:
    """Verify the original order and identity. Only training targets cross this interface."""
    _check_file(path, sha)
    _check_split(assets, fold)
    b = assets.bundle
    idx = fold.train_idx
    with np.load(path, allow_pickle=False) as z:
        if not z["leakage_audit_passed"].item():
            raise ValueError("Teacher leakage audit failed")
        if strict and (
            "strict_nested_stacking" not in z
            or not z["strict_nested_stacking"].item()
            or z["cache_schema"].item() != "stage4_nested_v1"
        ):
            raise ValueError("Strict nested teacher required")
        if not np.all(z["oof_coverage"] == 1) or z["oof_coverage"].shape != idx.shape:
            raise ValueError("Invalid OOF coverage")
        contract = json.loads(z["run_contract_json"].item())
        if (contract["protocol"], contract["seed"], contract["fold"], contract["label_column"]) != (
            fold.protocol,
            fold.seed,
            fold.fold_id,
            "y_auc",
        ) or contract["external_holdout_hash"] != assets.holdout_lock["holdout_source_groups_hash"]:
            raise ValueError("Teacher split or holdout lock mismatch")
        for part in ("train", "val", "test"):
            rows = getattr(fold, part + "_idx")
            cell_ids = np.asarray(b.cell_ids)[rows]
            if (
                not np.array_equal(z[part + "_idx"], rows)
                or not np.array_equal(z[part + "_cell_ids"], cell_ids)
                or sha256_strings(cell_ids) != contract[part + "_cells_hash"]
            ):
                raise ValueError(f"Teacher row order mismatch for {part}")
        if not np.array_equal(z["drug_ids"], b.drug_ids) or contract[
            "drug_ids_hash"
        ] != sha256_strings(b.drug_ids):
            raise ValueError("Teacher drug order mismatch")
        if f"T_Neural_{mode}" not in z["pillar_names"].tolist():
            raise ValueError("Teacher mode mismatch")
        keys = [
            "oof_pred_super",
            "oof_std_super",
            "oof_cell_latent",
            "drug_lookup_table",
            "hallmark_train",
            "crispr_train",
            "crispr_mask_train",
            "drug_ref_mean",
            "drug_ref_std",
        ]
        out = {k: z[k] for k in keys}
        means, stds = _drug_stats(b.y_matrix, b.obs_mask, idx)
        for key, expected in (("drug_ref_mean", means), ("drug_ref_std", stds)):
            if not np.allclose(out[key], expected, atol=1e-6, rtol=1e-6):
                raise ValueError("Inconsistent outer train reference")
        if strict:
            ids = z["inner_fold_id"]
            w = z["nested_pillar_weights"]
            if (
                ids.shape != idx.shape
                or set(ids) != set(range(len(w)))
                or w.shape != (5, 4)
                or "oof_pred_pillars" not in z
                or z["oof_pred_pillars"].shape != (4, len(idx), len(b.drug_ids))
                or not np.isfinite(w).all()
                or (w < 0).any()
                or not np.allclose(w.sum(1), 1)
            ):
                raise ValueError("Invalid nested partition or weights")
            groups = np.asarray(assets.canonical_source_groups)[idx]
            pillars = z["oof_pred_pillars"]
            for k in range(len(w)):
                expected = np.average(pillars[:, ids == k], axis=0, weights=w[k])
                if not np.allclose(out["oof_pred_super"][ids == k], expected, atol=1e-6, rtol=1e-6):
                    raise ValueError("Stacked training targets differ from the nested weights")
                if set(groups[ids == k]) & set(groups[ids != k]):
                    raise ValueError("Overlapping inner source groups")
                mu, sd = _drug_stats(b.y_matrix, b.obs_mask, idx[ids != k])
                if not (
                    np.allclose(z["nested_drug_ref_mean"][k], mu)
                    and np.allclose(z["nested_drug_ref_std"][k], sd)
                ):
                    raise ValueError("Incorrect nested drug reference")
            out["profile_mean"] = z["nested_drug_ref_mean"][ids]
            out["profile_std"] = z["nested_drug_ref_std"][ids]
        else:
            out["profile_mean"] = np.broadcast_to(means, out["oof_pred_super"].shape)
            out["profile_std"] = np.broadcast_to(stds, out["oof_pred_super"].shape)
    for k, arr in out.items():
        if not np.isfinite(arr).all() or (k.startswith("oof_") and len(arr) != len(idx)):
            raise ValueError(f"Invalid teacher target {k}")
    latent = out["oof_cell_latent"]
    if (
        latent.ndim != 2
        or out["drug_lookup_table"].shape != (len(b.drug_ids), latent.shape[1])
        or out["oof_std_super"].shape != b.y_matrix[idx].shape
        or out["crispr_train"].shape != out["crispr_mask_train"].shape
        or any(len(out[name]) != len(idx) for name in ("hallmark_train", "crispr_train"))
    ):
        raise ValueError("Teacher target shape mismatch")
    if (out["oof_std_super"] <= 0).any() or out["oof_pred_super"].shape != b.y_matrix[idx].shape:
        raise ValueError("Invalid teacher response or uncertainty")
    return out
