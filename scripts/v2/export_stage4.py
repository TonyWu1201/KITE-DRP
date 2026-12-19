"""Export a private, checksummed Stage 4 analysis bundle without clinical IDs or raw labels.

Original receipts retain hashes of the complete Drive artifacts. The hashes of
the reduced NPZs are in evidence_manifest.json. This is not a training cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.distill.assets import (
    META,
    Experiment,
    digest,
    load_experiment,
    read_json,
    read_teacher,
    restore,
    verify_stage3_oof,
)
from kite_drp.v2.distill.gate import S0_FOLDS
from kite_drp.v2.distill.protocol import (
    D1_FLOORS,
    d1,
    diagnostic_runs,
    fold_screen,
    production_runs,
)
from kite_drp.v2.teachers import atomic_output
from kite_drp.v2.teachers.data_bridge import FoldSplit

SCHEMA = "stage4_evidence_v1"
MANIFEST = "evidence_manifest.json"
RUNTIME_FIELDS = (
    "started_at_utc",
    "updated_at_utc",
    "gpu",
    "torch",
    "python",
    "commit",
    "elapsed_s",
    "stage",
    "status",
    "exit_code",
    "release_requested",
)
_PRIVATE = {
    "cell_ids",
    "cell_line_uid",
    "source_groups",
    "canonical_source_groups",
    "canonical_source_group",
    "test_cell_ids",
    "train_cell_ids",
    "val_cell_ids",
    "patient",
    "patient_id",
    "patient_ids",
    "holdout_cell_ids",
    "holdout_source_groups",
    "y",
    "y_matrix",
    "y_true",
    "y_auc",
    "test_y",
    "obs_mask",
    "labels",
    "password",
    "token",
    "access_token",
    "refresh_token",
    "credentials",
    "api_key",
    "cookie",
    "authorization",
    "raw_labels",
}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _no_private_keys(value: Any) -> None:
    """Fail closed if a future training receipt includes newly sensitive fields."""
    if isinstance(value, dict):
        if any(k.lower() in _PRIVATE for k in value):
            raise ValueError("Unexpected private field in a Stage 4 receipt")
        for v in value.values():
            _no_private_keys(v)
    elif isinstance(value, list):
        for v in value:
            _no_private_keys(v)


def _valid_path(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(p.parts) and not (
        p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name or p.as_posix() != name
    )


class _Writer:
    """Allow individual files only. Never recurse into checkpoints or data folders."""

    def __init__(self, archive: ZipFile):
        self.archive = archive
        self.files: dict[str, str] = {}

    def add(self, name: str, content: bytes, expected: str | None = None) -> None:
        if not _valid_path(name) or name in self.files:
            raise ValueError(f"Invalid or duplicate evidence path: {name}")
        sha = hashlib.sha256(content).hexdigest()
        if expected is not None and sha != expected:
            raise ValueError(f"Evidence SHA-256 mismatch: {name}")
        if name.endswith(".json"):
            _no_private_keys(json.loads(content))
        # Fixed ZIP timestamps make identical verified snapshots reproducible.
        self.archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED, compresslevel=4)
        self.files[name] = sha

    def arrays(self, name: str, **arrays: np.ndarray) -> None:
        if any(
            arr.dtype.kind not in "biuf" or not np.isfinite(arr).all() for arr in arrays.values()
        ):
            raise ValueError(f"Invalid numeric data in {name}")
        buffer = BytesIO()
        np.savez(buffer, **arrays)
        self.add(name, buffer.getvalue())


def _metadata(writer: _Writer, exp: Experiment, out: Path) -> None:
    for name in ("hallmark_pathways.npz", "reference_gene_panels.json"):
        if name not in exp.signatures:
            # A standalone FM-only run does not load gene panels or CRISPR.
            if name == "reference_gene_panels.json" and exp.assets.crispr_genes is None:
                continue
            raise ValueError(f"No trusted input hash for {name}")
        path = exp.panels.parent / name
        writer.add("metadata/" + name, path.read_bytes(), exp.signatures[name])
    writer.add(
        "metadata/biology.json",
        _json_bytes(
            {"hallmark_names": exp.assets.hallmark_names, "crispr_genes": exp.assets.crispr_genes}
        ),
    )
    runtime = out / "runtime.json"
    if runtime.is_file():
        raw = read_json(runtime)
        fields = {k: raw[k] for k in RUNTIME_FIELDS if k in raw}
        if any(not isinstance(v, (str, int, float, bool, type(None))) for v in fields.values()):
            raise ValueError("Unexpected runtime metadata type")
        writer.add(runtime.name, _json_bytes(fields))


def _auxiliary(
    writer: _Writer, out: Path, exp: Experiment, oof: Path, original: dict[str, str]
) -> dict:
    from scripts.v2.run_stage4_students import _strict_path

    canonical = list(exp.assets.canonical_source_groups)
    raw = list(exp.assets.bundle.cell_source_groups)
    summary = {
        "strict": {},
        "fm": {},
        "cached": original,
        "audits": {},
        "source_groups_identical": canonical == raw,
        "source_groups_equivalent": (
            len(set(canonical)) == len(set(zip(canonical, raw, strict=True))) == len(set(raw))
        ),
    }
    for fold in exp.folds:
        name = fold.fold_name
        for key, mode in (("strict", "t_priv_full"), ("fm", "t_fm")):
            root = _strict_path(out, fold, key)
            marker = root / "metrics" / f"{name}.json"
            if not marker.is_file():
                continue
            meta = read_json(marker)
            sha = meta["oof_npz_sha256"]
            path = root / "oof" / f"{name}.npz"
            if (
                not meta.get("leakage_audit_passed")
                or not meta.get("strict_nested_stacking")
                or meta.get("fold_name") != name
                or meta.get("neural_mode") != mode
                or meta.get("gbdt_backend") != "lightgbm"
                or meta.get("n_pillar_fits") != 15
            ):
                raise ValueError(f"Invalid strict teacher metadata: {name}/{key}")
            read_teacher(path, sha, exp.assets, fold, strict=True, mode=mode)
            summary[key][name] = sha
            summary["audits"][f"{key}/{name}"] = {
                k: meta[k]
                for k in (
                    "elapsed_seconds",
                    "n_pillar_fits",
                    "leakage_audit_passed",
                    "strict_nested_stacking",
                    "neural_mode",
                    "gbdt_backend",
                )
            }
            if key != "strict":
                continue
            old = oof / f"{name}.npz"
            read_teacher(old, original[name], exp.assets, fold, strict=False)
            with np.load(old, allow_pickle=False) as cached, np.load(path, allow_pickle=False) as z:
                mu, sigma = cached["test_pred_super"], cached["test_std_super"]
                hallmark, crispr, mask = z["hallmark_test"], z["crispr_test"], z["crispr_mask_test"]
            n = len(fold.test_idx)
            if (
                mu.shape != (n, len(exp.assets.bundle.drug_ids))
                or mu.shape != sigma.shape
                or (sigma <= 0).any()
                or mask.shape != crispr.shape
                or hallmark.shape != (n, len(exp.assets.hallmark_names))
                or crispr.shape != (n, len(exp.assets.crispr_genes))
                or not np.isin(mask, [0, 1]).all()
            ):
                raise ValueError(f"Invalid auxiliary test arrays for {name}")
            writer.arrays(
                f"auxiliary/{name}.npz",
                test_idx=fold.test_idx,
                teacher_mu=mu,
                teacher_sigma=sigma,
                hallmark_test=hallmark,
                crispr_test=crispr,
                crispr_mask_test=mask,
            )
    writer.add("strict_teacher_summary.json", _json_bytes(summary))
    return summary


def _student(
    writer: _Writer, out: Path, exp: Experiment, fold: FoldSplit, entries: list[tuple[str, dict]]
) -> str:
    """Verify the run marker and its two exported artifacts without reading weights."""
    first = entries[0][1]
    slug = first["slug"]
    prefix = f"runs/{fold.fold_name}/{slug}/"
    root = out / prefix
    raw = (root / "metrics.json").read_bytes()
    writer.add(prefix + "metrics.json", raw, first["record_sha256"])
    meta = json.loads(raw)
    expected = meta.pop("record_sha256", None)
    if (
        expected != digest(meta)
        or meta["code"] != exp.code
        or meta["slug"] != slug
        or meta["fold"] != fold.fold_name
        or meta["split_sha256"] != fold.split_sha256
        or meta["input_hash"] != digest(exp.signatures)
    ):
        raise ValueError(f"Run marker or input contract mismatch: {prefix}")
    panel = (root / "panel.json").read_bytes()
    writer.add(prefix + "panel.json", panel, meta["artifacts"]["panel.json"])
    indices = json.loads(panel)["indices"]
    for _, entry in entries:
        if (
            entry["record_sha256"] != first["record_sha256"]
            or entry["indices"] != indices
            or entry["pred_sha256"] != meta["artifacts"]["student.pred.npz"]
            or entry["teacher_sha256"] != meta["teacher_sha256"]
            or entry["student_sha256"] != meta["artifacts"].get(meta.get("checkpoint"))
            or entry["spec"] != meta["spec"]
        ):
            raise ValueError(f"Run receipt disagrees with evaluation: {prefix}")
    pred = (root / "student.pred.npz").read_bytes()
    if hashlib.sha256(pred).hexdigest() != first["pred_sha256"]:
        raise ValueError(f"Prediction SHA-256 mismatch: {prefix}")
    labels = [label for label, _ in entries]
    if any(
        label.startswith(("D1/", "D4/", "D5/", "main/", "control/", "panel/")) for label in labels
    ):
        n = len(fold.test_idx)
        b = exp.assets.bundle
        with np.load(BytesIO(pred), allow_pickle=False) as z:
            if (
                not np.array_equal(z["test_idx"], fold.test_idx)
                or not np.array_equal(z["drug_ids"], b.drug_ids)
                or z["test_mu"].shape != (n, len(b.drug_ids))
            ):
                raise ValueError(f"Prediction axes mismatch: {prefix}")
            arrays = {"test_idx": fold.test_idx, "test_mu": z["test_mu"]}
            if any(label.startswith("main/") for label in labels):
                keys = ["test_sigma", "test_sigma_cal"]
                if "main/S3_AnyModal_Lite" in labels:
                    keys.extend(
                        f"test_V{i}_{suffix}"
                        for i in range(5)
                        for suffix in ("mu", "sigma", "sigma_cal")
                    )
                for key in keys:
                    arrays[key] = z[key]
                    if arrays[key].shape != arrays["test_mu"].shape or (
                        "sigma" in key and (arrays[key] <= 0).any()
                    ):
                        raise ValueError(f"Invalid uncertainty or view axes: {prefix}/{key}")
            if any(
                label.startswith(("D4/", "D5/")) or label in {"main/S0_Lite", "main/S1_128_Lite"}
                for label in labels
            ):
                for key, names in (
                    ("test_hallmark", exp.assets.hallmark_names),
                    ("test_crispr", exp.assets.crispr_genes),
                ):
                    arrays[key] = z[key]
                    if arrays[key].shape != (n, len(names)):
                        raise ValueError(f"Biological axes mismatch: {prefix}/{key}")
        writer.arrays(prefix + "student.pred.npz", **arrays)
    return meta["contract"]


def _screen(
    writer: _Writer, out: Path, exp: Experiment, fold: FoldSplit, teachers: dict, choices: dict
) -> None:
    """Preserve only the training receipt used for validation-only model selection."""
    import torch
    from scripts.v2.run_stage4_students import _choose

    from kite_drp.v2.distill.runner import FoldRun

    hashes = {run.teacher: teachers[run.teacher][fold.fold_name] for run in fold_screen().values()}
    ctx = FoldRun(exp, fold, out, torch.device("cpu"), {}, hashes)
    rows = {}
    for label, run in fold_screen().items():
        name = f"runs/{fold.fold_name}/{run.slug}/metrics.json"
        raw = (out / name).read_bytes()
        row = json.loads(raw)
        if (
            row.pop("record_sha256", None) != digest(row)
            or row["contract"] != ctx.signature(run)
            or row["slug"] != run.slug
            or row["spec"] != asdict(run)
            or row["code"] != exp.code
            or row["fold"] != fold.fold_name
            or row["teacher_sha256"] != hashes[run.teacher]
            or row["input_hash"] != digest(exp.signatures)
            or row["split_sha256"] != fold.split_sha256
        ):
            raise ValueError(f"Wrong fold-local validation receipt: {name}")
        if name not in writer.files:
            writer.add(name, raw)
        elif hashlib.sha256(raw).hexdigest() != writer.files[name]:
            raise ValueError(f"Changed validation receipt: {name}")
        rows[label] = row
    if _choose(rows) != choices:
        raise ValueError(f"Validation choices do not reproduce for {fold.fold_name}")


def _results(writer: _Writer, out: Path, exp: Experiment, teachers: dict) -> dict:
    """Collect complete evaluation markers only, merging duplicate run aliases."""
    completed = {"d1": [], "m2": [], "m3": []}
    for fold in exp.folds:
        name = fold.fold_name
        records = {}
        selected = defaultdict(list)
        for stage in completed:
            path = out / "results" / stage / f"{name}.json"
            if not path.is_file():
                continue
            record = restore(path)
            if record["fold"] != name or record["code"] != exp.code:
                raise ValueError(f"Evaluation fold or commit mismatch: {path}")
            if stage in {"d1", "m2"} and name not in S0_FOLDS:
                raise ValueError("Unexpected non-s0 diagnostic results")
            if stage == "m3":
                grid = production_runs(s0_fold=name in S0_FOLDS, choices=record["choices"])
            else:
                grid = d1() if stage == "d1" else diagnostic_runs()
            if set(grid) != set(record["entries"]):
                raise ValueError(f"Incomplete or unexpected trial grid: {path}")
            for label, run in grid.items():
                entry = record["entries"][label]
                if (
                    entry["spec"] != asdict(run)
                    or entry["slug"] != run.slug
                    or entry["teacher_sha256"] != teachers[run.teacher].get(name)
                    or not entry["teacher_sha256"]
                ):
                    raise ValueError(f"Wrong run or teacher for {name}/{label}")
                selected[run.slug].append((label, entry))
            records[stage] = record
            writer.add(path.relative_to(out).as_posix(), path.read_bytes())
        contracts = {
            slug: _student(writer, out, exp, fold, entries) for slug, entries in selected.items()
        }
        if "m3" in records:
            if name in S0_FOLDS:
                if records["m3"]["choices"] != records["m2"]["choices"]:
                    raise ValueError(f"M3 changed the M2 validation choices: {name}")
            else:
                _screen(writer, out, exp, fold, teachers, records["m3"]["choices"])
        for stage, row in records.items():
            key = {label: contracts[item["slug"]] for label, item in row["entries"].items()}
            if digest([stage, row["choices"], key]) != row["contract"]:
                raise ValueError(f"Trial contract mismatch: {stage}/{name}")
            completed[stage].append(name)
    return completed


def _status(
    writer: _Writer, out: Path, contract: str, completed: dict, exp: Experiment, original: dict
) -> dict:
    from scripts.v2.reproduce_stage4_peer import load_peer_reference
    from scripts.v2.run_stage3_fm_ablation import ridge_inputs
    from scripts.v2.run_stage4_students import _checked_d1, require_m2

    gates = {}
    for filename in ("d1_gate.json", "m2_gate.json", "m3_complete.json"):
        path = out / filename
        if path.is_file():
            gates[filename] = (
                _checked_d1(out, contract)
                if filename == "d1_gate.json"
                else restore(path, contract)
            )
            writer.add(filename, path.read_bytes())
    first, second, full = (
        gates.get(k) for k in ("d1_gate.json", "m2_gate.json", "m3_complete.json")
    )
    if first:
        if set(completed["d1"]) != set(S0_FOLDS):
            raise ValueError("D1 gate does not match the completed evidence")
        folds = {fold.fold_name: fold for fold in exp.folds}
        for name in S0_FOLDS:
            for tier in D1_FLOORS:
                load_peer_reference(
                    out,
                    tier,
                    name,
                    test_idx=folds[name].test_idx,
                    drug_ids=exp.assets.bundle.drug_ids,
                    oof_sha256=original[name],
                )
                for suffix in ("json", "npz"):
                    rel = f"peer_reference/{tier}/{name}.{suffix}"
                    writer.add(rel, (out / rel).read_bytes(), first["artifacts"][rel])
    if second and (not first or first["paired"] != second["d1"]):
        raise ValueError("Inconsistent M2/D1 evidence")
    if completed["m2"] and (not first or not first["passed"]):
        raise ValueError("M2 diagnostics found before a passing D1 gate")
    if completed["m3"] or full or (second and second["passed"]):
        require_m2(out, contract)
    if full and (
        len(completed["m3"]) != 24
        or full["n_folds"] != 24
        or full["n_core"] != 288
        or full["n_controls"] != 384
    ):
        raise ValueError("M3 marked complete without the required matrix")
    summary = out / "fm_ablation_ridge.json"
    if summary.is_file():
        fm = restore(summary)
        if (
            fm["n_folds"] != 24
            or fm["n_configurations"] != 96
            or fm["spec"]["commit"] != exp.code
            or fm["spec"]["dataset"] != ridge_inputs(exp)
        ):
            raise ValueError("Wrong FM ablation inputs or incomplete summary")
        wanted = {f"fm_ablation/{f.fold_name}.json" for f in exp.folds}
        if set(fm["artifacts"]) != wanted:
            raise ValueError("Incomplete FM ablation receipts")
        for rel in sorted(wanted):
            writer.add(rel, (out / rel).read_bytes(), fm["artifacts"][rel])
        writer.add(summary.name, summary.read_bytes())
    return {
        "fm_ablation_complete": summary.is_file(),
        "d1_passed": first["passed"] if first else None,
        "m2_passed": second["passed"] if second else None,
        "m3_complete": bool(full),
        "partial": not (full and summary.is_file()),
    }


def export_evidence(out_dir: Path, exp: Experiment, oof_dir: Path) -> Path:
    """Publish a deterministic private evidence ZIP and SHA-256 sidecar atomically."""
    from scripts.v2.run_stage4_students import protocol_hash

    out = Path(out_dir)
    original = verify_stage3_oof(oof_dir)
    contract = protocol_hash(exp, original)
    protocol_path = out / "protocol.json"
    if protocol_path.is_file():
        protocol = read_json(protocol_path)
        if (
            protocol.get("contract") != contract
            or protocol.get("code") != exp.code
            or protocol.get("oof") != original
            or protocol.get("data") != exp.signatures
        ):
            raise ValueError("Mismatched Stage 4 protocol")
    target = out / "exports" / "stage4_evidence.zip"
    with atomic_output(target) as stream, ZipFile(stream, "w", allowZip64=True) as archive:
        writer = _Writer(archive)
        _metadata(writer, exp, out)
        if protocol_path.is_file():
            writer.add(protocol_path.name, protocol_path.read_bytes())
        teachers = _auxiliary(writer, out, exp, oof_dir, original)
        completed = _results(writer, out, exp, teachers)
        if any(completed.values()) and not protocol_path.is_file():
            raise ValueError("Missing protocol for student results")
        status = _status(writer, out, contract, completed, exp, original)
        manifest = {
            "schema": SCHEMA,
            "code": exp.code,
            "contract": contract,
            "results": completed,
            **status,
            "files": writer.files,
            "private": True,
            "note": "Receipt hashes refer to Drive originals. Use files for reduced members.",
        }
        writer.add(MANIFEST, _json_bytes(manifest))
    with atomic_output(target.with_suffix(".zip.sha256")) as stream:
        stream.write(f"{sha256_file(target)}  {target.name}\n".encode("ascii"))
    return target


def verify_evidence(path: Path) -> dict:
    """Verify the transport hash and every member before any local extraction."""
    sidecar = path.with_suffix(".zip.sha256").read_text(encoding="ascii").split()
    if sidecar != [sha256_file(path), path.name]:
        raise ValueError("Transport SHA-256 mismatch")
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len({n.casefold() for n in names}) != len(names) or any(
            not _valid_path(n) for n in names
        ):
            raise ValueError("Duplicate or invalid archive paths")
        manifest = json.loads(archive.read(MANIFEST))
        if (
            manifest["schema"] != SCHEMA
            or MANIFEST in manifest["files"]
            or set(manifest["files"]) | {MANIFEST} != set(names)
        ):
            raise ValueError("Evidence manifest membership mismatch")
        for name, expected in manifest["files"].items():
            with archive.open(name) as entry:
                actual = hashlib.file_digest(entry, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Evidence SHA-256 mismatch: {name}")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--v2-data-dir", type=Path, required=True)
    parser.add_argument("--oof-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=META)
    parser.add_argument("--resume", action="store_true", required=True)
    args = parser.parse_args(argv)
    exp = load_experiment(args.data_dir, args.v2_data_dir, args.splits_dir)
    path = export_evidence(args.out_dir, exp, args.oof_dir)
    print(f"[export] {path} ({path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
