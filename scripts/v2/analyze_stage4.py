"""Audit a private Stage 4 evidence ZIP and build aggregate M4 results on CPU.

Run via python -m scripts.v2.analyze_stage4 --evidence FILE.zip --out-dir DIR.
The SHA-256 sidecar must accompany the ZIP. No archive member is extracted.
Use --partial for a separate progress receipt without statistical decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scripts.v2 import reproduce_stage4_peer as peer
from scripts.v2 import run_stage3_fm_ablation as fm
from scripts.v2.export_stage4 import RUNTIME_FIELDS, verify_evidence
from scripts.v2.run_stage4_students import protocol_hash
from threadpoolctl import threadpool_limits

from kite_drp.v2.baselines import predict_ridge_matrix
from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.distill.analysis import FOLDS, LCO, LTO, REPORT, VIEWS, analyze
from kite_drp.v2.distill.assets import (
    AUX_FILES,
    FM_FILES,
    INPUT_FILES,
    META,
    ROOT,
    STAGE3,
    Experiment,
    cleaned,
    digest,
    publish,
    read_json,
    score_matrix,
)
from kite_drp.v2.distill.biology import biological_summary
from kite_drp.v2.distill.calibration import validation_groups
from kite_drp.v2.distill.gate import S0_FOLDS, d1_passed, diagnose, paired_d1
from kite_drp.v2.distill.protocol import (
    D1_FLOORS,
    SEEDS,
    Run,
    choose_for_fold,
    d1,
    diagnostic_runs,
    fold_screen,
    production_runs,
)
from kite_drp.v2.distill.runner import FoldRun
from kite_drp.v2.distill.runner import test_scores as student_scores
from kite_drp.v2.models.sentinel import reference_indices
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.student_inputs import _fit_standardize
from kite_drp.v2.teachers import write_summary
from kite_drp.v2.teachers.data_bridge import FoldSplit, load_all_stage3_folds, load_stage3_assets
from kite_drp.v2.teachers.oof_cache import _check_split

ALL_FOLDS = (*FOLDS[LCO], *FOLDS[LTO])
STAGES = {"d1": S0_FOLDS, "m2": S0_FOLDS, "m3": ALL_FOLDS}
OUTPUTS = (
    "stage4_analysis_tables.json",
    "stage4_paired_tests.json",
    "sentinel_panels_summary.json",
)
BUNDLE = "stage4_results_bundle.json"
WITNESS = ("pytest_passed", "ruff_passed", "leakage_passed", "independent_test", "onnx_passed")
BIO_MODELS = ("main/S0_Lite", "main/S1_128_Lite")
AUX = {
    "test_idx",
    "teacher_mu",
    "teacher_sigma",
    "hallmark_test",
    "crispr_test",
    "crispr_mask_test",
}
VARS = ("mu", "sigma", "sigma_cal")
OVERLAP = (
    "M2 is development on p1_lco_s0. Its five test folds reappear in M3 and do not "
    "constitute independent replication. Independence refers to held-out rows of each fold."
)


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _matches(actual, expected) -> bool:
    """Allow small floating-point differences across Linux and Windows."""
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_matches(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_matches(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if isinstance(expected, float):
        return type(actual) in (int, float) and np.isclose(actual, expected, rtol=1e-6, atol=1e-8)
    return type(actual) is type(expected) and actual == expected


class Evidence:
    """Use only protocol-defined names. The manifest covers reduced NPZ bytes."""

    def __init__(self, archive: ZipFile, manifest: dict):
        self.zip = archive
        self.manifest = manifest
        self.files = manifest["files"]
        self.used: set[str] = set()

    def _bytes(self, name: str) -> bytes:
        _require(name in self.files, f"Missing evidence member: {name}")
        _require(self.zip.getinfo(name).file_size < 64 << 20, f"Oversized member: {name}")
        data = self.zip.read(name)
        _require(hashlib.sha256(data).hexdigest() == self.files[name], f"Changed member: {name}")
        self.used.add(name)
        return data

    def json(self, name: str) -> dict:
        row = json.loads(self._bytes(name))
        _require(isinstance(row, dict), f"Expected JSON object: {name}")
        return row

    def receipt(self, name: str, contract: str | None = None) -> dict:
        row = self.json(name)
        _require(row.pop("record_sha256", None) == digest(row), f"Damaged receipt: {name}")
        if contract is not None:
            _require(row["contract"] == contract, f"Contract mismatch: {name}")
        # Original weights and full NPZs never travel. Bind JSON dependencies directly.
        for rel, sha in row["artifacts"].items():
            if rel.endswith(".json"):
                child = name.rpartition("/")[0]
                member = f"{child}/{rel}" if child else rel
                if member in self.files:
                    _require(self.files[member] == sha, f"Artifact mismatch: {member}")
        return row

    def arrays(self, name: str, fields: set[str], *, strings: tuple[str, ...] = ()) -> dict:
        data = self._bytes(name)
        with ZipFile(BytesIO(data)) as nested:
            names = nested.namelist()
            _require(
                len(names) == len(fields)
                and set(names) == {f"{k}.npy" for k in fields}
                and sum(i.file_size for i in nested.infolist()) < 64 << 20,
                f"Unexpected array members: {name}",
            )
        with np.load(BytesIO(data), allow_pickle=False) as z:
            result = {key: z[key] for key in fields}
        for key, a in result.items():
            valid = (
                a.dtype.kind in "US"
                if key in strings
                else (a.dtype.kind in "biuf" and np.isfinite(a).all())
            )
            _require(valid, f"Invalid array: {name}/{key}")
        return result


def _check_manifest(m: dict, *, partial: bool) -> None:
    _require(m["private"] is True and set(m["results"]) == STAGES.keys(), "Invalid evidence")
    for stage, folds in STAGES.items():
        done = m["results"][stage]
        _require(len(done) == len(set(done)) and set(done) <= set(folds), "Invalid fold list")
        if not partial:
            _require(set(done) == set(folds), f"Incomplete {stage} folds")
    if not partial:
        _require(
            m["partial"] is False
            and all(
                m[k] is True
                for k in ("d1_passed", "m2_passed", "m3_complete", "fm_ablation_complete")
            ),
            "Incomplete M4 evidence. Use --partial for a progress summary.",
        )


def _verification(path: Path | None, m: dict) -> dict:
    if path is None:
        return dict.fromkeys(WITNESS)
    row = read_json(path)
    _require(
        set(row) <= {"code", "contract", *WITNESS}
        and row.get("code") == m["code"]
        and row.get("contract") == m["contract"]
        and all(row.get(k) is None or isinstance(row[k], bool) for k in WITNESS),
        "Independent verification must match the evidence commit and protocol",
    )
    return {k: row.get(k) for k in WITNESS}


def _experiment(e: Evidence, data: Path) -> tuple[Experiment, dict]:
    """Recover labels and canonical groups exclusively from frozen local development data."""
    _require(
        not data.resolve().is_relative_to((ROOT / "data/processed/v2").resolve()),
        "Never use untracked local Stage 2 auxiliary files",
    )
    protocol = e.json("protocol.json")
    signatures = {name: sha256_file(data / name) for name in INPUT_FILES}
    _require(signatures == INPUT_FILES, "Development data SHA-256 mismatch or LFS pointers")
    items = read_json(META / "v2_data_manifest.json")["artifacts"]
    expected = {item["relpath"]: item["sha256"] for item in items}
    for name in AUX_FILES:
        signatures[name] = expected[name]
        if name != "crispr_chronos.npz":
            _require(e.files.get("metadata/" + name) == expected[name], f"Wrong input: {name}")
    mirror = ROOT / "configs/v2/stage3_meta"
    assets = load_stage3_assets(data, META, mirror, frozen_mirrors=True, require_augment=True)
    b = assets.bundle
    _require(
        (len(b.cell_ids), len(b.drug_ids), int(b.obs_mask.sum())) == (715, 286, 176217)
        and len(assets.holdout_lock["holdout_cell_ids"]) == 229
        and b.cell_source_groups == assets.canonical_source_groups,
        "Cohort or external lock mismatch",
    )
    signatures.update(
        holdout=digest(assets.holdout_lock), groups=digest(assets.canonical_source_groups)
    )
    for key in ("ctrp_augment", "prism_augment"):
        hashes = pd.util.hash_pandas_object(getattr(assets, key)).values
        signatures[key] = hashlib.sha256(hashes).hexdigest()
    folds = load_all_stage3_folds(META, b)
    _require(len(folds) == 24 and {f.fold_name for f in folds} == set(ALL_FOLDS), "Wrong folds")
    for f in folds:
        _check_split(assets, f)
        signatures[f"{f.protocol}_s{f.seed}.json"] = f.split_sha256
    exp = Experiment(assets, folds, signatures, META / AUX_FILES[0], e.manifest["code"])
    old = read_json(STAGE3 / "stage3_teacher_summary.json")["oof_sha256_manifest"]
    original = {name: old[f"oof/{name}.npz"] for name in ALL_FOLDS}
    fm_hashes = {
        key: read_json(STAGE3 / FM_FILES[name])["sha256"]
        for key, name in (
            ("bulk_sha", "bulk_rna_cell_embs.npz"),
            ("drug_sha", "drug_fm_embeddings.npz"),
        )
    }
    _require(
        protocol["data"] == signatures
        and protocol["oof"] == original
        and protocol["fm"] == fm_hashes
        and protocol["code"] == exp.code
        and protocol["contract"] == e.manifest["contract"] == protocol_hash(exp, original)
        and protocol["n_splits"] == 24
        and protocol["n_external_locked"] == 229,
        "Local data, teachers or protocol disagree with evidence",
    )
    return exp, protocol


def _references(e: Evidence, genes: list[str]) -> tuple[np.ndarray, dict]:
    paths = e.arrays(
        "metadata/hallmark_pathways.npz",
        {"weights", "genes", "pathway_names", "pathway_sources", "n_genes_covered"},
        strings=("genes", "pathway_names", "pathway_sources"),
    )
    bio = e.json("metadata/biology.json")
    panels = e.json("metadata/reference_gene_panels.json")
    idx = reference_indices(genes, panels, "l1000")
    _require(
        paths["genes"].tolist() == genes
        and paths["weights"].shape == (67, len(genes))
        and paths["pathway_names"].tolist() == bio["hallmark_names"]
        and len(bio["crispr_genes"]) == 400
        and len(idx) == 944,
        "Reference panel or biological axes mismatch",
    )
    return idx, {
        "hallmark_names": bio["hallmark_names"],
        "hallmark_weights": paths["weights"],
        "crispr_genes": bio["crispr_genes"],
    }


def _ridge(b, f: FoldSplit, l1000: np.ndarray) -> dict:
    """Stage 2 Ridge features and penalties, fit exclusively on this outer train fold."""
    tr = f.train_idx
    ge = _fit_standardize(b.ge, tr)[0]
    lo, hi = np.quantile(b.cnv[tr], [0.01, 0.99])
    cna = _fit_standardize(b.panel_cna, tr, clip=(float(lo), float(hi)))[0]
    tmb = _fit_standardize(b.mut_burden, tr)[0]
    low = np.column_stack((b.panel_mu, cna, tmb, b.lineage_onehot, ge[:, l1000])).astype("f")
    return {
        "fullge": predict_ridge_matrix(ge, b, tr, f.test_idx, alpha=5000.0),
        "l1000": predict_ridge_matrix(low, b, tr, f.test_idx, alpha=1000.0),
    }


def _group_mapping(assets) -> dict:
    """Compare the original pair-table partition with the canonical split partition.

    The training bridge replaces bundle.cell_source_groups with canonical IDs.
    Its exported identity check alone cannot audit the original source_group column.
    """
    b = assets.bundle
    rows = b.pairs[["cell_line_uid", "source_group"]].drop_duplicates()
    _require(
        not rows.isna().any().any()
        and not rows["cell_line_uid"].duplicated().any()
        and set(rows["cell_line_uid"]) == set(b.cell_ids),
        "Incomplete or ambiguous raw source-group assignments",
    )
    raw = rows.set_index("cell_line_uid")["source_group"].reindex(b.cell_ids).astype(str).tolist()
    canonical = list(assets.canonical_source_groups)
    _require(
        all(g.strip() for g in raw)
        and len(raw) == len(canonical)
        and len(set(raw)) == len(set(canonical)) == len(set(zip(raw, canonical, strict=True))),
        "Raw and canonical source groups split or merge cells",
    )
    return {
        "n_cells": len(raw),
        "n_raw_groups": len(set(raw)),
        "n_canonical_groups": len(set(canonical)),
        "n_identical_ids": sum(a == b for a, b in zip(raw, canonical, strict=True)),
        "partition_equivalent": True,
    }


def _teachers(e: Evidence, protocol: dict) -> dict:
    ts = e.json("strict_teacher_summary.json")
    _require(
        ts["source_groups_identical"] is True
        and ts["source_groups_equivalent"] is True
        and ts["cached"] == protocol["oof"],
        "Historical cache or source groups changed",
    )
    for key, mode, folds in (("strict", "t_priv_full", ALL_FOLDS), ("fm", "t_fm", S0_FOLDS)):
        _require(set(ts[key]) == set(folds), f"Incomplete {key} teacher set")
        for name in folds:
            audit = ts["audits"][f"{key}/{name}"]
            _require(
                audit["strict_nested_stacking"] is True
                and audit["leakage_audit_passed"] is True
                and audit["n_pillar_fits"] == 15
                and audit["neural_mode"] == mode
                and audit["gbdt_backend"] == "lightgbm"
                and len(ts[key][name]) == 64
                and ts[key][name] != ts["cached"][name],
                f"Unverified nested teacher: {key}/{name}",
            )
    return ts


def _fm_summary(e: Evidence, exp: Experiment, protocol: dict) -> dict:
    row = e.receipt("fm_ablation_ridge.json")
    spec = row["spec"]
    _require(
        row["contract"] == digest(spec)
        and spec["commit"] == exp.code
        and spec["schema"] == "stage4_fm_ablation_v1"
        and spec["arms"] == fm.ARMS
        and spec["weights"] == fm.WEIGHTS
        and spec["alpha_grid"] == list(fm.ALPHAS)
        and spec["minimum_training_labels"] == fm.MIN_FIT
        and spec["n_inner"] == fm.N_INNER
        and spec["dataset"] == fm.ridge_inputs(exp)
        and spec["bulk_fm_sha256"] == protocol["fm"]["bulk_sha"]
        and (row["n_folds"], row["n_configurations"]) == (24, 96)
        and set(row["artifacts"]) == {f"fm_ablation/{f}.json" for f in ALL_FOLDS},
        "Incomplete or inconsistent FM Ridge ablation",
    )
    records = []
    for f in exp.folds:
        ids = [arr.tolist() for arr in (f.train_idx, f.val_idx, f.test_idx)]
        key = digest([row["contract"], f.fold_name, f.split_sha256, ids])
        part = e.receipt(f"fm_ablation/{f.fold_name}.json", key)
        _require(
            part["fold_name"] == f.fold_name
            and part["protocol"] == f.protocol
            and set(part["arms"]) == {"A", "B", "C", "D"},
            "Wrong FM fold or arms",
        )
        records.append(part)
    _require(
        records == row["folds"] and _matches(row["protocols"], cleaned(fm._summarize(records))),
        "FM aggregation mismatch",
    )
    return {k: row[k] for k in ("n_folds", "n_configurations", "contract", "protocols")}


def _gates(e: Evidence) -> tuple[dict, dict, dict]:
    first, second, full = (
        e.receipt(name + ".json", e.manifest["contract"])
        for name in ("d1_gate", "m2_gate", "m3_complete")
    )
    _require(
        first["passed"] is True
        and d1_passed(first["paired"])
        and second["passed"] is True
        and second["d1"] == first["paired"],
        "M2 gate mismatch",
    )
    _require(
        set(second["artifacts"]) == {"d1_gate.json", *(f"results/m2/{f}.json" for f in S0_FOLDS)}
        and set(full["artifacts"]) == {"m2_gate.json", *(f"results/m3/{f}.json" for f in ALL_FOLDS)}
        and (full["n_folds"], full["n_core"], full["n_controls"]) == (24, 288, 384),
        "Incomplete M2/M3 receipts",
    )
    return first, second, full


def _peer(e: Evidence, ctx: FoldRun, tier: str) -> np.ndarray:
    f = ctx.fold
    base = f"peer_reference/{tier}/{f.fold_name}"
    meta = e.json(base + ".json")
    z = e.arrays(base + ".npz", {"test_idx", "test_mu", "drug_ids"}, strings=("drug_ids",))
    peer._validate(z["test_idx"], z["drug_ids"], z["test_mu"])
    _require(
        meta["contract"] == peer._contract(tier, f.fold_name, ctx.hashes["cached"])
        and meta["sha256"] == e.files[base + ".npz"]
        and np.array_equal(z["test_idx"], f.test_idx)
        and np.array_equal(z["drug_ids"], ctx.experiment.assets.bundle.drug_ids),
        "Peer test axes, inputs or snapshot mismatch",
    )
    return z["test_mu"]


def _confirm_m2(e: Evidence, rows: dict, records: list, peers: dict, first: dict, second: dict):
    """Recompute both paired comparisons, including the fixed historical references."""
    expected = {}
    for f in S0_FOLDS:
        name = f"results/d1/{f}.json"
        expected[name] = e.files[name]
        for tier in D1_FLOORS:
            for ext in ("json", "npz"):
                name = f"peer_reference/{tier}/{f}.{ext}"
                expected[name] = e.files[name]
            item = rows[f]["entries"]["D1/" + tier]
            root = f"runs/{f}/{item['slug']}/"
            for file in ("metrics.json", "panel.json"):
                expected[root + file] = e.files[root + file]
            expected[root + "student.pred.npz"] = item["pred_sha256"]
    _require(first["artifacts"] == expected, "Incomplete D1 original evidence")
    indexed = {(r["fold"], r["label"][3:]): r for r in records if r["label"].startswith("D1/")}
    ref = [indexed[f, next(iter(D1_FLOORS))] for f in S0_FOLDS]
    predictions = {}
    for tier in D1_FLOORS:
        predictions[tier] = np.vstack([indexed[f, tier]["pred"] for f in S0_FOLDS])
        predictions["peer/" + tier] = np.vstack([peers[f, tier] for f in S0_FOLDS])
    result = paired_d1(
        predictions,
        np.vstack([r["y"] for r in ref]),
        np.concatenate([r["groups"] for r in ref]),
        np.concatenate([np.repeat(r["fold"], len(r["groups"])) for r in ref]),
    )
    _require(d1_passed(result) and _matches(result, first["paired"]), "D1 paired recheck failed")
    current = cleaned(diagnose(rows, first["paired"]))
    _require(
        current["passed"]
        and all(_matches(second[k], v) for k, v in current.items())
        and all(
            _matches(current["diagnostics"]["D1/" + name]["scc"], result[name]["scc"])
            for name in D1_FLOORS
        ),
        "M2 diagnostics do not reproduce",
    )


def _selection(run: Run, meta: dict) -> None:
    """Audit the chosen seed and averaging strategy against stop-set scores."""
    trials = meta["replicates"]
    kinds = ("single", "ema") if run.ema else ("single",)
    expected = {(seed, k) for seed in SEEDS[: run.seeds] for k in kinds}
    _require(
        len(trials) == len(expected)
        and {(r["seed"], r["kind"]) for r in trials} == expected
        and all(0 < r["epoch"] <= run.epochs for r in trials),
        "Incomplete validation candidates",
    )
    best = max(
        trials, key=lambda r: (r["validation"]["per_drug_scc"], r["validation"]["z_centered_ndcg5"])
    )
    _require(
        meta["selection"] == "validation_only"
        and all(meta["selected_" + key] == best[key] for key in ("seed", "kind", "epoch"))
        and meta["validation"] == best["validation"]
        and meta["checkpoint"] == f"seed_{best['seed']}/{best['kind']}.pt"
        and meta["checkpoint"] in meta["artifacts"],
        "Selected checkpoint disagrees with validation",
    )


def _metadata(e: Evidence, ctx: FoldRun, runs: set[Run]) -> dict:
    f = ctx.fold
    stop, cal = validation_groups(
        f.val_idx,
        ctx.experiment.assets.canonical_source_groups,
        seed=1543 + f.fold_id + 100 * f.seed,
    )
    by_run = {}
    for run in runs:
        name = f"runs/{f.fold_name}/{run.slug}/metrics.json"
        meta = e.receipt(name, ctx.signature(run))
        _require(
            meta["code"] == ctx.experiment.code
            and meta["spec"] == asdict(run)
            and meta["slug"] == run.slug
            and meta["fold"] == f.fold_name
            and meta["protocol"] == f.protocol
            and meta["split_sha256"] == f.split_sha256
            and meta["input_hash"] == digest(ctx.experiment.signatures)
            and meta["teacher_sha256"] == ctx.hashes[run.teacher]
            and (meta["train_count"], meta["stop_count"], meta["cal_count"])
            == (len(f.train_idx), len(stop), len(cal)),
            f"Student fit contract mismatch: {name}",
        )
        if run.condition == "imputation":
            _require(meta.get("two_stage_ridge") is True, "Wrong imputation control")
        else:
            _selection(run, meta)
        by_run[run] = meta
    return by_run


def _trials(e: Evidence, ctx: FoldRun) -> tuple[dict, dict, dict]:
    """Rebuild the production grid from validation-only receipts, before reading test scores."""
    name = ctx.fold.fold_name
    screen = fold_screen()
    meta = _metadata(e, ctx, set(screen.values()))
    choices = choose_for_fold(
        {
            label: {
                "fold": name,
                "validation": meta[spec]["validation"],
                "deploy_ok": meta[spec]["deployment"]["budget_passed"],
            }
            for label, spec in screen.items()
        }
    )
    grids = {"d1": d1(), "m2": diagnostic_runs()} if name in S0_FOLDS else {}
    grids["m3"] = production_runs(s0_fold=name in S0_FOLDS, choices=choices)
    runs = {run for grid in grids.values() for run in grid.values()}
    meta.update(_metadata(e, ctx, runs.difference(meta)))
    rows, aliases = {}, defaultdict(list)
    for stage, grid in grids.items():
        selected = {} if stage == "d1" else choices
        key = digest(
            [stage, selected, {label: meta[run]["contract"] for label, run in grid.items()}]
        )
        row = e.receipt(f"results/{stage}/{name}.json", key)
        _require(
            row["choices"] == selected
            and row["fold"] == name
            and row["code"] == ctx.experiment.code
            and row["entries"].keys() == grid.keys(),
            f"Wrong {stage} trial grid: {name}",
        )
        rows[stage] = row
        if stage != "d1":
            for label, run in grid.items():
                aliases[run].append((label, row["entries"][label]))
    if "d1" in rows:
        _require(
            rows["d1"]["entries"] == {k: rows["m2"]["entries"][k] for k in d1()},
            "D1 model changed during M2",
        )
    return rows, aliases, meta


def _auxiliary(e: Evidence, ctx: FoldRun) -> dict:
    f = ctx.fold
    z = e.arrays(f"auxiliary/{f.fold_name}.npz", AUX)
    n = len(f.test_idx)
    _require(
        np.array_equal(z["test_idx"], f.test_idx)
        and z["teacher_mu"].shape
        == z["teacher_sigma"].shape
        == (n, len(ctx.experiment.assets.bundle.drug_ids))
        and (z["teacher_sigma"] > 0).all()
        and z["hallmark_test"].shape == (n, 67)
        and z["crispr_test"].shape == z["crispr_mask_test"].shape == (n, 400)
        and np.isin(z["crispr_mask_test"], [0, 1]).all(),
        f"Auxiliary axes or values mismatch: {f.fold_name}",
    )
    return z


def _biology(label: str) -> bool:
    return label in BIO_MODELS or label.startswith(("D4/", "D5/"))


def _student(e: Evidence, ctx: FoldRun, run: Run, entries: list, meta: dict) -> tuple[dict, dict]:
    """Score reduced predictions only after validation model choices have been verified."""
    f, b = ctx.fold, ctx.experiment.assets.bundle
    root = f"runs/{f.fold_name}/{run.slug}/"
    panel = e.json(root + "panel.json")
    idx = panel["indices"]
    artifacts = meta["artifacts"]
    _require(
        e.files[root + "panel.json"] == artifacts["panel.json"]
        and len(idx) == len(set(idx)) == run.k
        and all(type(i) is int and 0 <= i < len(b.ge_genes) for i in idx)
        and panel["genes"] == [b.ge_genes[i] for i in idx],
        f"Panel mismatch: {root}",
    )
    labels = [k for k, _ in entries]
    item = entries[0][1]
    _require(
        all(v == item for _, v in entries)
        and item["record_sha256"] == e.files[root + "metrics.json"]
        and item["slug"] == run.slug
        and item["spec"] == meta["spec"]
        and item["pred_sha256"] == artifacts["student.pred.npz"]
        and item["indices"] == idx
        and item["teacher_sha256"] == meta["teacher_sha256"]
        and item["student_sha256"] == artifacts.get(meta.get("checkpoint"))
        and item["validation"] == meta.get("validation")
        and item["validation_by_average"] == meta.get("validation_by_average")
        and all(item["metrics"][k] == v for k, v in meta["deployment"].items()),
        f"Student receipt mismatch: {root}",
    )
    averages = {"seed0", "ensemble"} if run.seeds > 1 and run.condition != "imputation" else set()
    if run.ema:
        averages.add("ema")
    views = {v.split("/")[1] for v in VIEWS} if "main/S3_AnyModal_Lite" in labels else set()
    _require(
        set(item["averaging"]) == averages and set(item["views"]) == views,
        f"Incomplete averaging or views: {root}",
    )
    if not any(k.startswith(("main/", "control/", "panel/", "D1/", "D4/", "D5/")) for k in labels):
        return panel, {}
    fields = {"test_idx", "test_mu"}
    if any(k.startswith("main/") for k in labels):
        fields.update({"test_sigma", "test_sigma_cal"})
        deployment = meta["deployment"]
        _require(
            all(len(deployment.get(k + "_sha256", "")) == 64 for k in ("int8", "fp32"))
            and deployment["int8_bytes"] > 0
            and deployment["fp32_bytes"] > 0
            and deployment["int8_mb"] == deployment["int8_bytes"] / 1e6,
            f"Missing or inconsistent ONNX receipts: {root}",
        )
    fields.update(f"test_{v}_{key}" for v in views for key in VARS)
    if any(_biology(k) for k in labels):
        fields.update({"test_hallmark", "test_crispr"})
    z = e.arrays(root + "student.pred.npz", fields)
    _require(np.array_equal(z["test_idx"], f.test_idx), f"Student test axes mismatch: {root}")
    for key in fields - {"test_idx"}:
        dim = {"test_hallmark": 67, "test_crispr": 400}.get(key, len(b.drug_ids))
        _require(
            z[key].shape == (len(f.test_idx), dim) and ("sigma" not in key or (z[key] > 0).all()),
            f"Invalid test array: {root}{key}",
        )
    scores = cleaned(student_scores(ctx, meta, {**z, "drug_ids": b.drug_ids}))
    _require(
        all(
            k in item["metrics"] and _matches(item["metrics"][k], v)
            for k, v in scores["primary"].items()
        )
        and _matches(item["views"], scores["views"]),
        f"Test scores do not reproduce: {root}",
    )
    return panel, z


def _record(base: dict, label: str, metrics: dict, pred=None) -> dict:
    _require(metrics["centered_ref_source"] == "train_fold", f"Unsafe references: {label}")
    keep = (*REPORT, "centered_ref_source", "n_pairs", "n_drugs_eval")
    if label.startswith("main/"):
        keep += ("opset", "fp32_max_abs_error", "int8_max_abs_error")
    return {
        **base,
        "label": label,
        "pred": pred,
        "metrics": {k: metrics[k] for k in keep if k in metrics},
    }


def _collect(e: Evidence, exp: Experiment, teachers: dict, l1000: np.ndarray) -> tuple:
    b = exp.assets.bundle
    tissues = {
        row["fold"]: ", ".join(row["test_groups"])
        for row in read_json(META / "p4_lto_s0.json")["folds"]
    }
    records, biology, m2, peers, choices = [], [], {}, {}, {}
    for f in exp.folds:
        name, idx = f.fold_name, f.test_idx
        print(f"[M4] Verifying {name}", flush=True)
        hashes = {k: teachers[k][name] for k in ("strict", "cached", "fm") if name in teachers[k]}
        refs = _drug_stats(b.y_matrix, b.obs_mask, f.train_idx)
        targets = {k: {"drug_ref_mean": refs[0], "drug_ref_std": refs[1]} for k in hashes}
        ctx = FoldRun(exp, f, Path(), torch.device("cpu"), targets, hashes)
        trials, by_run, meta = _trials(e, ctx)
        choices[name] = trials["m3"]["choices"]
        if name in S0_FOLDS:
            m2[name] = trials["m2"]
            for tier in D1_FLOORS:
                peers[name, tier] = _peer(e, ctx, tier)
        y, mask = b.y_matrix[idx], b.obs_mask[idx]
        groups = np.asarray(exp.assets.canonical_source_groups)[idx]
        common = {"protocol": f.protocol, "fold": name}
        base = {
            **common,
            "y": np.where(mask, y, np.nan),
            "groups": groups,
            "tissue": tissues[f.fold_id] if f.protocol == LTO else None,
        }
        aux = _auxiliary(e, ctx)
        anchors = {"super": aux["teacher_mu"], **_ridge(b, f, l1000)}
        for k, pred in anchors.items():
            sigma = aux["teacher_sigma"] if k == "super" else None
            metrics = score_matrix(y, mask, pred, refs, sigma)
            records.append(_record(base, f"anchor/{k}", metrics, pred))
        for run, entries in by_run.items():
            panel, z = _student(e, ctx, run, entries, meta[run])
            for label, entry in entries:
                records.append(_record(base, label, entry["metrics"], z.get("test_mu")))
                for view, scores in entry["views"].items():
                    records.append(_record(base, "view/" + view, scores, z[f"test_{view}_mu"]))
                for k, scores in entry["averaging"].items():
                    records.append(_record(base, f"averaging/{k}/{label}", scores))
                if label.startswith(("panel/", "D3/")):
                    biology.append({**common, "label": label, "panel": panel})
                if _biology(label):
                    biology.append(
                        {
                            **common,
                            "label": label,
                            "cell_ids": np.asarray(b.cell_ids)[idx],
                            "source_groups": groups,
                            "hallmark_true": aux["hallmark_test"],
                            "hallmark_pred": z["test_hallmark"],
                            "crispr_true": aux["crispr_test"],
                            "crispr_mask": aux["crispr_mask_test"],
                            "crispr_pred": z["test_crispr"],
                        }
                    )
    return records, biology, m2, peers, choices


def _summarize(e: Evidence, data: Path, witness: dict, cache: Path) -> tuple[dict, tuple]:
    first, second, full = _gates(e)
    exp, protocol = _experiment(e, data)
    mapping = _group_mapping(exp.assets)
    teachers = _teachers(e, protocol)
    fm_summary = _fm_summary(e, exp, protocol)
    genes = exp.assets.bundle.ge_genes
    l1000, refs = _references(e, genes)
    records, rows, m2, peers, choices = _collect(e, exp, teachers, l1000)
    runtime = e.json("runtime.json") if "runtime.json" in e.files else {}
    _require(
        runtime.keys() <= set(RUNTIME_FIELDS)
        and e.used == set(e.files)
        and all(isinstance(v, (str, int, float, bool, type(None))) for v in runtime.values()),
        "Unexpected metadata or unrecognized evidence members",
    )
    print("[M4] Rechecking paired D1 and M2", flush=True)
    _confirm_m2(e, m2, records, peers, first, second)
    print("[M4] Biological reconstruction and panel stability", flush=True)
    bio = biological_summary(rows, genes, **refs, n_boot=5000, seed=0)
    jaccard = {}
    for p in FOLDS:
        for k in (64, 128):
            panel = bio["protocols"][p]["panels"][f"panel/attr/{k}"]
            jaccard[f"{p}/{k}"] = panel["mean_jaccard"]
            jaccard[f"{p}/{k}/min"] = panel["min_jaccard"]
    exports_ok = all(
        r["metrics"]["opset"] == 17 and 0 <= r["metrics"]["fp32_max_abs_error"] < 1e-5
        for r in records
        if r["label"].startswith("main/")
    )
    compliance = {
        **witness,
        "onnx_receipts_passed": exports_ok,
        "onnx_passed": witness["onnx_passed"] if exports_ok else False,
        "m2_passed": second["passed"],
        "data_complete": True,
        "strict_oof_passed": True,
        "hallmark_pcc": bio["protocols"][LCO]["biology"]["main/S1_128_Lite"]["hallmark"][
            "mean_pcc"
        ],
    }
    print("[M4] Paired source-group bootstrap, 5000 replicates per contrast", flush=True)
    tables, paired, gate = analyze(
        records,
        n_boot=5000,
        jaccard=jaccard,
        compliance=compliance,
        cache_dir=cache,
    )
    bundle = {
        "schema": "stage4_results_v1",
        "status": "COMPLETE",
        "gate": gate,
        "d1_gate": {k: first[k] for k in ("paired", "passed")},
        "m2_gate": {k: v for k, v in second.items() if k not in ("contract", "artifacts")},
        "m3_complete": {k: full[k] for k in ("n_folds", "n_core", "n_controls")},
        "fm_ablation": fm_summary,
        "validation": compliance,
        "choices": choices,
        "runtime": runtime,
        "development_overlap": OVERLAP,
        "strict_teacher_audits": teachers["audits"],
        "source_group_mapping": mapping,
        "anchor_methods": {
            "super": "Historical Stage 3 test predictions. No strict refit substitution.",
            "fullge": "Stage 2 train-standardized GE Ridge, alpha 5000.",
            "l1000": "Stage 2 S0 plus train-standardized 944 RNA Ridge, alpha 1000.",
        },
    }
    return bundle, (tables, paired, bio)


def _diagnostic_receipts(e: Evidence) -> dict:
    """Report sealed estimates on early exit. Do not open labels or rerun any selection."""
    info = {"scope": "Cloud receipts only. No independent prediction recheck or Gate G3 decision."}
    m = e.manifest
    if "fm_ablation_ridge.json" in e.files:
        row = e.receipt("fm_ablation_ridge.json")
        _require(
            m["fm_ablation_complete"] is True
            and row["contract"] == digest(row["spec"])
            and row["spec"]["commit"] == m["code"]
            and row["spec"]["arms"] == fm.ARMS
            and row["n_folds"] == 24
            and row["n_configurations"] == 96
            and len(row["folds"]) == 24
            and {f["fold_name"] for f in row["folds"]} == set(ALL_FOLDS)
            and set(row["artifacts"]) == {f"fm_ablation/{f}.json" for f in ALL_FOLDS}
            and set(row["artifacts"]) <= e.files.keys(),
            "Incomplete diagnostic FM receipts",
        )
        recomputed = cleaned(fm._summarize(row["folds"]))
        _require(_matches(row["protocols"], recomputed), "FM figures do not match fold means")
        info["fm_ablation"] = recomputed
    if "d1_gate.json" not in e.files:
        _require(
            "m2_gate.json" not in e.files
            and m.get("d1_passed") is not True
            and m.get("m2_passed") is not True
            and not m["results"].get("m2")
            and not m["results"].get("m3"),
            "M2 receipt without D1",
        )
        failures = []
        for fold in m["results"]["d1"]:
            row = e.receipt(f"results/d1/{fold}.json")
            _require(
                fold in S0_FOLDS
                and row["fold"] == fold
                and row["code"] == m["code"]
                and set(row["entries"]) == set(d1()),
                "Unbound partial D1 fold",
            )
            for label, entry in row["entries"].items():
                metrics = entry["metrics"]
                params, size = metrics.get("deploy_params"), metrics.get("int8_bytes")
                _require(
                    type(params) is int
                    and params > 0
                    and type(size) is int
                    and size > 0
                    and metrics["budget_passed"] is (params <= 650_000 and size <= 850_000),
                    "Inconsistent D1 deployment receipt",
                )
                if not metrics["budget_passed"]:
                    failures.append(
                        {"fold": fold, "label": label, "deploy_params": params, "int8_bytes": size}
                    )
        if failures:
            info["stop"] = "D1 deployment budget failed. No M3 release."
            info["deployment_failures"] = failures
        return info
    sig = m["contract"]
    first = e.receipt("d1_gate.json", sig)
    pairs = first["paired"]
    _require(
        set(m["results"]["d1"]) == set(S0_FOLDS)
        and set(pairs) == set(D1_FLOORS)
        and first["passed"] is m["d1_passed"] is d1_passed(pairs),
        "Contradictory D1 receipts",
    )
    reports = []
    for fold in S0_FOLDS:
        path = f"results/d1/{fold}.json"
        row = e.receipt(path)
        _require(
            first["artifacts"].get(path) == e.files[path]
            and row["fold"] == fold
            and row["code"] == m["code"]
            and set(row["entries"]) == set(d1()),
            "Unbound D1 fold",
        )
        reports.append(row)
    scores = {}
    for tier, (historical, floor) in D1_FLOORS.items():
        entries = [r["entries"]["D1/" + tier] for r in reports]
        values = [item["metrics"]["per_drug_scc"] for item in entries]
        pair = pairs[tier]
        _require(
            all(x["metrics"]["budget_passed"] is True for x in entries)
            and np.isfinite(values).all()
            and np.isclose(np.mean(values), pair["scc"]),
            "D1 scores do not match the five fold estimates",
        )
        scores[tier] = {
            "historical_15_fold_scc": historical,
            "stage1_floor": floor,
            "fold_scc": values,
            **{
                k: pair.get(k)
                for k in (
                    "scc",
                    "peer_reproduction_scc",
                    "delta_mean",
                    "ci_low",
                    "ci_high",
                    "wilcoxon_p",
                    "bh_fdr_q",
                    "n_boot",
                    "n_boot_valid",
                    "n_source_groups",
                )
            },
        }
    info["d1"] = scores
    if "m2_gate.json" in e.files:
        second = e.receipt("m2_gate.json", sig)
        _require(
            second["d1"] == pairs
            and second["passed"] is m["m2_passed"]
            and second["artifacts"].get("d1_gate.json") == e.files["d1_gate.json"]
            and (first["passed"] or second["passed"] is False),
            "Contradictory M2 receipts",
        )
        if not first["passed"]:
            info["stop"] = "D1 failed. No M3 release."
        elif not second["passed"]:
            info["stop"] = "M2 failed. No M3 release."
        info["m2_checks"] = second.get("checks", {"d1": first["passed"]})
        info["m2_mean_scc"] = {
            k: v["scc"] for k, v in second.get("diagnostics", {}).items() if k in diagnostic_runs()
        }
    return info


def run(
    evidence: Path,
    out: Path,
    *,
    data: Path = ROOT / "data/processed",
    verification: Path | None = None,
    partial: bool = False,
) -> dict:
    """Publish aggregate JSON only. The final marker binds all three prior outputs."""
    for root in (data, ROOT / "data", ROOT / "configs", STAGE3):
        _require(
            not out.resolve().is_relative_to(root.resolve()), "Choose a separate output directory"
        )
    manifest = verify_evidence(evidence)
    _check_manifest(manifest, partial=partial)
    provenance = {
        "code": manifest["code"],
        "contract": manifest["contract"],
        "evidence_sha256": sha256_file(evidence),
        "schema": manifest["schema"],
        "verification_sha256": sha256_file(verification) if verification and not partial else None,
    }
    if partial:
        # No test labels, selection, inference or G3 in progress-only mode.
        with ZipFile(evidence) as archive:
            diagnostics = _diagnostic_receipts(Evidence(archive, manifest))
        summary = {
            "diagnostics": diagnostics,
            "schema": "stage4_progress_v1",
            "status": "PARTIAL",
            "provenance": provenance,
            "reported_by_export": {
                k: manifest[k]
                for k in (
                    "d1_passed",
                    "m2_passed",
                    "m3_complete",
                    "fm_ablation_complete",
                    "results",
                )
            },
            "development_overlap": OVERLAP,
        }
        write_summary(out / "stage4_partial_summary.json", summary)
        return summary
    witness = _verification(verification, manifest)
    marker = out / BUNDLE
    if marker.exists():
        _require(
            read_json(marker)["provenance"]["evidence_sha256"] == provenance["evidence_sha256"],
            "A different experiment already occupies this output directory",
        )
    with ZipFile(evidence) as archive, threadpool_limits(limits=2, user_api="blas"):
        bundle, values = _summarize(
            Evidence(archive, manifest), data, witness, out / ".cache/paired"
        )
    files = [out / name for name in OUTPUTS]
    for path, payload in zip(files, values, strict=True):
        write_summary(path, cleaned(payload))
    return publish(marker, {**bundle, "provenance": provenance}, files)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evidence", type=Path, required=True, help="Private ZIP and .zip.sha256 sidecar"
    )
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    p.add_argument("--partial", action="store_true", help="Progress only, no M4 or Gate G3")
    p.add_argument(
        "--verification",
        type=Path,
        help="Independent JSON attestation bound to code and contract. "
        "Optional boolean fields: " + ", ".join(WITNESS) + ". Missing checks remain unevaluated.",
    )
    args = p.parse_args(argv)
    result = run(
        args.evidence,
        args.out_dir,
        data=args.data_dir,
        verification=args.verification,
        partial=args.partial,
    )
    if args.partial:
        print("[M4] Progress summary only. No formal decision.")
    else:
        print(f"[M4] Gate G3 {result['gate']['status']}. Results in {args.out_dir / BUNDLE}")


if __name__ == "__main__":
    main()
