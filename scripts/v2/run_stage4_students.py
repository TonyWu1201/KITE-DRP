"""Stage 4 locked M0/M2/M3 orchestrator. Use python -m scripts.v2.run_stage4_students."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scripts.v2 import reproduce_stage4_peer, run_stage3_fm_ablation
from threadpoolctl import threadpool_limits

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.distill.assets import (
    META,
    Experiment,
    cleaned,
    digest,
    load_experiment,
    publish,
    read_json,
    read_teacher,
    restore,
    verified_fm,
    verify_stage3_oof,
)
from kite_drp.v2.distill.gate import S0_FOLDS, d1_passed, diagnose, paired_d1
from kite_drp.v2.distill.protocol import (
    D1_FLOORS,
    Run,
    choose_for_fold,
    d1,
    diagnostic_runs,
    fold_screen,
    production_runs,
)
from kite_drp.v2.distill.runner import FoldRun, run_one, test_scores
from kite_drp.v2.models.sentinel import reference_indices
from kite_drp.v2.teachers import resolve_device, write_summary
from kite_drp.v2.teachers.data_bridge import FoldSplit
from kite_drp.v2.teachers.oof_cache import OOFRunConfig, build_or_load_fold_oof_cache
from kite_drp.v2.teachers.t_fm_priv import NeuralTeacherConfig


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage", required=True, choices=["verify", "m0-cpu", "m0-s0", "m2", "m3", "all"]
    )
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--v2-data-dir", type=Path, required=True)
    p.add_argument("--splits-dir", type=Path, default=META)
    p.add_argument("--fm-dir", type=Path, required=True)
    p.add_argument("--oof-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--gbdt-jobs", type=int, default=-1)
    p.add_argument("--resume", action="store_true", required=True)
    args = p.parse_args(argv)
    if args.gbdt_jobs == 0:
        p.error("--gbdt-jobs cannot be zero")
    for src in (args.data_dir, args.v2_data_dir, args.splits_dir, args.fm_dir, args.oof_dir):
        src, out = src.resolve(), args.out_dir.resolve()
        if src.is_relative_to(out) or out.is_relative_to(src):
            p.error("Stage 4 output must be separate from every input")
    return args


def _grid(rows: dict[str, Run]) -> dict:
    return {k: asdict(v) for k, v in sorted(rows.items())}


def protocol_hash(exp: Experiment, original: dict) -> str:
    return digest(
        {
            "schema": "stage4.1",
            "commit": exp.code,
            "inputs": exp.signatures,
            "original": original,
            "m2": _grid(diagnostic_runs()),
            "m3": _grid(production_runs(s0_fold=True)),
            "d1_floors": D1_FLOORS,
        }
    )


def _strict_path(out: Path, f: FoldSplit, key: str) -> Path:
    if key == "fm":
        return out / "strict_oof_fm_s0"
    return out / ("strict_oof_s0" if f.fold_name in S0_FOLDS else "strict_oof_full")


def build_teachers(args, exp: Experiment, fm: dict, f: FoldSplit, *, include_fm: bool):
    """Always refit both strict teachers on s0. Reuse the tabular models across modes."""
    import lightgbm  # noqa: F401

    tab = {}
    for key in ("strict", "fm") if include_fm else ("strict",):
        started = perf_counter()
        mode = "t_fm" if key == "fm" else "t_priv_full"
        config = OOFRunConfig(
            device=args.device,
            neural_mode=mode,
            gbdt_backend="lightgbm",
            gbdt_n_jobs=args.gbdt_jobs,
            neural_config=NeuralTeacherConfig(patience=21),
            save_pillar_oof=True,
            strict_nested_stacking=True,
        )
        path = _strict_path(args.out_dir, f, key)
        result = build_or_load_fold_oof_cache(
            exp.assets,
            f,
            fm["drug"],
            fm["bulk"],
            fm["drug_sha"],
            fm["bulk_sha"],
            path,
            config=config,
            resume=True,
            precomputed_tab=tab,
        )
        if (
            result["gbdt_backend"] != "lightgbm"
            or result["neural_mode"] != mode
            or not result.get("strict_nested_stacking")
            or result["n_pillar_fits"] != 15
        ):
            raise ValueError(f"Invalid strict teacher for {f.fold_name}/{key}")
        print(
            f"[Strict-OOF] {f.fold_name}/{key} verified in {perf_counter() - started:.1f}s",
            flush=True,
        )


def context(args, exp, f, original, *, diagnostic: bool) -> FoldRun:
    targets, hashes = {}, {}
    for name in ("strict", "fm", "cached") if diagnostic else ("strict",):
        mode = "t_fm" if name == "fm" else "t_priv_full"
        if name == "cached":
            sha = original[f.fold_name]
            file = args.oof_dir / f"{f.fold_name}.npz"
        else:
            root = _strict_path(args.out_dir, f, name)
            meta = read_json(root / "metrics" / f"{f.fold_name}.json")
            if (
                not meta.get("strict_nested_stacking")
                or meta.get("neural_mode") != mode
                or meta.get("gbdt_backend") != "lightgbm"
                or not meta["leakage_audit_passed"]
            ):
                raise ValueError("Teacher metadata mismatch")
            file = root / "oof" / f"{f.fold_name}.npz"
            sha = meta["oof_npz_sha256"]
        targets[name] = read_teacher(file, sha, exp.assets, f, strict=name != "cached", mode=mode)
        hashes[name] = sha
        if targets[name]["oof_cell_latent"].shape[1] != 192:
            raise ValueError("Unexpected teacher latent width")
    return FoldRun(exp, f, args.out_dir, resolve_device(args.device), targets, hashes)


def _fit_all(ctx: FoldRun, grid: dict[str, Run]) -> dict:
    finished = {}
    for spec in dict.fromkeys(grid.values()):
        finished[spec] = run_one(ctx, spec)
    return {key: finished[v] for key, v in grid.items()}


def _choose(meta: dict) -> dict:
    slim = {
        key: {
            "validation": meta[key]["validation"],
            "fold": meta[key]["fold"],
            "deploy_ok": meta[key]["deployment"]["budget_passed"],
        }
        for key in fold_screen()
    }
    return choose_for_fold(slim)


def _evaluate(ctx: FoldRun, fits: dict, stage: str, choices: dict) -> dict:
    """Only reached after recording immutable, fold-local validation choices."""
    path = ctx.out / "results" / stage / f"{ctx.fold.fold_name}.json"
    key = digest([stage, choices, {k: v["contract"] for k, v in fits.items()}])
    if path.is_file():
        return restore(path, key)
    entries = {}
    scores = {}
    for label, meta in fits.items():
        folder = ctx.root / meta["slug"]
        if meta["slug"] not in scores:
            with np.load(folder / "student.pred.npz", allow_pickle=False) as arr:
                scores[meta["slug"]] = test_scores(ctx, meta, arr)
        result = scores[meta["slug"]]
        panel = read_json(folder / "panel.json")
        entries[label] = {
            "slug": meta["slug"],
            "spec": meta["spec"],
            "validation": meta.get("validation"),
            "metrics": result["primary"],
            "views": result["views"],
            "averaging": result["averaging"],
            "validation_by_average": meta.get("validation_by_average"),
            "indices": panel["indices"],
            "student_sha256": meta["artifacts"].get(meta.get("checkpoint")),
            "pred_sha256": meta["artifacts"]["student.pred.npz"],
            "teacher_sha256": meta["teacher_sha256"],
            "record_sha256": sha256_file(folder / "metrics.json"),
        }
    return publish(
        path,
        {
            "contract": key,
            "entries": entries,
            "choices": choices,
            "fold": ctx.fold.fold_name,
            "code": ctx.experiment.code,
        },
        [],
    )


def _peer_args(args):
    return [
        "--data-dir",
        str(args.data_dir.resolve()),
        "--oof-dir",
        str(args.oof_dir.resolve()),
        "--v2-data-dir",
        str(args.v2_data_dir.resolve()),
        "--out-dir",
        str(args.out_dir.resolve()),
        "--device",
        args.device,
        "--resume",
    ]


def _d1_files(out: Path) -> list[Path]:
    """Bind the actual paired evidence, including both students' row order and source."""
    files = []
    for fold in S0_FOLDS:
        files.append(out / "results/d1" / f"{fold}.json")
        for name in D1_FLOORS:
            peer = out / "peer_reference" / name
            files.extend([peer / f"{fold}.json", peer / f"{fold}.npz"])
            student = out / "runs" / fold / d1()["D1/" + name].slug
            files.extend(student / f for f in ("metrics.json", "student.pred.npz", "panel.json"))
    return files


def _checked_d1(out: Path, contract: str) -> dict:
    result = restore(out / "d1_gate.json", contract)
    expected = {p.relative_to(out).as_posix() for p in _d1_files(out)}
    if set(result["artifacts"]) != expected:
        raise ValueError("D1 needs complete paired evidence from both students")
    if result.get("passed") is not d1_passed(result["paired"]):
        raise ValueError("Inconsistent D1 gate")
    return result


def run_d1(args, exp, original, contract):
    out = args.out_dir
    b = exp.assets.bundle
    folds = [f for f in exp.folds if f.fold_name in S0_FOLDS]
    ref, actual = {}, {}
    for f in folds:
        ctx = context(args, exp, f, original, diagnostic=False)
        actual[f.fold_name] = _fit_all(ctx, d1())
    # All ten student checkpoints now exist. No choice is made from their test scores.
    reproduce_stage4_peer.main(_peer_args(args))
    for fold in folds:
        for name in D1_FLOORS:
            ref[(name, fold.fold_name)] = reproduce_stage4_peer.load_peer_reference(
                out,
                name,
                fold.fold_name,
                test_idx=fold.test_idx,
                drug_ids=b.drug_ids,
                oof_sha256=original[fold.fold_name],
            )
    predictions, truth, groups, ids = (
        {k: [] for name in D1_FLOORS for k in (name, "peer/" + name)},
        [],
        [],
        [],
    )
    for f in folds:
        ctx = context(args, exp, f, original, diagnostic=False)
        row = _evaluate(ctx, actual[f.fold_name], "d1", {})
        idx = f.test_idx
        truth.append(np.where(b.obs_mask[idx], b.y_matrix[idx], np.nan))
        groups.extend(np.asarray(exp.assets.canonical_source_groups)[idx])
        ids.extend([f.fold_name] * len(idx))
        for name in D1_FLOORS:
            entry = row["entries"]["D1/" + name]
            with np.load(ctx.root / entry["slug"] / "student.pred.npz", allow_pickle=False) as z:
                predictions[name].append(z["test_mu"])
            predictions["peer/" + name].append(ref[(name, f.fold_name)])
            if not entry["metrics"]["budget_passed"]:
                raise ValueError(f"D1 model outside deployment limits: {name}")
    if len(groups) != len(b.cell_ids) or set(groups) != set(exp.assets.canonical_source_groups):
        raise ValueError("Incomplete D1 coverage")
    result = paired_d1(
        {k: np.vstack(v) for k, v in predictions.items()},
        np.vstack(truth),
        np.asarray(groups),
        np.asarray(ids),
    )
    return publish(
        out / "d1_gate.json",
        {
            "contract": contract,
            "paired": result,
            "historical_source": "peer LCO 15 folds, fixed reference",
            "paired_source": "Reproduction of "
            + reproduce_stage4_peer.PEER_COMMIT
            + " on p1_lco_s0",
            "passed": d1_passed(result),
        },
        _d1_files(out),
    )


def run_m2(args, exp, original, contract):
    out = args.out_dir
    gate = out / "d1_gate.json"
    d1_result = (
        _checked_d1(out, contract) if gate.is_file() else run_d1(args, exp, original, contract)
    )
    if not d1_passed(d1_result["paired"]):
        print("[STOP] D1 not passed. No further student experiments or 24-fold run.", flush=True)
        return publish(
            out / "m2_gate.json",
            {
                "contract": contract,
                "passed": False,
                "d1": d1_result["paired"],
                "reason": "D1 failed",
            },
            [gate],
        )
    records = {}
    files = [gate]
    for f in exp.folds:
        if f.fold_name not in S0_FOLDS:
            continue
        ctx = context(args, exp, f, original, diagnostic=True)
        fits = _fit_all(ctx, diagnostic_runs())
        choice = _choose(fits)
        write_summary(out / "choices" / f"{f.fold_name}.json", choice)
        records[f.fold_name] = _evaluate(ctx, fits, "m2", choice)
        files.append(out / "results/m2" / f"{f.fold_name}.json")
    outcome = diagnose(records, d1_result["paired"])
    return publish(out / "m2_gate.json", {"contract": contract, **outcome}, files)


def require_m2(out: Path, contract: str) -> dict:
    """Check the actual, complete D1-D5 evidence, not an editable boolean switch."""
    if not (out / "m2_gate.json").is_file():
        raise ValueError("M3 blocked until M2 has passed")
    gate = restore(out / "m2_gate.json", contract)
    if not gate.get("passed"):
        raise ValueError("M3 blocked by M2")
    first = _checked_d1(out, contract)
    if not d1_passed(first["paired"]) or first["paired"] != gate["d1"]:
        raise ValueError("D1 failed or inconsistent")
    expected = {"d1_gate.json", *(f"results/m2/{name}.json" for name in S0_FOLDS)}
    if set(gate["artifacts"]) != expected:
        raise ValueError("Incomplete M2 evidence manifest")
    records = {name: restore(out / "results/m2" / f"{name}.json") for name in S0_FOLDS}
    for fold_name, row in records.items():
        if row["fold"] != fold_name or {k: r["spec"] for k, r in row["entries"].items()} != _grid(
            diagnostic_runs()
        ):
            raise ValueError("D1-D5 trial mismatch")
        choices = choose_for_fold(
            {
                key: {
                    "fold": fold_name,
                    "validation": row["entries"][key]["validation"],
                    "deploy_ok": row["entries"][key]["metrics"]["budget_passed"],
                }
                for key in fold_screen()
            }
        )
        if choices != row["choices"]:
            raise ValueError("M2 choices do not match fold-local validation")
        original = restore(out / "results/d1" / f"{fold_name}.json")
        if original["entries"] != {k: row["entries"][k] for k in d1()}:
            raise ValueError("D1 evaluated checkpoints changed during M2")
    current = diagnose(records, first["paired"])
    if not current["passed"] or any(gate[k] != cleaned(v) for k, v in current.items()):
        raise ValueError("M2 evidence changed")
    for name in D1_FLOORS:
        if not np.isclose(current["diagnostics"]["D1/" + name]["scc"], gate["d1"][name]["scc"]):
            raise ValueError("M2/D1 point estimates do not match")
    return records


def run_m3(args, exp, fm, original, contract):
    out = args.out_dir
    m2 = require_m2(out, contract)
    files = [out / "m2_gate.json"]
    for f in exp.folds:
        # Remaining strict fits are deliberately behind the fail-fast gate.
        build_teachers(args, exp, fm, f, include_fm=False)
        ctx = context(args, exp, f, original, diagnostic=False)
        if f.fold_name in m2:
            choice = m2[f.fold_name]["choices"]
        else:
            choice = _choose(_fit_all(ctx, fold_screen()))
        write_summary(out / "choices" / f"{f.fold_name}.json", choice)
        runs = production_runs(s0_fold=f.fold_name in S0_FOLDS, choices=choice)
        fits = _fit_all(ctx, runs)
        _evaluate(ctx, fits, "m3", choice)
        files.append(out / "results/m3" / f"{f.fold_name}.json")
        print(f"[M3] {f.fold_name} complete, {len(files) - 1}/24", flush=True)
    if len(files) != 25:
        raise ValueError("Incomplete M3")
    return publish(
        out / "m3_complete.json",
        {"contract": contract, "n_folds": 24, "n_core": 288, "n_controls": 384},
        files,
    )


def _check_axes(exp: Experiment) -> dict[str, int]:
    """Fail before any fitting if a frozen pathway, panel or source axis was substituted."""
    a = exp.assets
    b = a.bundle
    counts = {
        "canonical_sources": len(set(a.canonical_source_groups)),
        "genes": len(b.ge_genes),
        "l1000": len(reference_indices(b.ge_genes, exp.panels, "l1000")),
        "oncokb": len(reference_indices(b.ge_genes, exp.panels, "cosmic")),
        "pathways": len(a.hallmark_names),
        "crispr_genes": len(a.crispr_genes),
        "crispr_observed_cells": int(np.asarray(a.crispr_mask).sum()),
    }
    if counts != {
        "canonical_sources": 715,
        "genes": 18396,
        "l1000": 944,
        "oncokb": 1027,
        "pathways": 67,
        "crispr_genes": 400,
        "crispr_observed_cells": 538,
    } or list(a.canonical_source_groups) != list(b.cell_source_groups):
        raise ValueError(f"Unexpected input axes relative to the Stage 2 manifest: {counts}")
    return counts


def execute(args: argparse.Namespace) -> bool:
    out = args.out_dir
    original = verify_stage3_oof(args.oof_dir)
    exp = load_experiment(args.data_dir, args.v2_data_dir, args.splits_dir)
    fm = verified_fm(args.fm_dir, exp.assets)
    contract = protocol_hash(exp, original)
    historical = args.oof_dir.parent / "ablation/t_fm/oof"
    old = {
        k: sha256_file(historical / f"{k}.npz")
        for k in S0_FOLDS
        if (historical / f"{k}.npz").is_file()
    }
    preflight = {
        "axes": _check_axes(exp),
        "contract": contract,
        "code": exp.code,
        "data": exp.signatures,
        "oof": original,
        "historical_t_fm": old,
        "fm": {k: v for k, v in fm.items() if k.endswith("_sha")},
        "device": str(resolve_device(args.device)),
        "n_splits": len(exp.folds),
        "n_external_locked": len(exp.assets.holdout_lock["holdout_cell_ids"]),
        "protocol": {
            "diagnostics": _grid(diagnostic_runs()),
            "d1_floors": D1_FLOORS,
            "bootstrap": 5000,
            "seed": 0,
            "panel_primary": "attr",
            "student_selection": "fold-local validation only",
        },
    }
    path = out / "protocol.json"
    if path.is_file() and read_json(path).get("contract") != contract:
        raise ValueError(
            "Stage 4 cache contract mismatch. Preserve the old run and use a new root."
        )
    write_summary(path, preflight)
    print(
        f"[verified] {len(original)} OOF hashes, 2 FM, 24 splits, 229 external cells locked",
        flush=True,
    )
    if args.stage == "verify":
        return True
    if args.stage == "m3":
        require_m2(out, contract)
    if args.stage in ("m0-cpu", "all", "m2", "m0-s0"):
        run_stage3_fm_ablation.run(exp, fm, out)
    if args.stage == "m0-cpu":
        return True
    if args.stage != "m3":
        for f in exp.folds:
            if f.fold_name in S0_FOLDS:
                build_teachers(args, exp, fm, f, include_fm=True)
        if args.stage == "m0-s0":
            return True
        result = run_m2(args, exp, original, contract)
        if not result["passed"]:
            return False
        print("[M2] passed. Production is now eligible.", flush=True)
    if args.stage in ("all", "m3"):
        run_m3(args, exp, fm, original, contract)
    return True


def main(argv=None):
    args = parse(argv)
    # Keep native libraries from spawning a full CPU pool in each per-drug job.
    threads = min(2, os.cpu_count() or 1)
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads, user_api="blas"):
        if not execute(args):
            raise SystemExit(4)


if __name__ == "__main__":
    main()
