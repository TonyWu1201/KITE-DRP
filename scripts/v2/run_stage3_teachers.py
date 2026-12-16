"""Compare Stage 3 teachers on LCO s0, then build the locked 24-fold OOF cache."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.teachers import atomic_output, write_summary
from kite_drp.v2.teachers.data_bridge import (
    FoldSplit,
    Stage3Assets,
    load_all_stage3_folds,
    load_stage3_assets,
)
from kite_drp.v2.teachers.oof_cache import (
    OOFRunConfig,
    build_or_load_fold_oof_cache,
    select_ablation_winner,
)
from kite_drp.v2.teachers.t_fm_priv import NeuralTeacherConfig, TeacherMode
from kite_drp.v2.teachers.t_tab import build_inner_fold_views, fit_predict_per_drug_catboost

type Summary = dict[str, Any]
MODES: tuple[TeacherMode, ...] = ("t_fm", "t_priv_cross", "t_priv_full")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["s0-ablation", "full-24"])
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--v2-data-dir", type=Path)
    parser.add_argument("--local-v2-dir", type=Path)
    parser.add_argument("--splits-dir", type=Path)
    parser.add_argument("--fm-dir", type=Path, default=Path("experiments/v2/stage3/fm"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/v2/stage3"))
    parser.add_argument("--neural-mode", choices=MODES, help="Override the R3 winner for full-24")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=21)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--n-inner-folds", type=int, default=5)
    parser.add_argument("--gbdt-backend", choices=["auto", "lightgbm", "xgboost"], default="auto")
    parser.add_argument("--gbdt-max-bin", type=int, default=63)
    parser.add_argument("--gbdt-jobs", type=int, default=-1)
    parser.add_argument("--gbdt-prefer", choices=["threads", "processes"], default="threads")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--probe-catboost", action="store_true", help="Time one s0 inner fold")
    args = parser.parse_args(argv)
    if args.neural_mode and args.stage != "full-24":
        parser.error("--neural-mode applies only to full-24")
    if args.probe_catboost and args.stage != "s0-ablation":
        parser.error("--probe-catboost applies only to s0-ablation")
    return args


def _load_fm(
    path: Path, summary: Path, ids_key: str, key: str, expected_ids: list[str]
) -> tuple[np.ndarray, str]:
    digest = sha256_file(path)
    if summary.is_file() and json.loads(summary.read_text(encoding="utf-8"))["sha256"] != digest:
        raise ValueError(f"FM SHA-256 mismatch: {path}")
    with np.load(path) as data:
        if data[ids_key].astype(str).tolist() != expected_ids:
            raise ValueError(f"FM ID order mismatch: {path}")
        values = data[key]
    if values.ndim != 2 or len(values) != len(expected_ids) or not np.isfinite(values).all():
        raise ValueError(f"Invalid FM matrix: {path}")
    return values, digest


def _folds(root: Path | None, assets: Stage3Assets, ablation: bool) -> list[FoldSplit]:
    if root is None:
        root = Path("data/splits")
        if not (root / "p1_lco_s0.json").is_file():
            root = Path(__file__).resolve().parents[2] / "configs/v2/stage2_meta"
    seeds = (0,) if ablation else (0, 1, 2)
    protocols = ("p1_lco",) if ablation else ("p1_lco", "p4_lto")
    folds = load_all_stage3_folds(root, assets.bundle, protocols=protocols, lco_seeds=seeds)
    expected = {("p1_lco", seed, i) for seed in seeds for i in range(5)}
    if not ablation:
        expected.update(("p4_lto", 0, i) for i in range(9))
    actual = {(f.protocol, f.seed, f.fold_id) for f in folds}
    if actual != expected or len(folds) != len(expected):
        raise ValueError("Missing, duplicate or unexpected Stage 3 folds")
    return folds


def _probe_catboost(
    assets: Stage3Assets, bulk: np.ndarray, fold: FoldSplit, config: OOFRunConfig
) -> Summary:
    """Time one training-only split without changing the set of stacking pillars."""
    idx = fold.train_idx
    groups = np.asarray(assets.canonical_source_groups)[idx]
    fit, held = next(GroupKFold(config.n_inner_folds).split(idx, groups=groups))
    train, valid = idx[fit], idx[held]
    views = build_inner_fold_views(assets, bulk, train, valid)
    start = perf_counter()
    try:
        fit_predict_per_drug_catboost(
            views,
            views["target_drug_feats"],
            assets.bundle.y_matrix,
            assets.bundle.obs_mask,
            train,
            valid,
            seed=config.seed_base,
            n_jobs=config.gbdt_n_jobs,
            prefer=config.gbdt_prefer,
        )
    except ImportError as exc:
        return {"available": False, "reason": str(exc)}
    return {"available": True, "elapsed_seconds": perf_counter() - start}


def _ablation_scores(rows: list[Summary]) -> Summary:
    scores = {}
    for model in ("super", "neural"):
        for key, suffix in (("per_drug_scc", "scc"), ("centered_ndcg5", "centered_ndcg5")):
            values = [row[f"{model}_val_metrics"][key] for row in rows]
            if len(values) != 5 or any(v is None or not math.isfinite(v) for v in values):
                raise ValueError(f"R3 requires five finite validation scores for {model}/{key}")
            scores[f"{model}_{suffix}"] = mean(values)
    return scores


def _promote(out: Path, mode: TeacherMode, rows: list[Summary]) -> None:
    for row in rows:
        name = row["fold_name"]
        path = Path("oof") / f"{name}.npz"
        source = out / "ablation" / mode / path
        if sha256_file(source) != row["oof_npz_sha256"]:
            raise ValueError(f"Cannot promote damaged OOF cache: {source}")
        with source.open("rb") as stream, atomic_output(out / path) as target:
            shutil.copyfileobj(stream, target)
        write_summary(out / "metrics" / f"{name}.json", row)


def _aggregate(records: list[Summary]) -> Summary:
    """Report sample SD and coverage, leaving undefined metrics null in strict JSON."""
    result = {}
    for key, item in records[0].items():
        if isinstance(item, str):
            continue
        values = [r[key] for r in records if r[key] is not None]
        result[key] = {
            "mean": mean(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None,
            "n": len(values),
        }
    return result


def _full_summary(rows: list[Summary]) -> Summary:
    protocols = {}
    for protocol in ("p1_lco", "p4_lto"):
        group = [r for r in rows if r["protocol"] == protocol]
        protocols[protocol] = {
            "n_folds": len(group),
            "super_test_metrics": _aggregate([r["super_test_metrics"] for r in group]),
            "pillar_test_metrics": {
                key: _aggregate([r["pillar_test_metrics"][key] for r in group])
                for key in group[0]["pillar_test_metrics"]
            },
            "pillar_weights": _aggregate([r["pillar_weights"] for r in group]),
        }
    passed = sum(r["leakage_audit_passed"] for r in rows)
    return {
        "neural_mode": rows[0]["neural_mode"],
        "n_folds": len(rows),
        "leakage_audit_passed": passed == len(rows),
        "leakage_audit_count": passed,
        "leakage_audit_summary": f"{passed}/{len(rows)}",
        "gbdt_backends": {r["fold_name"]: r["gbdt_backend"] for r in rows},
        "oof_sha256_manifest": {f"oof/{r['fold_name']}.npz": r["oof_npz_sha256"] for r in rows},
        "protocols": protocols,
    }


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    ablation = args.stage == "s0-ablation"
    out, fm = args.out_dir, args.fm_dir
    decision_path = out / "s0_ablation_decision.json"
    selected = args.neural_mode
    if not ablation and selected is None and decision_path.is_file():
        selected = json.loads(decision_path.read_text(encoding="utf-8"))["winner"]
        if selected not in MODES:
            raise ValueError(f"Invalid R3 winner: {selected}")
    modes = MODES if ablation else (selected or "t_priv_full",)
    config = OOFRunConfig(
        n_inner_folds=args.n_inner_folds,
        gbdt_backend=args.gbdt_backend,
        gbdt_max_bin=args.gbdt_max_bin,
        gbdt_n_jobs=args.gbdt_jobs,
        gbdt_prefer=args.gbdt_prefer,
        device=args.device,
        neural_config=NeuralTeacherConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            eval_every=args.eval_every,
        ),
    )
    local = args.local_v2_dir or args.processed_dir / "v2"
    assets = load_stage3_assets(args.processed_dir, args.v2_data_dir or local, local)
    available = {
        "hallmark": assets.hallmark_weights is not None,
        "crispr": assets.crispr_scores is not None,
        "ctrpv2": assets.ctrp_augment is not None,
        "prism": assets.prism_augment is not None,
    }
    print(f"Available auxiliary inputs: {available}", flush=True)
    folds = _folds(args.splits_dir, assets, ablation)
    drugs, drug_sha = _load_fm(
        fm / "drug_fm_embeddings.npz",
        fm / "drug_fm_summary.json",
        "compound_uid",
        "drug_fused",
        assets.bundle.drug_ids,
    )
    bulk, bulk_sha = _load_fm(
        fm / "bulk_rna_cell_embs.npz",
        fm / "bulk_rna_fm_summary.json",
        "gdsc2_ids",
        "gdsc2_embeddings",
        assets.bundle.cell_ids,
    )
    probe = None
    if args.probe_catboost:
        probe = _probe_catboost(assets, bulk, next(f for f in folds if f.fold_id == 0), config)
        print(f"CatBoost timing: {probe}", flush=True)

    results: dict[TeacherMode, list[Summary]] = {mode: [] for mode in modes}
    start = perf_counter()
    for number, fold in enumerate(folds, start=1):
        # A fully resumed fold never populates this lazy, fold-local tabular cache.
        tab: Summary | None = {} if ablation else None
        for mode in modes:
            row = build_or_load_fold_oof_cache(
                assets,
                fold,
                drugs,
                bulk,
                drug_sha,
                bulk_sha,
                out / "ablation" / mode if ablation else out,
                config=replace(config, neural_mode=mode),
                resume=args.resume,
                precomputed_tab=tab,
            )
            if row["fold_name"] != fold.fold_name or row["neural_mode"] != mode:
                raise ValueError(f"Unexpected cache identity for {fold.fold_name}/{mode}")
            if row["leakage_audit_passed"] is not True:
                raise ValueError(f"Failed leakage audit for {fold.fold_name}/{mode}")
            results[mode].append(row)
        remaining = (perf_counter() - start) * (len(folds) - number) / number
        print(
            f"[{number}/{len(folds)}] {fold.fold_name} done, ETA {remaining / 60:.1f} min",
            flush=True,
        )

    if ablation:
        scores = {mode: _ablation_scores(rows) for mode, rows in results.items()}
        decision = select_ablation_winner(scores)
        decision["selection_split"] = "val"
        decision["available_inputs"] = available
        if probe is not None:
            decision["catboost_probe"] = probe
        winner = decision["winner"]
        _promote(out, winner, results[winner])
        write_summary(decision_path, decision)
        print(f"R3 winner: {winner} ({decision['rationale']})")
    else:
        summary = _full_summary(results[modes[0]])
        summary["available_inputs"] = available
        write_summary(out / "stage3_teacher_summary.json", summary)
        print(f"Leakage audits passed: {summary['leakage_audit_summary']}")


if __name__ == "__main__":
    main()
