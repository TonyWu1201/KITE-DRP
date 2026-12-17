"""Stage 4 CLI: sentinel selection, OOF-PKD student training, controls and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Any

import numpy as np

from kite_drp.v2.baselines import load_optional_l1000_indices
from kite_drp.v2.distill.data import load_oof_fold_cache
from kite_drp.v2.distill.losses import DistillLossConfig
from kite_drp.v2.distill.runner import (
    CONTROL_MODES,
    PRIMARY_VARIANTS,
    VariantSpec,
    get_variant,
    load_gene_groups,
    load_panel_catalog,
    prepare_blocks_for_variant,
    reference_panel_indices,
    resolve_panel_indices,
    select_attribution_panels_for_fold,
    select_sentinel_panels_for_fold,
    train_and_evaluate_fold,
)
from kite_drp.v2.distill.trainer import TrainConfig, save_student_checkpoint
from kite_drp.v2.teachers import atomic_output, write_summary
from kite_drp.v2.teachers.data_bridge import (
    FoldSplit,
    load_all_stage3_folds,
    load_stage3_assets,
)

type Summary = dict[str, Any]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["sentinel", "train"])
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--v2-data-dir", type=Path, default=Path("data/processed/v2"))
    parser.add_argument("--splits-dir", type=Path)
    parser.add_argument("--oof-dir", type=Path, default=Path("experiments/v2/stage3/oof"))
    parser.add_argument(
        "--stage3-summary",
        type=Path,
        default=Path("experiments/v2/stage3/stage3_teacher_summary.json"),
    )
    parser.add_argument(
        "--panels-json", type=Path, default=Path("data/processed/v2/reference_gene_panels.json")
    )
    parser.add_argument(
        "--hallmark-npz", type=Path, default=Path("data/processed/v2/hallmark_pathways.npz")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/v2/stage4"))
    parser.add_argument("--protocols", nargs="+", default=["lco", "lto"], choices=["lco", "lto"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--fold-names", nargs="+", help="Exact fold-name filter for smoke/resume runs"
    )
    parser.add_argument("--variants", nargs="+", default=list(PRIMARY_VARIANTS))
    parser.add_argument("--control", default="none", choices=list(CONTROL_MODES))
    parser.add_argument("--panel-source", default="sentinel")
    parser.add_argument("--panel-file", type=Path, help="Default: <out-dir>/sentinel_panels.json")
    parser.add_argument("--k-values", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument(
        "--selector-method", default="hybrid", choices=["hybrid", "attribution", "concrete"]
    )
    parser.add_argument("--selector-tier", default="lite", choices=["lite", "standard"])
    parser.add_argument("--selector-seeds", type=int, default=2)
    parser.add_argument("--selector-temperature", type=float, default=1.0)
    parser.add_argument("--attribution-subsamples", type=int, default=5)
    parser.add_argument("--attribution-lambda-factor", type=float, default=10.0)
    parser.add_argument("--hvg-pool-multiplier", type=float, default=4.0)
    parser.add_argument("--min-hvg-pool", type=int, default=256)
    parser.add_argument("--max-gene-corr", type=float, default=0.9)
    parser.add_argument("--no-diversity", action="store_true")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--selector-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--selector-batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=24)
    parser.add_argument("--selector-patience", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--ramp-epochs", type=int, default=10)
    parser.add_argument("--cal-fraction", type=float, default=0.15)
    parser.add_argument(
        "--cal-from-val",
        action="store_true",
        help="Train on full outer-train; use outer-val labels only for early stop/calibration",
    )
    parser.add_argument("--self-kd-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--no-views", action="store_true", help="Skip S-AnyModal missing-view evaluation"
    )
    return parser.parse_args(argv)


def _resolve_splits_dir(arg: Path | None) -> Path:
    if arg is not None:
        return arg

    def real_split(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size <= 1024:
            return False
        with path.open("rb") as stream:
            return stream.read(1) == b"{"

    if real_split(Path("data/splits") / "p1_lco_s0.json"):
        return Path("data/splits")
    if real_split(Path("configs/v2/stage2_meta") / "p1_lco_s0.json"):
        return Path("configs/v2/stage2_meta")
    raise FileNotFoundError(
        "No materialized Stage 2 split JSON found (LFS pointers are not enough)"
    )


def _select_folds(args: argparse.Namespace, bundle: Any) -> list[FoldSplit]:
    protocols = tuple("p1_lco" if p == "lco" else "p4_lto" for p in args.protocols)
    lco_seeds = tuple(args.seeds) if "lco" in args.protocols else ()
    folds = load_all_stage3_folds(
        _resolve_splits_dir(args.splits_dir), bundle, protocols=protocols, lco_seeds=lco_seeds
    )
    if args.fold_names:
        wanted = set(args.fold_names)
        folds = [f for f in folds if f.fold_name in wanted]
        missing = wanted - {f.fold_name for f in folds}
        if missing:
            raise ValueError(f"Requested folds not found in locked splits: {sorted(missing)}")
    return folds


def _cache_path(oof_dir: Path, fold_name: str) -> Path:
    nested = oof_dir / "oof" / f"{fold_name}.npz"
    flat = oof_dir / f"{fold_name}.npz"
    if nested.is_file():
        return nested
    return flat


def _expected_hashes(summary_path: Path) -> dict[str, str]:
    if not summary_path.is_file():
        return {}
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = payload.get("oof_sha256_manifest", {})
    out: dict[str, str] = {}
    for key, digest in manifest.items():
        out[Path(str(key)).stem] = str(digest)
    return out


def _loss_config(args: argparse.Namespace) -> DistillLossConfig:
    return DistillLossConfig()


def _train_config(args: argparse.Namespace, *, selector: bool = False) -> TrainConfig:
    return TrainConfig(
        epochs=args.selector_epochs if selector else args.epochs,
        batch_size=args.selector_batch_size if selector else args.batch_size,
        patience=args.selector_patience if selector else args.patience,
        eval_every=args.eval_every,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=min(args.warmup_epochs, 3) if selector else args.warmup_epochs,
        ramp_epochs=args.ramp_epochs,
        calibration_coverage=0.9,
        seed=args.seed,
        device=args.device,
    )


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats for strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json_atomic(path: Path, payload: Summary) -> None:
    write_summary(path, _json_safe(payload))


def _run_sentinel(args: argparse.Namespace) -> None:
    processed_dir = args.processed_dir
    assets = load_stage3_assets(processed_dir, args.v2_data_dir, args.v2_data_dir)
    bundle = assets.bundle
    folds = _select_folds(args, bundle)
    hashes = _expected_hashes(args.stage3_summary)
    gene_groups = load_gene_groups(args.hallmark_npz, bundle.ge_genes)
    panel_path = args.panel_file or (args.out_dir / "sentinel_panels.json")
    if panel_path.is_file():
        existing = json.loads(panel_path.read_text(encoding="utf-8"))
        folds_payload = existing.get("folds", {})
    else:
        existing = {}
        folds_payload = {}
    panel_payload: Summary = {
        "schema": "kite_stage4_sentinel_v1",
        "k_values": list(args.k_values),
        "selector_method": args.selector_method,
        "selector_tier": args.selector_tier,
        "selector_seeds": args.selector_seeds,
        "selector_temperature": args.selector_temperature,
        "attribution_subsamples": args.attribution_subsamples,
        "attribution_lambda_factor": args.attribution_lambda_factor,
        "hvg_pool_multiplier": args.hvg_pool_multiplier,
        "min_hvg_pool": args.min_hvg_pool,
        "max_gene_corr": args.max_gene_corr,
        "diversity": not args.no_diversity,
        "folds": dict(folds_payload),
    }
    train_cfg = _train_config(args, selector=True)
    loss_cfg = _loss_config(args)
    t0 = perf_counter()
    for number, fold in enumerate(folds, start=1):
        if args.resume and all(
            str(k) in panel_payload["folds"].get(fold.fold_name, {}) for k in args.k_values
        ):
            print(f"[sentinel {number}/{len(folds)}] {fold.fold_name} reused", flush=True)
            continue
        cache = load_oof_fold_cache(
            _cache_path(args.oof_dir, fold.fold_name),
            fold,
            bundle,
            expected_sha256=hashes.get(fold.fold_name),
        )
        if args.selector_method in {"hybrid", "attribution"}:
            result = select_attribution_panels_for_fold(
                fold=fold,
                cache=cache,
                bundle=bundle,
                k_values=tuple(args.k_values),
                ridge_lambda_factor=args.attribution_lambda_factor,
                n_subsamples=args.attribution_subsamples,
                seed=args.seed,
                max_abs_corr=args.max_gene_corr,
                diversity=(not args.no_diversity) and args.selector_method == "attribution",
                hvg_pool_multiplier=args.hvg_pool_multiplier
                if args.selector_method == "hybrid"
                else None,
                min_hvg_pool=args.min_hvg_pool,
            )
        else:
            result = select_sentinel_panels_for_fold(
                fold=fold,
                cache=cache,
                bundle=bundle,
                k_values=tuple(args.k_values),
                selector_tier=args.selector_tier,
                train_config=train_cfg,
                loss_config=loss_cfg,
                selector_seeds=args.selector_seeds,
                selector_temperature=args.selector_temperature,
                gene_groups=gene_groups,
                cal_fraction=args.cal_fraction,
            )
        panel_payload["folds"][fold.fold_name] = result["panels"]
        _write_json_atomic(panel_path, panel_payload)
        elapsed = perf_counter() - t0
        eta = elapsed * (len(folds) - number) / number
        jacc = {k: result["panels"][k]["seed_mean_jaccard"] for k in result["panels"]}
        print(
            f"[sentinel {number}/{len(folds)}] {fold.fold_name} done, "
            f"seed Jaccard={jacc}, ETA {eta / 60:.1f} min",
            flush=True,
        )


def _panel_indices_hash(panel_indices: np.ndarray | None) -> str:
    if panel_indices is None:
        return "none"
    return hashlib.sha256(
        ",".join(str(int(i)) for i in panel_indices.tolist()).encode()
    ).hexdigest()


def _resume_key(
    *,
    cache_sha: str,
    variant: VariantSpec,
    control: str,
    train_cfg: TrainConfig,
    loss_cfg: DistillLossConfig,
    panel_indices: np.ndarray | None,
    cal_fraction: float,
    self_kd_folds: int,
    cal_from_val: bool,
) -> str:
    payload = {
        "cache_sha": cache_sha,
        "variant": variant.name,
        "control": control,
        "train": {k: v for k, v in asdict(train_cfg).items() if k != "device"},
        "loss": asdict(loss_cfg),
        "panel": _panel_indices_hash(panel_indices),
        "cal_fraction": cal_fraction,
        "self_kd_folds": self_kd_folds,
        "cal_from_val": cal_from_val,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _save_predictions(
    path: Path, predictions: dict[str, dict[str, np.ndarray]], scale: float
) -> None:
    arrays: dict[str, np.ndarray] = {"calibration_scale": np.asarray(scale, dtype=np.float32)}
    for part, pred in predictions.items():
        for key in ("mu", "sigma", "pathway", "crispr", "z", "cell_latent"):
            if key in pred:
                arrays[f"{part}_{key}"] = np.asarray(pred[key], dtype=np.float32)
    with atomic_output(path) as stream:
        np.savez_compressed(stream, **arrays)


def _aggregate_existing_runs(out_dir: Path) -> Summary:
    runs_root = out_dir / "runs"
    groups: dict[tuple[str, str, str], list[Summary]] = {}
    if runs_root.is_dir():
        for metrics_path in sorted(runs_root.glob("*/*/*.json")):
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            if "variant" not in payload or "metrics" not in payload:
                continue
            key = (str(payload["control"]), str(payload["variant"]), str(payload["protocol"]))
            groups.setdefault(key, []).append(payload)
    summary: Summary = {"groups": {}}
    for (control, variant, protocol), rows in sorted(groups.items()):
        record: Summary = {
            "n_folds": len(rows),
            "controls": control,
            "variant": variant,
            "protocol": protocol,
        }
        for centering in ("mean_centered", "z_centered"):
            metrics_values: dict[str, list[float]] = {}
            for row in rows:
                test = row["metrics"].get("test", {}).get(centering, {})
                for metric, value in test.items():
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                    ):
                        metrics_values.setdefault(metric, []).append(float(value))
            record[centering] = {
                metric: {
                    "mean": mean(vals),
                    "sd": stdev(vals) if len(vals) > 1 else None,
                    "n": len(vals),
                }
                for metric, vals in metrics_values.items()
            }
            if centering == "mean_centered":
                scores = []
                for row in rows:
                    test = row["metrics"].get("test", {}).get(centering, {})
                    if test.get("per_drug_scc") is not None:
                        scores.append(float(test["per_drug_scc"]))
                record["per_drug_scc_folds"] = {
                    str(row["fold_name"]): float(row["metrics"]["test"][centering]["per_drug_scc"])
                    for row in rows
                    if row["metrics"]["test"][centering].get("per_drug_scc") is not None
                }
        summary["groups"][f"{control}__{variant}__{protocol}"] = record
    return summary


def _run_train(args: argparse.Namespace) -> None:
    assets = load_stage3_assets(args.processed_dir, args.v2_data_dir, args.v2_data_dir)
    bundle = assets.bundle
    folds = _select_folds(args, bundle)
    hashes = _expected_hashes(args.stage3_summary)
    train_cfg = _train_config(args, selector=False)
    loss_cfg = _loss_config(args)
    panel_file = args.panel_file or (args.out_dir / "sentinel_panels.json")
    panel_catalog = load_panel_catalog(panel_file if panel_file.is_file() else None)
    l1000_indices = load_optional_l1000_indices(bundle.ge_genes, args.panels_json)
    prior_indices = (
        reference_panel_indices(bundle.ge_genes, args.panels_json, "oncokb")
        if args.panels_json.is_file()
        else None
    )
    control_tag = "distill" if args.control == "none" else args.control
    t0 = perf_counter()
    ran = 0
    for fold in folds:
        cache = load_oof_fold_cache(
            _cache_path(args.oof_dir, fold.fold_name),
            fold,
            bundle,
            expected_sha256=hashes.get(fold.fold_name),
        )
        for variant_name in args.variants:
            variant = get_variant(variant_name)
            panel_indices, panel_meta = resolve_panel_indices(
                variant,
                bundle=bundle,
                train_idx=cache.train_idx,
                fold=fold,
                panel_catalog=panel_catalog,
                panel_source=args.panel_source,
                l1000_indices=l1000_indices,
                prior_indices=prior_indices,
            )
            runs_dir = args.out_dir / "runs" / control_tag / variant.name
            metrics_path = runs_dir / f"{fold.fold_name}.json"
            pred_path = runs_dir / f"{fold.fold_name}.pred.npz"
            ckpt_path = runs_dir / f"{fold.fold_name}.pt"
            key = _resume_key(
                cache_sha=cache.sha256,
                variant=variant,
                control=args.control,
                train_cfg=train_cfg,
                loss_cfg=loss_cfg,
                panel_indices=panel_indices,
                cal_fraction=args.cal_fraction,
                self_kd_folds=args.self_kd_folds,
                cal_from_val=args.cal_from_val,
            )
            if args.resume and metrics_path.is_file() and pred_path.is_file():
                old = json.loads(metrics_path.read_text(encoding="utf-8"))
                if old.get("resume_key") == key:
                    print(
                        f"[train] {control_tag}/{variant.name}/{fold.fold_name} reused", flush=True
                    )
                    continue
            blocks = prepare_blocks_for_variant(bundle, cache.train_idx, variant, panel_indices)
            result = train_and_evaluate_fold(
                fold=fold,
                cache=cache,
                bundle=bundle,
                variant=variant,
                blocks=blocks,
                train_config=train_cfg,
                loss_config=loss_cfg,
                control=args.control,
                cal_fraction=args.cal_fraction,
                self_kd_folds=args.self_kd_folds,
                evaluate_views=not args.no_views,
                cal_from_val=args.cal_from_val,
            )
            panel_info: Summary = {
                **panel_meta,
                "indices": []
                if panel_indices is None
                else [int(i) for i in panel_indices.tolist()],
                "genes": []
                if panel_indices is None
                else [bundle.ge_genes[int(i)] for i in panel_indices.tolist()],
            }
            save_student_checkpoint(
                ckpt_path,
                result["result"].model,
                student_config=result["result"].student_config,
                calibration_scale=result["calibration_scale"],
                train_config=replace(train_cfg, modality_dropout=variant.modality_dropout),
                loss_config=loss_cfg,
                extra={
                    "fold_name": fold.fold_name,
                    "variant": variant.name,
                    "control": args.control,
                    "panel_info": panel_info,
                    "cache_sha256": cache.sha256,
                    "fit_idx": result["fit_idx"],
                    "cal_idx": result["cal_idx"],
                },
            )
            predictions = result.pop("predictions")
            _save_predictions(pred_path, predictions, result["calibration_scale"])
            result.pop("result", None)
            metrics_record = {
                **result,
                "panel_info": panel_info,
                "resume_key": key,
                "run_config": {
                    "train": asdict(replace(train_cfg, modality_dropout=variant.modality_dropout)),
                    "loss": asdict(loss_cfg),
                },
            }
            _write_json_atomic(metrics_path, metrics_record)
            test_mean = result["metrics"]["test"].get("mean_centered", {})
            test_z = result["metrics"]["test"].get("z_centered", {})
            print(
                f"[train {control_tag}/{variant.name}] {fold.fold_name} "
                f"params={result['parameter_count']:,} best_ep={result['best_epoch']} "
                f"meanSCC={test_mean.get('per_drug_scc')} "
                f"zSCC={test_z.get('per_drug_scc')} "
                f"zNDCG5={test_z.get('centered_ndcg5')} "
                f"cal_scale={result['calibration_scale']:.3f}",
                flush=True,
            )
            ran += 1
        elapsed = perf_counter() - t0
        if ran:
            print(
                f"[fold {fold.fold_name}] done; elapsed {elapsed / 60:.1f} min",
                flush=True,
            )
    summary = _aggregate_existing_runs(args.out_dir)
    summary["last_invocation"] = {
        "stage": "train",
        "variants": list(args.variants),
        "control": args.control,
        "protocols": list(args.protocols),
        "folds": [f.fold_name for f in folds],
        "ran": ran,
    }
    _write_json_atomic(args.out_dir / "stage4_summary.json", summary)
    print(f"Wrote {args.out_dir / 'stage4_summary.json'} ({len(summary['groups'])} groups)")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.stage == "sentinel":
        _run_sentinel(args)
    else:
        _run_train(args)


if __name__ == "__main__":
    main()
