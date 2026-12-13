#!/usr/bin/env python
"""T3-DG 快速筛选：动态图 vs 静态图 vs 随机对照（无第二塔）。

示例：

    uv run python scripts/run_dgraph_quick.py \
        --variants p1,dg_static,dg_dynamic,dg_random_graph,dg_random_dti \
        --split ldo --folds 0 --seeds 0 --epochs 12 \
        --init-from experiments/p1_ldo_quick/runs/p1_s0 \
        --out experiments/dgraph_quick
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

VARIANTS: dict[str, dict[str, Any]] = {
    "p1": {"teacher": "t0_p1", "overrides": (), "monitor": "val_per_drug_scc"},
    "dg_dynamic": {
        "teacher": "t3_dgraph",
        "overrides": (),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_static": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.t3.use_dynamic_edges=false",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_random_graph": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.dynamic_graph.graph_control=configuration",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_random_dti": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.dynamic_graph.dti_control=permute_drugs",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_random_genes": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.dynamic_graph.gene_control=random_matched",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_shuffle_edge": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.dynamic_graph.edge_control=shuffle",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_no_nonroot": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.dynamic_graph.max_hops=0",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_no_cell": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.t3.use_cell_edges=false",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_center": {
        "teacher": "t3_dgraph",
        "overrides": ("teacher.train.dg_center_weight=0.1",),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_mlp_match": {
        "teacher": "t3_dgraph",
        "overrides": (
            "teacher.dynamic_graph.max_hops=0",
            "teacher.t3.use_dynamic_edges=false",
            "teacher.t3.graph_layers=0",
        ),
        "monitor": "val_dg_per_drug_scc",
    },
    "dg_aux_only": {
        "teacher": "t3_dgraph",
        "overrides": (
            "teacher.t3.use_dynamic_edges=false",
            "teacher.train.dg_weight=1.0",
        ),
        "monitor": "val_dg_aux_per_drug_scc",
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="T3-DG quick screen")
    parser.add_argument("--split", default="ldo")
    parser.add_argument("--folds", default="0")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--monitor", default="val_dg_per_drug_scc")
    parser.add_argument(
        "--variants",
        default="p1,dg_static,dg_dynamic,dg_random_graph,dg_random_dti",
        help="逗号分隔；可选 " + ",".join(VARIANTS),
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="P1 run 目录（含 foldK/best.pt）或包含 runs/p1_s{seed} 的 quick-screen 根目录",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _selected(names: str) -> list[str]:
    items = [item.strip() for item in names.split(",") if item.strip()]
    unknown = set(items) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"未知变体：{sorted(unknown)}")
    return items


def _fold_arg(folds: str) -> str:
    values = [item.strip() for item in folds.split(",") if item.strip()]
    if len(values) == 1:
        return values[0]
    return "[" + ",".join(values) + "]"


def _resolve_init_from(init_from: str | None, seed: int) -> str | None:
    if not init_from:
        return None
    path = Path(init_from)
    if not path.is_absolute():
        path = REPO_ROOT / path
    candidate = path / "runs" / f"p1_s{seed}"
    return str(candidate if candidate.is_dir() else path)


def _command(
    *,
    variant: str,
    split: str,
    folds: str,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    monitor: str,
    init_from: str | None,
    run_dir: Path,
) -> list[str]:
    spec = VARIANTS[variant]
    command = [
        PYTHON,
        "-m",
        "kite_drp.train.teacher_train",
        f"teacher={spec['teacher']}",
        f"split={split}",
        f"fold={_fold_arg(folds)}",
        f"seed={seed}",
        f"hydra.run.dir={run_dir.as_posix()}",
        f"train.epochs={epochs}",
        f"train.patience={patience}",
        f"train.batch_size={batch_size}",
        f"train.monitor={spec.get('monitor', monitor)}",
        "train.eval_test=false",
        *spec["overrides"],
    ]
    if spec["teacher"] == "t3_dgraph":
        resolved = _resolve_init_from(init_from, seed)
        if not resolved:
            raise SystemExit(f"{variant} 需要 --init-from P1 run 目录")
        command.append(f"teacher.init_from={resolved}")
    return command


def _summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    mean = payload.get("mean_val", {})
    return {
        "per_drug_scc": mean.get("per_drug_scc"),
        "dg_aux_per_drug_scc": mean.get("dg_aux_per_drug_scc"),
        "scc": mean.get("scc"),
        "r2": mean.get("r2"),
        "auroc": mean.get("auroc"),
        "folds": [item.get("fold") for item in payload.get("folds", [])],
    }


def main() -> None:
    args = _parse_args()
    variants = _selected(args.variants)
    out = Path(args.out) if args.out else REPO_ROOT / "experiments" / "dgraph_quick"
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    resolved_init = args.init_from

    for variant in variants:
        for seed_text in [item.strip() for item in args.seeds.split(",") if item.strip()]:
            seed = int(seed_text)
            run_dir = out / "runs" / f"{variant}_s{seed}"
            if args.force and run_dir.exists():
                shutil.rmtree(run_dir)
            if (run_dir / "summary.json").is_file() and not args.force:
                print(f"[skip] {variant} s{seed}: summary.json 已存在", flush=True)
            else:
                command = _command(
                    variant=variant,
                    split=args.split,
                    folds=args.folds,
                    seed=seed,
                    epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    monitor=args.monitor,
                    init_from=resolved_init,
                    run_dir=run_dir,
                )
                print("[run]", " ".join(command), flush=True)
                if not args.dry_run:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    subprocess.run(command, cwd=REPO_ROOT, check=True)
                if variant == "p1" and resolved_init is None:
                    # 同一 quick screen 里紧接着用同折新 P1 初始化，避免旧
                    # checkpoint 与当前 P1 基线不一致。
                    resolved_init = str(run_dir)
            summary = _summary(run_dir / "summary.json")
            if summary is not None:
                results[f"{variant}_s{seed}"] = summary

    print(json.dumps(results, ensure_ascii=False, indent=2, default=float))
    (out / "quick_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
