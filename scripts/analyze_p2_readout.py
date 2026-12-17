#!/usr/bin/env python
"""P2 readout 三折分析：模型 y_hat 对 P1 的 interaction ΔSCC 与内容对照。

训练与推理由 ``scripts/run_local_graph_quick.py --variants p2_*`` 完成；
本脚本只读 ``val_predictions.parquet``，用与 P0/P1 探针完全相同的
``_evaluate`` 口径复核：

- ``delta = y_p2 - y_p1``（标量残差）；
- interaction ΔSCC：delta 做 drug×cell 双向中心化后再算逐药 SCC 增量；
- overall per-drug SCC Δ：直接用 y_p2 对 P1 的逐药 SCC 配对差；
- 同时报告改善/恶化药物数与 paired t / Wilcoxon p。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.analyze_graph_value_probe import _evaluate  # noqa: E402


def _load_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    if "label_mask" in frame.columns:
        frame = frame.loc[frame["label_mask"].astype(bool)]
    keep = ["row_index", "compound_uid", "cell_line_uid", "y_true", "y_pred"]
    return frame[keep].reset_index(drop=True)


def _aligned_frame(p1: pd.DataFrame, p2: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    merged = p1.merge(p2, on="row_index", suffixes=("_p1", "_p2"), how="inner")
    if merged.empty:
        raise ValueError("P1 与 P2 的 row_index 没有交集")
    mismatch = np.abs(
        merged["y_true_p1"].to_numpy(dtype=np.float64)
        - merged["y_true_p2"].to_numpy(dtype=np.float64)
    )
    if float(mismatch.max()) > 1e-6:
        raise ValueError(f"P1/P2 y_true 不一致：max diff={float(mismatch.max())}")
    frame = pd.DataFrame(
        {
            "row_index": merged["row_index"].to_numpy(),
            "compound_uid": merged["compound_uid_p1"].to_numpy(),
            "cell_line_uid": merged["cell_line_uid_p1"].to_numpy(),
            "y_true": merged["y_true_p1"].to_numpy(dtype=np.float64),
            "y_pred": merged["y_pred_p1"].to_numpy(dtype=np.float64),
        }
    )
    frame["drug_idx"] = pd.factorize(frame["compound_uid"], sort=True)[0]
    frame["cell_idx"] = pd.factorize(frame["cell_line_uid"], sort=True)[0]
    delta = merged["y_pred_p2"].to_numpy(dtype=np.float64) - merged["y_pred_p1"].to_numpy(
        dtype=np.float64
    )
    return frame, delta


def _fold_metrics(p1_path: Path, p2_path: Path) -> dict[str, Any]:
    frame, delta = _aligned_frame(_load_predictions(p1_path), _load_predictions(p2_path))
    target = frame["y_true"].to_numpy(dtype=np.float64) - frame["y_pred"].to_numpy(dtype=np.float64)
    return _evaluate(frame, delta, target=target)


def _summarize(folds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def gather(key: str) -> list[float]:
        return [float(folds[fold]["interaction_delta_scc"][key]) for fold in sorted(folds)]

    interaction = np.asarray(gather("mean"), dtype=np.float64)
    overall = np.asarray(
        [float(folds[fold]["delta_scc"]["mean"]) for fold in sorted(folds)], dtype=np.float64
    )
    interaction_level = np.asarray(
        [float(folds[fold]["interaction_per_drug_scc"]) for fold in sorted(folds)],
        dtype=np.float64,
    )
    overall_level = np.asarray(
        [float(folds[fold]["per_drug_scc"]) for fold in sorted(folds)], dtype=np.float64
    )
    return {
        "interaction_delta_scc": {
            "mean": float(interaction.mean()),
            "folds": interaction.tolist(),
            "n_positive": int((interaction > 0).sum()),
        },
        "overall_delta_scc": {
            "mean": float(overall.mean()),
            "folds": overall.tolist(),
            "n_positive": int((overall > 0).sum()),
        },
        "interaction_per_drug_scc": {
            "mean": float(interaction_level.mean()),
            "folds": interaction_level.tolist(),
        },
        "per_drug_scc": {
            "mean": float(overall_level.mean()),
            "folds": overall_level.tolist(),
        },
    }


def _markdown(summary: dict[str, Any], folds: dict[str, Any]) -> str:
    lines = [
        "# P2 readout 三折结果",
        "",
        "| variant | interaction ΔSCC 均值 | 各折 | 正折数 | overall per-drug SCC Δ 均值 | 各折 |",
        "|---|---:|---|---:|---:|---|",
    ]
    for name, item in summary.items():
        inter = item["interaction_delta_scc"]
        overall = item["overall_delta_scc"]
        lines.append(
            "| {name} | {mean:+.5f} | {folds} | {pos}/{total} | {omean:+.5f} | {ofolds} |".format(
                name=name,
                mean=inter["mean"],
                folds=" / ".join(f"{value:+.5f}" for value in inter["folds"]),
                pos=inter["n_positive"],
                total=len(inter["folds"]),
                omean=overall["mean"],
                ofolds=" / ".join(f"{value:+.5f}" for value in overall["folds"]),
            )
        )
    lines.extend(["", "## 逐折 interaction 详情", ""])
    lines.append(
        "| variant | fold | interaction ΔSCC | 95% CI | p | win/loss | "
        "overall ΔSCC | overall win/loss |"
    )
    lines.append("|---|---:|---:|---|---:|---|---:|---|")
    for name, item in folds.items():
        for fold in sorted(item):
            row = item[fold]["interaction_delta_scc"]
            overall = item[fold]["delta_scc"]
            lines.append(
                "| {name} | {fold} | {mean:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {p:.3f} | "
                "{win}/{lose} | {omean:+.5f} | {owin}/{olose} |".format(
                    name=name,
                    fold=fold,
                    mean=row["mean"],
                    lo=row["ci_low"],
                    hi=row["ci_high"],
                    p=row["p"],
                    win=row["n_improved"],
                    lose=row["n_worse"],
                    omean=overall["mean"],
                    owin=overall["n_improved"],
                    olose=overall["n_worse"],
                )
            )
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P2 readout 三折分析")
    parser.add_argument("--p1-root", default="experiments/p1_ldo_quick/runs/p1_s0")
    parser.add_argument("--runs", default="experiments/p2_readout/runs")
    parser.add_argument("--variants", default="p2_real")
    parser.add_argument("--folds", default="0,1,2")
    parser.add_argument("--out", default="experiments/p2_readout/p2_summary.json")
    parser.add_argument("--md-out", default="experiments/p2_readout/p2_summary.md")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    p1_root = Path(args.p1_root)
    runs = Path(args.runs)
    folds_wanted = [item.strip() for item in args.folds.split(",") if item.strip()]
    details: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}
    for variant in [item.strip() for item in args.variants.split(",") if item.strip()]:
        variant_runs = runs / f"{variant}_s0"
        folds: dict[str, Any] = {}
        for fold in folds_wanted:
            p1_path = p1_root / f"fold{fold}" / "val_predictions.parquet"
            p2_path = variant_runs / f"fold{fold}" / "val_predictions.parquet"
            if not p2_path.is_file():
                print(f"[skip] {variant} fold{fold}: 缺少 {p2_path}", flush=True)
                continue
            folds[fold] = _fold_metrics(p1_path, p2_path)
            item = folds[fold]["interaction_delta_scc"]
            print(
                f"[p2] {variant} fold{fold}: interaction={item['mean']:+.5f} "
                f"p={item['p']:.3f} overall={folds[fold]['delta_scc']['mean']:+.5f}",
                flush=True,
            )
        if not folds:
            continue
        details[variant] = folds
        summary[variant] = _summarize(folds)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "folds": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_out = Path(args.md_out)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(_markdown(summary, details), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
