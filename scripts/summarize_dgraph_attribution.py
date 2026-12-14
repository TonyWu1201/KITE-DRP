#!/usr/bin/env python
"""汇总 T3-DG 归因对照：控制组表 + 预测差/gate/图修正分解。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from kite_drp.common.paths import REPO_ROOT
from kite_drp.eval.metrics import per_drug_metrics, regression_metrics

VARIANTS = (
    "p1",
    "dg_static",
    "dg_dynamic",
    "dg_random_graph",
    "dg_random_dti",
    "dg_random_genes",
    "dg_no_nonroot",
    "dg_mlp_match",
)


def _read_run(run_dir: Path, *, fold: int) -> dict[str, Any] | None:
    pair_path = run_dir / f"fold{fold}" / "attribution_pairs.parquet"
    if not pair_path.is_file():
        return None
    frame = pd.read_parquet(pair_path)
    frame = frame.loc[frame["label_mask"].astype(bool)].reset_index(drop=True)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    mean_val = summary.get("mean_val", {})
    corr_path = run_dir / f"fold{fold}" / "attribution_correction.npz"
    correction = None
    if corr_path.is_file():
        with np.load(corr_path, allow_pickle=False) as payload:
            raw_correction = np.asarray(payload["correction"], dtype=np.float64)
            raw_rows = np.asarray(payload["row_index"], dtype=np.int64)
        order = np.argsort(raw_rows)
        sorted_rows = raw_rows[order]
        sorted_correction = raw_correction[order]
        wanted = frame["row_index"].to_numpy(dtype=np.int64)
        positions = np.searchsorted(sorted_rows, wanted)
        positions = np.clip(positions, 0, max(len(sorted_rows) - 1, 0))
        if np.array_equal(sorted_rows[positions], wanted):
            correction = sorted_correction[positions]
    return {
        "run": run_dir.name,
        "frame": frame,
        "summary": summary,
        "mean_val": mean_val,
        "correction": correction,
    }


def _decompose_1d(values: np.ndarray, drugs: np.ndarray, cells: np.ndarray) -> dict[str, float]:
    series = pd.Series(np.asarray(values, dtype=np.float64))
    total = float(series.var(ddof=0))
    drug_mean = series.groupby(drugs, sort=False).transform("mean").to_numpy()
    cell_mean = series.groupby(cells, sort=False).transform("mean").to_numpy()
    return {
        "total_var": total,
        "drug_mean_var": float(np.var(drug_mean)),
        "cell_mean_var": float(np.var(cell_mean)),
        "within_drug_var": float(np.var(series.to_numpy() - drug_mean)),
        "within_cell_var": float(np.var(series.to_numpy() - cell_mean)),
        "frac_drug": float(np.var(drug_mean) / total) if total > 0 else float("nan"),
        "frac_cell": float(np.var(cell_mean) / total) if total > 0 else float("nan"),
        "frac_within_drug": (
            float(np.var(series.to_numpy() - drug_mean) / total) if total > 0 else float("nan")
        ),
    }


def _decompose_matrix(values: np.ndarray, drugs: np.ndarray, cells: np.ndarray) -> dict[str, float]:
    frame = pd.DataFrame(np.asarray(values, dtype=np.float64))
    total = float(frame.var(axis=0, ddof=0).mean())
    drug_mean = frame.groupby(drugs, sort=False).transform("mean").to_numpy()
    cell_mean = frame.groupby(cells, sort=False).transform("mean").to_numpy()
    return {
        "total_var": total,
        "drug_mean_var": float(np.var(drug_mean, axis=0).mean()),
        "cell_mean_var": float(np.var(cell_mean, axis=0).mean()),
        "within_drug_var": float(np.var(frame.to_numpy() - drug_mean, axis=0).mean()),
        "within_cell_var": float(np.var(frame.to_numpy() - cell_mean, axis=0).mean()),
        "frac_drug": (
            float(np.var(drug_mean, axis=0).mean() / total) if total > 0 else float("nan")
        ),
        "frac_cell": (
            float(np.var(cell_mean, axis=0).mean() / total) if total > 0 else float("nan")
        ),
        "frac_within_drug": (
            float(np.var(frame.to_numpy() - drug_mean, axis=0).mean() / total)
            if total > 0
            else float("nan")
        ),
    }


def _pearson(values: np.ndarray, target: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if values.std() == 0 or target.std() == 0:
        return float("nan")
    return float(stats.pearsonr(values, target).statistic)


def _within_group_corr(values: np.ndarray, target: np.ndarray, groups: np.ndarray) -> float:
    frame = pd.DataFrame({"x": values, "y": target, "g": groups})
    frame["x"] = frame["x"] - frame.groupby("g", sort=False)["x"].transform("mean")
    frame["y"] = frame["y"] - frame.groupby("g", sort=False)["y"].transform("mean")
    if frame["x"].std() == 0 or frame["y"].std() == 0:
        return float("nan")
    return float(stats.pearsonr(frame["x"], frame["y"]).statistic)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    residual = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    total = np.asarray(y_true, dtype=np.float64) - float(np.mean(y_true))
    denom = float(np.sum(total**2))
    return float(1.0 - np.sum(residual**2) / denom) if denom > 0 else float("nan")


def _paired_scc_delta(frame: pd.DataFrame, *, pred_col: str, baseline_col: str) -> dict[str, float]:
    baseline = per_drug_metrics(frame.assign(y_pred=frame[baseline_col]))
    candidate = per_drug_metrics(frame.assign(y_pred=frame[pred_col]))
    left = pd.DataFrame(baseline.get("drugs", []))
    right = pd.DataFrame(candidate.get("drugs", []))
    if left.empty or right.empty:
        return {}
    merged = left[["compound_uid", "scc"]].merge(
        right[["compound_uid", "scc"]],
        on="compound_uid",
        suffixes=("_base", "_cand"),
    )
    delta = merged["scc_cand"] - merged["scc_base"]
    result = {
        "n_drugs": int(len(delta)),
        "scc_base": float(merged["scc_base"].mean()),
        "scc_cand": float(merged["scc_cand"].mean()),
        "delta_mean": float(delta.mean()),
        "delta_median": float(delta.median()),
        "delta_std": float(delta.std(ddof=1)),
        "n_improved": int((delta > 0).sum()),
        "n_worse": int((delta < 0).sum()),
        "n_tied": int((delta == 0).sum()),
    }
    if len(delta) >= 3:
        test = stats.ttest_rel(merged["scc_cand"], merged["scc_base"], nan_policy="omit")
        result["paired_t_p"] = float(test.pvalue)
        try:
            wilcoxon = stats.wilcoxon(delta, zero_method="wilcox", alternative="two-sided")
            result["wilcoxon_p"] = float(wilcoxon.pvalue)
        except ValueError:
            result["wilcoxon_p"] = float("nan")
    return result


def _variant_metrics(record: dict[str, Any]) -> dict[str, Any]:
    frame = record["frame"]
    y_true = frame["y_true"].to_numpy()
    p1 = frame["y_p1_pred"].to_numpy()
    pred = frame["y_pred"].to_numpy()
    aux = frame["y_dg_aux_pred"].to_numpy()
    drugs = frame["compound_uid"].to_numpy()
    cells = frame["cell_line_uid"].to_numpy()
    residual = y_true - p1
    delta = pred - p1
    aux_delta = aux - p1
    delta_drug_mean = pd.Series(delta).groupby(drugs, sort=False).transform("mean").to_numpy()
    delta_cell_mean = pd.Series(delta).groupby(cells, sort=False).transform("mean").to_numpy()
    delta_interaction = delta - delta_drug_mean - delta_cell_mean
    residual_drug_mean = pd.Series(residual).groupby(drugs, sort=False).transform("mean").to_numpy()
    residual_cell_mean = pd.Series(residual).groupby(cells, sort=False).transform("mean").to_numpy()
    result: dict[str, Any] = {
        "run": record["run"],
        "n": int(len(frame)),
        "n_drugs": int(frame["compound_uid"].nunique()),
        "n_cells": int(frame["cell_line_uid"].nunique()),
        "per_drug_scc": per_drug_metrics(frame.assign(y_pred=pred))["scc_mean"],
        "per_drug_scc_p1": per_drug_metrics(frame.assign(y_pred=p1))["scc_mean"],
        "per_drug_scc_aux": per_drug_metrics(frame.assign(y_pred=aux))["scc_mean"],
        "overall_scc": regression_metrics(y_true, pred)["scc"],
        "overall_pcc": regression_metrics(y_true, pred)["pcc"],
        "overall_r2": regression_metrics(y_true, pred)["r2"],
        "rmse": regression_metrics(y_true, pred)["rmse"],
        "per_drug_scc_delta": _paired_scc_delta(frame, pred_col="y_pred", baseline_col="y_p1_pred"),
        "per_drug_scc_delta_aux": _paired_scc_delta(
            frame, pred_col="y_dg_aux_pred", baseline_col="y_p1_pred"
        ),
        "delta_pred": _decompose_1d(delta, drugs, cells),
        "delta_aux": _decompose_1d(aux_delta, drugs, cells),
        "delta_pred_std": float(np.std(delta)),
        "delta_aux_std": float(np.std(aux_delta)),
        "delta_pred_drug_mean_std": float(np.std(delta_drug_mean)),
        "delta_pred_within_drug_std": float(np.std(delta - delta_drug_mean)),
        "r2_p1": _r2(y_true, p1),
        "r2_full": _r2(y_true, pred),
        "r2_full_from_drug_mean_delta": _r2(y_true, p1 + delta_drug_mean),
        "r2_oracle_drug_bias": _r2(y_true, p1 + residual_drug_mean),
        "r2_cell_component": _r2(y_true, p1 + delta_cell_mean),
        "r2_interaction_component": _r2(y_true, p1 + delta_interaction),
        "component_metrics": {
            "cell": {
                "r2": _r2(y_true, p1 + delta_cell_mean),
                "per_drug_scc": per_drug_metrics(frame.assign(y_pred=p1 + delta_cell_mean))[
                    "scc_mean"
                ],
            },
            "drug": {
                "r2": _r2(y_true, p1 + delta_drug_mean),
                "per_drug_scc": per_drug_metrics(frame.assign(y_pred=p1 + delta_drug_mean))[
                    "scc_mean"
                ],
            },
            "interaction": {
                "r2": _r2(y_true, p1 + delta_interaction),
                "per_drug_scc": per_drug_metrics(frame.assign(y_pred=p1 + delta_interaction))[
                    "scc_mean"
                ],
            },
        },
        "cell_bias_corr": _pearson(delta_cell_mean, residual_cell_mean),
        "cell_bias_slope": (
            float(np.polyfit(residual_cell_mean, delta_cell_mean, 1)[0])
            if np.std(residual_cell_mean) > 0
            else float("nan")
        ),
        "delta_aux_drug_mean_std": float(
            np.std(pd.Series(aux_delta).groupby(drugs, sort=False).transform("mean").to_numpy())
        ),
        "delta_aux_within_drug_std": float(
            np.std(
                aux_delta
                - pd.Series(aux_delta).groupby(drugs, sort=False).transform("mean").to_numpy()
            )
        ),
        "residual_std": float(np.std(residual)),
        "delta_pred_to_residual": float(np.std(delta) / np.std(residual)),
        "delta_aux_to_residual": float(np.std(aux_delta) / np.std(residual)),
        "corr_delta_residual": _pearson(delta, residual),
        "corr_aux_residual": _pearson(aux_delta, residual),
        "corr_delta_residual_within_drug": _within_group_corr(delta, residual, drugs),
        "corr_aux_residual_within_drug": _within_group_corr(aux_delta, residual, drugs),
        "r2_delta_residual": _r2(residual, delta),
        "r2_aux_residual": _r2(residual, aux_delta),
        "mean_val": record["mean_val"],
    }
    if "rel_corr_norm" in frame:
        result["rel_corr_norm_mean"] = float(frame["rel_corr_norm"].mean())
    else:
        result["rel_corr_norm_mean"] = 0.0
    if "gate" in frame:
        gate = frame["gate"].to_numpy()
        covered = gate != 0
        gate_covered = gate[covered]
        result["gate_coverage"] = float(covered.mean())
        result["gate_mean_covered"] = float(gate_covered.mean()) if gate_covered.size else 0.0
        if covered.any():
            gate_series = pd.Series(gate_covered)
            drug_series = pd.Series(drugs[covered])
            result["gate_within_drug_std"] = float(
                gate_series.groupby(drug_series, sort=False).std().mean()
            )
            result["gate_between_drug_std"] = float(
                gate_series.groupby(drug_series, sort=False).mean().std()
            )
        result["edge_residual_mean"] = float(frame["edge_residual"].mean())
        if "edge_weight_mean" in frame:
            weight = frame["edge_weight_mean"].to_numpy()
            result["edge_weight_mean"] = float(weight.mean())
            result["edge_delta_fraction"] = float(
                frame["edge_residual"].mean() / max(float(weight.mean()), 1e-6)
            )
        if "node_value_std_mean" in frame:
            result["node_value_std_mean"] = float(frame["node_value_std_mean"].mean())
    else:
        result["gate_coverage"] = 0.0
        result["gate_mean_covered"] = 0.0
        result["gate_within_drug_std"] = 0.0
        result["gate_between_drug_std"] = 0.0
        result["edge_residual_mean"] = 0.0
        result["edge_weight_mean"] = 0.0
        result["edge_delta_fraction"] = 0.0
        result["node_value_std_mean"] = 0.0
    if record["correction"] is not None and record["correction"].shape[1] > 1:
        correction = record["correction"]
        if correction.shape[0] == len(frame):
            result["correction"] = _decompose_matrix(correction, drugs, cells)
            result["correction_norm_mean"] = float(np.linalg.norm(correction, axis=1).mean())
        else:
            result["correction"] = {}
    else:
        result["correction"] = {}
    return result


def _format_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| 变体 | per-drug SCC | Δ vs P1 | 改善/恶化药物 | dg_aux SCC | "
        "gate(covered) | 修正范数比 | Δpred/σres | corr(Δaux, residual) | 边残差/边权 |"
    )
    lines = [
        header,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        delta = row["per_drug_scc_delta"]
        aux_corr = row["corr_aux_residual_within_drug"]
        lines.append(
            "| {run} | {scc:.5f} | {dscc:+.5f} | {imp}/{bad} | {aux:.5f} | "
            "{gate:.3f} | {rel:.4f} | {ratio:.4f} | {corr:+.4f} | {edge:.2e} |".format(
                run=row["run"],
                scc=row["per_drug_scc"],
                dscc=delta.get("delta_mean", float("nan")),
                imp=delta.get("n_improved", 0),
                bad=delta.get("n_worse", 0),
                aux=row["per_drug_scc_aux"],
                gate=row["gate_mean_covered"],
                rel=row.get("correction_norm_mean", float("nan")),
                ratio=row["delta_pred_to_residual"],
                corr=aux_corr,
                edge=row.get("edge_delta_fraction", 0.0),
            )
        )
    return "\n".join(lines)


def _format_r2(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| 变体 | R²(P1) | R²(完整) | R²(P1+仅药物均值 Δ) | R²(逐药 oracle 偏置) | "
        "ΔR² 总增益 | 其中药物均值贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        total_gain = row["r2_full"] - row["r2_p1"]
        drug_gain = row["r2_full_from_drug_mean_delta"] - row["r2_p1"]
        fraction = drug_gain / total_gain if abs(total_gain) > 1e-9 else float("nan")
        lines.append(
            "| {run} | {p1:.4f} | {full:.4f} | {drug:.4f} | {oracle:.4f} | "
            "{gain:+.4f} | {frac:.2%} |".format(
                run=row["run"],
                p1=row["r2_p1"],
                full=row["r2_full"],
                drug=row["r2_full_from_drug_mean_delta"],
                oracle=row["r2_oracle_drug_bias"],
                gain=total_gain,
                frac=fraction,
            )
        )
    return "\n".join(lines)


def _format_components(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| 变体 | cell 分量: R² / per-drug SCC | drug 分量: R² / per-drug SCC | "
        "interaction 分量: R² / per-drug SCC | cell 分量 vs oracle cell bias (r / slope) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        components = row.get("component_metrics", {})
        cell = components.get("cell", {})
        drug = components.get("drug", {})
        interaction = components.get("interaction", {})
        lines.append(
            "| {run} | {cr:.4f} / {cs:.5f} | {dr:.4f} / {ds:.5f} | "
            "{ir:.4f} / {is_:.5f} | {corr:+.3f} / {slope:.3f} |".format(
                run=row["run"],
                cr=cell.get("r2", float("nan")),
                cs=cell.get("per_drug_scc", float("nan")),
                dr=drug.get("r2", float("nan")),
                ds=drug.get("per_drug_scc", float("nan")),
                ir=interaction.get("r2", float("nan")),
                is_=interaction.get("per_drug_scc", float("nan")),
                corr=row.get("cell_bias_corr", float("nan")),
                slope=row.get("cell_bias_slope", float("nan")),
            )
        )
    return "\n".join(lines)


def _format_decomposition(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| 变体 | 修正范数/配对范数 | 修正 var: 药物/细胞/药内 | Δpred var: 药物/细胞/药内 | "
        "Δaux var: 药物/细胞/药内 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        corr = row.get("correction", {})
        dp = row["delta_pred"]
        da = row["delta_aux"]
        lines.append(
            "| {run} | {rel:.4f} | {cd:.2f}/{cc:.2f}/{cw:.2f} | {dd:.2f}/{dc:.2f}/{dw:.2f} | "
            "{ad:.2f}/{ac:.2f}/{aw:.2f} |".format(
                run=row["run"],
                rel=row.get("rel_corr_norm_mean", float("nan")),
                cd=corr.get("frac_drug", float("nan")),
                cc=corr.get("frac_cell", float("nan")),
                cw=corr.get("frac_within_drug", float("nan")),
                dd=dp.get("frac_drug", float("nan")),
                dc=dp.get("frac_cell", float("nan")),
                dw=dp.get("frac_within_drug", float("nan")),
                ad=da.get("frac_drug", float("nan")),
                ac=da.get("frac_cell", float("nan")),
                aw=da.get("frac_within_drug", float("nan")),
            )
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize T3-DG attribution")
    parser.add_argument("--runs-root", default="experiments/dgraph_attribution")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.runs_root)
    if not root.is_absolute():
        root = REPO_ROOT / root
    out = Path(args.out) if args.out else root / "attribution_report.md"
    if not out.is_absolute():
        out = REPO_ROOT / out
    records = []
    for run_dir in sorted((root / "runs").glob("*_s0")):
        record = _read_run(run_dir, fold=args.fold)
        if record is not None:
            records.append(record)
    if not records:
        raise SystemExit(f"{root} 下没有 attribution_pairs.parquet")
    order = {name: index for index, name in enumerate(VARIANTS)}
    records.sort(key=lambda item: order.get(item["run"].removesuffix("_s0"), 999))
    rows = [_variant_metrics(record) for record in records]
    report = [
        "# T3-DG 归因对照（LDO fold0 / seed0）",
        "",
        "## 控制组",
        "",
        _format_table(rows),
        "",
        "## 全局 R² 的来源",
        "",
        _format_r2(rows),
        "",
        "## 预测差分量",
        "",
        _format_components(rows),
        "",
        "## 层次分解",
        "",
        _format_decomposition(rows),
        "",
        "说明：`修正范数比` = `mean(||correction|| / ||z_P1||)`；`Δpred/σres` = "
        "`std(y_pred - y_P1) / std(y_true - y_P1)`；`corr(Δaux, residual)` 为药内中心化后的相关；"
        "`边残差/边权` = `mean(|Δa_ij|) / mean(a_ij)`。",
    ]
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    payload = {row["run"]: row for row in rows}
    (root / "attribution_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                row["run"]: {
                    "per_drug_scc": row["per_drug_scc"],
                    "delta_scc": row["per_drug_scc_delta"].get("delta_mean"),
                    "delta_pred_to_residual": row["delta_pred_to_residual"],
                    "corr_aux_residual_within_drug": row["corr_aux_residual_within_drug"],
                    "gate_within_drug_std": row["gate_within_drug_std"],
                    "edge_delta_fraction": row["edge_delta_fraction"],
                }
                for row in rows
            },
            ensure_ascii=False,
            indent=2,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
