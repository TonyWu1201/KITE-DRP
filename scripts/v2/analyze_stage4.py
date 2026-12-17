"""Aggregate Stage 4 fold metrics, retention vs teacher, controls and missing views."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any


def _mean_sd(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "sd": None, "n": 0}
    return {
        "mean": mean(clean),
        "sd": stdev(clean) if len(clean) > 1 else None,
        "n": len(clean),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage4-dir", type=Path, default=Path("experiments/v2/stage4"))
    parser.add_argument(
        "--stage3-summary",
        type=Path,
        default=Path("experiments/v2/stage3/stage3_teacher_summary.json"),
    )
    parser.add_argument("--out-dir", type=Path)
    return parser.parse_args()


def _teacher_means(path: Path) -> dict[str, float | None]:
    if not path.is_file():
        return {"p1_lco": None, "p4_lto": None}
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, float | None] = {"p1_lco": None, "p4_lto": None}
    for protocol in out:
        block = payload.get("protocols", {}).get(protocol, {}).get("super_test_metrics", {})
        stat = block.get("per_drug_scc", {})
        out[protocol] = stat.get("mean")
    return out


def main() -> None:
    args = _parse_args()
    out_dir = args.out_dir or args.stage4_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_root = args.stage4_dir / "runs"
    records: list[dict[str, Any]] = []
    if runs_root.is_dir():
        for path in sorted(runs_root.glob("*/*/*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if "metrics" not in payload or "variant" not in payload:
                continue
            payload["_path"] = str(path)
            records.append(payload)
    if not records:
        raise SystemExit(f"No Stage 4 run metrics found under {runs_root}")

    teacher_mean = _teacher_means(args.stage3_summary)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        control = "none" if row.get("control") == "none" else str(row.get("control"))
        grouped[(control, str(row["variant"]), str(row["protocol"]))].append(row)

    table: list[dict[str, Any]] = []
    for (control, variant, protocol), rows in sorted(grouped.items()):
        mean_metrics = [row["metrics"].get("test", {}).get("mean_centered", {}) for row in rows]
        z_metrics = [row["metrics"].get("test", {}).get("z_centered", {}) for row in rows]

        def collect(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
            return _mean_sd([float(x[key]) for x in items if x.get(key) is not None])

        scc = collect(mean_metrics, "per_drug_scc")
        ref = teacher_mean.get(protocol)
        retention = (
            scc["mean"] / float(ref) if scc["mean"] is not None and ref not in (None, 0) else None
        )
        row = {
            "control": control,
            "variant": variant,
            "protocol": protocol,
            "n_folds": len(rows),
            "parameter_count": int(rows[0].get("parameter_count", 0)),
            "rna_dim": int(rows[0].get("rna_dim", 0)),
            "per_drug_scc": scc,
            "per_drug_pcc": collect(mean_metrics, "per_drug_pcc"),
            "global_rmse": collect(mean_metrics, "global_rmse"),
            "global_r2": collect(mean_metrics, "global_r2"),
            "raw_ndcg5": collect(mean_metrics, "per_cell_ndcg5"),
            "mean_centered_ndcg5": collect(mean_metrics, "centered_ndcg5"),
            "mean_personalized_hit5": collect(mean_metrics, "personalized_hit5"),
            "z_centered_ndcg5": collect(z_metrics, "centered_ndcg5"),
            "z_personalized_hit5": collect(z_metrics, "personalized_hit5"),
            "gaussian_nll": collect(mean_metrics, "gaussian_nll"),
            "picp_90": collect(mean_metrics, "picp_90"),
            "err_unc_spearman": collect(mean_metrics, "err_unc_spearman"),
            "calibration_scale": _mean_sd(
                [float(r.get("calibration_scale", float("nan"))) for r in rows]
            ),
            "best_epoch": _mean_sd([float(r.get("best_epoch", float("nan"))) for r in rows]),
            "retention_vs_super_teacher": retention,
            "teacher_scc_reference": ref,
            "per_drug_scc_folds": {
                str(r["fold_name"]): r["metrics"]["test"]["mean_centered"].get("per_drug_scc")
                for r in rows
            },
        }
        table.append(row)

    # Negative-control deltas against the main distill run of the same variant/protocol.
    main_scc = {
        (r["variant"], r["protocol"]): r["per_drug_scc"]["mean"]
        for r in table
        if r["control"] == "none"
    }
    controls: list[dict[str, Any]] = []
    for row in table:
        if row["control"] == "none":
            continue
        base = main_scc.get((row["variant"], row["protocol"]))
        delta = (
            row["per_drug_scc"]["mean"] - base
            if row["per_drug_scc"]["mean"] is not None and base is not None
            else None
        )
        controls.append(
            {
                "control": row["control"],
                "variant": row["variant"],
                "protocol": row["protocol"],
                "n_folds": row["n_folds"],
                "scc_mean": row["per_drug_scc"]["mean"],
                "delta_vs_distill": delta,
                "z_centered_ndcg5": row["z_centered_ndcg5"]["mean"],
            }
        )

    # S-AnyModal missing-view calibration summary.
    view_summary: dict[str, dict[str, Any]] = {}
    for row in records:
        views = row.get("missing_views") or {}
        for view_name, info in views.items():
            entry = view_summary.setdefault(
                view_name, {"mean_missing_blocks": [], "mean_sigma": [], "per_drug_scc": []}
            )
            entry["mean_missing_blocks"].append(
                float(info.get("mean_missing_blocks", float("nan")))
            )
            entry["mean_sigma"].append(float(info.get("mean_sigma", float("nan"))))
            scc_val = info.get("metrics", {}).get("z_centered", {}).get("per_drug_scc")
            if scc_val is not None:
                entry["per_drug_scc"].append(float(scc_val))
    missing_views = {
        name: {
            "mean_missing_blocks": _mean_sd(vals["mean_missing_blocks"]),
            "mean_sigma": _mean_sd(vals["mean_sigma"]),
            "per_drug_scc": _mean_sd(vals["per_drug_scc"]),
        }
        for name, vals in view_summary.items()
    }

    payload = {
        "schema": "kite_stage4_analysis_v1",
        "n_run_records": len(records),
        "teacher_reference": teacher_mean,
        "primary_table": table,
        "negative_controls": controls,
        "any_modal_missing_views": missing_views,
    }
    (out_dir / "stage4_analysis_tables.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"{'control':9s} {'variant':26s} {'proto':7s} {'n':>2s} "
        f"{'SCC':>7s} {'ret':>6s} {'zNDCG5':>7s} {'mNDCG5':>7s} {'RMSE':>7s} {'PICP90':>7s}"
    )

    def fmt(value: float | None, spec: str) -> str:
        return "NA" if value is None else format(value, spec)

    for row in table:
        scc = row["per_drug_scc"]["mean"]
        ret = row["retention_vs_super_teacher"]
        z_ndcg = row["z_centered_ndcg5"]["mean"]
        m_ndcg = row["mean_centered_ndcg5"]["mean"]
        rmse = row["global_rmse"]["mean"]
        picp = row["picp_90"]["mean"]
        print(
            f"{row['control']:9s} {row['variant']:26s} {row['protocol']:7s} {row['n_folds']:2d} "
            f"{fmt(scc, '.4f'):>7s} {fmt(ret, '.3f'):>6s} {fmt(z_ndcg, '.4f'):>7s} "
            f"{fmt(m_ndcg, '.4f'):>7s} {fmt(rmse, '.4f'):>7s} {fmt(picp, '.4f'):>7s}"
        )
    print(f"Wrote {out_dir / 'stage4_analysis_tables.json'}")


if __name__ == "__main__":
    main()
