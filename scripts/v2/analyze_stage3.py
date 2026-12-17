"""Audit Stage 3 against aligned outer test folds, retaining source precision."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, wilcoxon

ROOT = Path("experiments/v2")
SUPER = "Super-Teacher"
RIDGE = "Ridge_FullGE"
BASE = (
    RIDGE,
    "S2_L1000_978__Ridge",
    "ElasticNet_TopGenes",
    "LightGBM_FullOmics",
    "Naive_LineageDrugMean",
    "S0_DNA_Only__MLP_Scratch",
    "S1_RNA_128_HVG__MLP_Scratch",
    "Legacy_B0_Bilinear",
    "Legacy_T0_Multimodal",
)
SCC = "per_drug_scc"
COMMON = (SCC, "per_drug_pcc", "global_rmse", "global_r2", "per_cell_ndcg5")
METRICS = (*COMMON, "centered_ndcg5", "personalized_hit5")
CAL = ("err_unc_spearman", "picp_90", "gaussian_nll")
LCO, LTO = "p1_lco", "p4_lto"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def summarize(rows, keys):
    x = np.array([[r[k] for k in keys] for r in rows], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Missing or nonfinite fold measurement")
    return {
        "mean": dict(zip(keys, x.mean(0).tolist(), strict=True)),
        "sd": dict(zip(keys, x.std(0, ddof=1).tolist(), strict=True)),
    }


def paired(delta, indices, metric):
    low, high = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
    wins = delta < 0 if metric == "global_rmse" else delta > 0
    return {
        "n": len(delta),
        "mean_diff": float(delta.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "wins": int(wins.sum()),
        "win_rate": float(wins.mean()),
        "wilcoxon_p": float(wilcoxon(delta, alternative="two-sided").pvalue)
        if delta.any()
        else 1.0,
    }


def align(runs, model, ids, lineages):
    rows = {}
    for run_name, run in runs.items():
        for r in run["models"][model]["per_fold"]:
            key = f"{run_name}_f{r['fold']}"
            if key in rows or (key in lineages and r["test_groups"] != lineages[key]["lineages"]):
                raise ValueError(f"Duplicate or mismatched fold {key}")
            rows[key] = r
    if set(rows) != set(ids):
        raise ValueError(f"Unmatched folds for {model}")
    return {f: {k: rows[f][k] for k in COMMON if k in rows[f]} for f in ids}


def protocol(out, bundle, stage2, p, count):
    folds = {f: r for f, r in sorted(bundle["fold_metrics"].items()) if r["protocol"] == p}
    if len(folds) != count or any(
        f != f"{p}_s{r['seed']}_f{r['fold']}" or f != r["fold_name"] for f, r in folds.items()
    ):
        raise ValueError(f"Unexpected outer folds for {p}")
    pillars = list(next(iter(folds.values()))["pillar_weights"])
    table = {}
    for model in (SUPER, *pillars):
        rows = {}
        for f, r in folds.items():
            src = r["super_test_metrics"] if model == SUPER else r["pillar_test_metrics"][model]
            rows[f] = {k: src[k] for k in METRICS}
        table[model] = {"stage": 3, **summarize(rows.values(), METRICS), "per_fold": rows}
    runs = {k: v for k, v in stage2["runs"].items() if v["protocol"] == p}
    lineages = bundle["lto_fold_lineages"]
    for model in BASE:
        rows = align(runs, model, folds, lineages)
        if p == LCO:
            src = stage2["lco_3x5_grand_summary"][model]
            mean, sd = src["mean"], src["sd"]
        else:
            src = next(iter(runs.values()))["models"][model]
            mean, sd = src["fold_mean"], src["fold_sd"]
        table[model] = {
            "stage": 2,
            "mean": {k: mean[k] for k in COMMON},
            "sd": {k: sd[k] for k in COMMON},
            "per_fold": rows,
        }
    out[f"{p[3:]}_{count}fold_table"] = table
    if p == LTO:
        if set(lineages) != set(folds):
            raise ValueError("Incomplete LTO mapping")
        out["lto_per_lineage_table"] = {
            f: {**lineages[f], SCC: {m: t["per_fold"][f][SCC] for m, t in table.items()}}
            for f in folds
        }
    weights = {f: r["pillar_weights"] for f, r in folds.items()}
    out["stack_weights_summary"][p] = {**summarize(weights.values(), pillars), "per_fold": weights}
    cal = summarize([r["super_test_metrics"] for r in folds.values()], CAL)
    out["calibration_summary"][p] = cal
    tests = out["paired_fold_tests"][p] = {}
    indices = np.random.default_rng(0).integers(count, size=(5000, count))
    for k in METRICS:
        tests[k] = {}
        for models in (BASE, pillars):
            if models is BASE and k not in COMMON:
                continue
            family = []
            for m in models:
                rows = table[m]["per_fold"]
                if any(k not in row for row in rows.values()):
                    tests[k][m] = {
                        "status": "missing_stage2_per_fold",
                        "mean_diff": table[SUPER]["mean"][k] - table[m]["mean"][k],
                    }
                    continue
                delta = np.array([table[SUPER]["per_fold"][f][k] - rows[f][k] for f in folds])
                result = paired(delta, indices, k)
                tests[k][m] = result
                family.append(result)
            if family:
                q = false_discovery_control([r["wilcoxon_p"] for r in family], method="bh")
                for r, value in zip(family, q, strict=True):
                    r["bh_fdr_q"] = float(value)
    s = tests[SCC]
    best = max(pillars, key=lambda m: table[m]["mean"][SCC])
    gate = out["gate_g2_audit"]
    gate["G2-1" if p == LCO else "G2-2"] = {
        "protocol": p,
        "vs_ridge": s[RIDGE],
        "best_mean_pillar": best,
        "vs_best": s[best],
        "significant_gain": all(
            s[m]["mean_diff"] > 0 and s[m]["bh_fdr_q"] < 0.05 for m in (RIDGE, *BASE[-2:], *pillars)
        ),
    }
    oracle = [
        table[SUPER]["per_fold"][f][SCC] - max(table[m]["per_fold"][f][SCC] for m in pillars)
        for f in folds
    ]
    gate["G2-3"][p] = {
        "wins_vs_fold_best": sum(x > 0 for x in oracle),
        "n": count,
        "mean_gain_vs_fold_best": float(np.mean(oracle)),
        "mean_weights": out["stack_weights_summary"][p]["mean"],
        "beats_each_pillar_on_average": all(s[m]["mean_diff"] > 0 for m in pillars),
    }
    print(p, " " * 26, "SCC     PCC    RMSE      R2   NDCG5")
    for m, t in table.items():
        print(f"{m:32}", *(f"{t['mean'][k]:7.4f}" for k in COMMON))


def main():
    stage1 = read("stage1/stage1_summary.json")
    stage2 = read("stage2/stage2_baselines_summary.json")
    bundle = read("stage3/stage3_results_bundle.json")
    gate = {"G2-3": {}}
    out = {
        "methods": {
            "definition": "Stage 2 centered_ndcg5 uses drug_ref_mean and drug_ref_std (z-score). "
            "Stage 3 subtracts drug_ref_mean only. No cross-stage centered or hit tests.",
            "tests": "Super minus comparator. Lower RMSE wins. Paired percentile bootstrap "
            "(5000 draws, seed 0), two-sided Wilcoxon, BH per protocol, metric and comparator "
            "stage. Missing pairs allow mean gaps only. Repeated CV folds overlap.",
            "gate": "SCC gain with q < 0.05 vs Ridge, both legacy models and each pillar. "
            "Complementarity is descriptive. Stage 1 has no fold pairs. Calibration has no cutoff.",
        },
        "gate_g2_audit": gate,
        "paired_fold_tests": {},
        "stack_weights_summary": {},
        "calibration_summary": {"s0_pooled": bundle["calibration_s0_pooled"]},
        "s0_ablation_decision": bundle["s0_ablation_decision"],
    }
    protocol(out, bundle, stage2, LCO, 15)
    protocol(out, bundle, stage2, LTO, 9)
    folds = bundle["fold_metrics"]
    s0 = [f for f in folds if f.startswith("p1_lco_s0_")]
    probe = stage1["models"]["T_Super_Teacher"]["fold_mean"][SCC]
    score = float(np.mean([folds[f]["super_test_metrics"][SCC] for f in s0]))
    gate["G2-1"]["stage1_descriptive"] = {
        "split": stage1["config"]["split_path"],
        "probe_scc": probe,
        "super_s0_scc": score,
        "gain": score - probe,
    }
    out["s0_ablation_table"] = {
        mode: {
            split: {
                m: summarize([rows[f][f"{m}_{split}"] for f in s0], METRICS)
                for m in ("super", "neural")
            }
            for split in ("val", "test")
        }
        for mode, rows in bundle["ablation_folds"].items()
    }
    passed = sum(
        r["leakage_audit_passed"] and all(r["leakage_audit"].values()) for r in folds.values()
    )
    summary = bundle["stage3_teacher_summary"]
    gate["G2-4"] = {
        "passed_folds": passed,
        "total": len(folds),
        "leakage_passed": summary["leakage_audit_passed"]
        and passed == len(folds) == summary["leakage_audit_count"] == summary["n_folds"],
        "calibration": {p: out["calibration_summary"][p]["mean"] for p in (LCO, LTO)},
    }
    (ROOT / "stage3/stage3_analysis_tables.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
