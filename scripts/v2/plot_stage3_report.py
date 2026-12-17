"""Render outer-fold diagnostics from the Stage 3 audit and source bundle."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

BLUE, ORANGE, TEAL = "#2563eb", "#dc620c", "#087f78"
INK = "#20324a"
SCC = "per_drug_scc"
SUPER = "Super-Teacher"
RIDGE = "Ridge_FullGE"
OUT = Path("plans&notes/v2")


def panel(ax, title, grid="x"):
    ax.set_title(title, loc="left", pad=15, weight="bold", color=INK)
    ax.grid(axis=grid, color="#dfe6ef", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def grouped(ax, labels, series, percent=False):
    y = np.arange(len(labels))
    peak = 0
    for offset, (name, values), color in zip(
        (-0.19, 0.19), series.items(), (BLUE, ORANGE), strict=True
    ):
        bars = ax.barh(y + offset, values, 0.33, label=name, color=color)
        ax.bar_label(
            bars,
            labels=[format(v, ".1%" if percent else ".3f") for v in values],
            padding=4,
            fontsize=9,
        )
        peak = max(peak, max(values))
    ax.set_yticks(y, labels)
    ax.set_ylim(len(y) + 0.5, -0.6)
    ax.set_xlim(0, peak * 1.18)
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower left", ncols=2)
    ax.set_xlabel("Mean simplex weight" if percent else "Mean per-drug SCC")


def diagnostics(d, b):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.22)
    a, w, r, c = axes.flat
    weights = d["stack_weights_summary"]
    pillars = list(weights["p1_lco"]["mean"])
    names = {
        RIDGE: "Full GE Ridge",
        "T_Tab_MultiViewRidge": "Multi-view Ridge",
        "T_Tab_PerDrugLGBM": "Per-drug LightGBM",
        "T_Tab_PerDrugElasticNet": "Per-drug ElasticNet",
        SUPER: SUPER,
    }
    tables = {"LCO": d["lco_15fold_table"], "LTO": d["lto_9fold_table"]}
    models = sorted(
        [RIDGE, *pillars, SUPER], key=lambda m: tables["LCO"][m]["mean"][SCC], reverse=True
    )
    panel(a, "A   |   Held-out performance")
    grouped(
        a,
        [names.get(m, m.removeprefix("T_Neural_")) for m in models],
        {
            f"{p}  ({len(t[SUPER]['per_fold'])} folds)": [t[m]["mean"][SCC] for m in models]
            for p, t in tables.items()
        },
    )
    panel(w, "B   |   Contribution to the stack")
    grouped(
        w,
        [names.get(m, m.removeprefix("T_Neural_")) for m in pillars],
        {p[3:].upper(): [t["mean"][m] for m in pillars] for p, t in weights.items()},
        True,
    )

    ab = d["s0_ablation_table"]
    decision = b["s0_ablation_decision"]
    panel(r, "C   |   R3 ablation on LCO s0", "y")
    for split, label, color, offset in (
        ("val", "Validation", BLUE, 10),
        ("test", "Test", ORANGE, -16),
    ):
        values = [row[split]["super"]["mean"][SCC] for row in ab.values()]
        r.plot(list(ab), values, "o-", color=color, label=label, lw=2)
        for i, v in enumerate(values):
            r.annotate(
                f"{v:.5f}",
                (i, v),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                color=color,
            )
    r.margins(x=0.14, y=0.34)
    r.legend(loc="upper left", ncols=2)
    r.set_ylabel("Super-Teacher per-drug SCC")
    r.set_xlabel(f"Selected on {decision['selection_split']}  ·  {decision['winner']}")
    pooled = b["calibration_s0_pooled"]
    bins = pooled["decile_bins"]
    x = [z["bin"] for z in bins]
    panel(c, "D   |   Uncertainty calibration on pooled LCO s0", "y")
    for k, label, color in (
        ("mean_pred_std", "Predicted SD", BLUE),
        ("rmse", "RMSE", ORANGE),
        ("mean_abs_err", "MAE", TEAL),
    ):
        c.plot(x, [z[k] for z in bins], "o-", color=color, label=label, lw=2, ms=5)
    c.set_xticks(x)
    c.margins(y=0.23)
    c.legend(loc="upper left", ncols=3)
    c.set_ylabel("Response units")
    rho = pooled["error_uncertainty_spearman"]
    c.set_xlabel(f"Predicted SD decile  ·  error–uncertainty Spearman ρ = {rho:.3f}")
    fig.savefig(OUT / "stage3_teacher_pillars_and_ablation.png", dpi=220)
    plt.close(fig)


def comparisons(d):
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.28, h_pad=0.24)
    rows = sorted(d["lto_per_lineage_table"].values(), key=lambda r: r[SCC][SUPER])
    panel(left, f"A   |   LTO across {len(rows)} unseen lineages")
    grouped(
        left, [r["label"] for r in rows], {m: [r[SCC][m] for r in rows] for m in (SUPER, RIDGE)}
    )
    t = d["lco_15fold_table"]
    scores = t[SUPER]["per_fold"]
    pillars = d["stack_weights_summary"]["p1_lco"]["mean"]
    panel(right, "B   |   LCO wins by Super-Teacher", "y")
    x = np.arange(len(scores))
    for off, color, m in ((-0.2, BLUE, RIDGE), (0.2, ORANGE, "Best pillar per fold")):
        gains = []
        for f, row in scores.items():
            best = max(t[k]["per_fold"][f][SCC] for k in pillars)
            gains.append(row[SCC] - (t[m]["per_fold"][f][SCC] if m == RIDGE else best))
        wins = sum(v > 0 for v in gains)
        n = len(gains)
        right.bar(
            x + off, gains, 0.37, color=color, label=f"vs {m}    {wins}/{n}  ({wins / n:.0%})"
        )
    right.margins(y=0.23, x=0.02)
    right.axhline(0, color=INK, lw=0.8)
    right.set_xticks(x, [f.split("_", 2)[2].replace("_", "\n") for f in scores])
    right.set_xlabel("Outer split  ·  seed / fold")
    right.set_ylabel("Paired difference in per-drug SCC")
    right.legend(loc="upper left")
    fig.savefig(OUT / "stage3_lto_and_fm_summary.png", dpi=220)
    plt.close(fig)


def main():
    src = Path("experiments/v2/stage3")
    d = json.loads((src / "stage3_analysis_tables.json").read_text(encoding="utf-8"))
    b = json.loads((src / "stage3_results_bundle.json").read_text(encoding="utf-8"))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bbc6d4",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    diagnostics(d, b)
    comparisons(d)


if __name__ == "__main__":
    main()
