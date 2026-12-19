"""Generate Stage 1 (Phase 0) diagnostic figure: Assay-Cost Pareto & KD Controls."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    data = json.loads(Path("experiments/v2/stage1/stage1_summary.json").read_text(encoding="utf-8"))
    models = data["models"]
    out_fig = Path("plans&notes/v2/stage1_pareto_and_kd.png")
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel A: Clinical Assay Ladder (Per-Drug SCC across 0 / 64 / 128 / 512 / 18,396 genes)
    ax = axes[0]
    tiers = ["S0_DNA_Only", "S1_RNA_64", "S1_RNA_128", "S2_RNA_512"]
    x_pos = np.arange(len(tiers))
    x_labels = [
        "S0\n(0 RNA\nDNA Panel)",
        "S1-64\n(+64 HVG\n0.35%)",
        "S1-128\n(+128 HVG\n0.70%)",
        "S2-512\n(+512 HVG\n2.78%)",
    ]

    styles = {
        "Scratch": ("#64748b", "o", "--", "Scratch (Same Input)"),
        "Self_KD": ("#94a3b8", "s", ":", "Self-KD (Same Input OOF)"),
        "OOF_KD_Resp": ("#0ea5e9", "^", "-.", "OOF-KD (Response Only)"),
        "OOF_KD_Full": ("#dc2626", "D", "-", "OOF-KD (Full: Resp+Rank+Manifold+RKD)"),
        "Shuffled_Teacher": ("#a855f7", "x", ":", "Shuffled Teacher (Neg. Control)"),
    }
    for cond, (color, marker, ls, label) in styles.items():
        means = [models[f"{t}__{cond}"]["fold_mean"]["per_drug_scc"] for t in tiers]
        sds = [models[f"{t}__{cond}"]["fold_sd"]["per_drug_scc"] for t in tiers]
        ax.errorbar(
            x_pos,
            means,
            yerr=sds,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0 if cond == "OOF_KD_Full" else 1.5,
            markersize=6.5,
            capsize=3,
            label=label,
        )

    t_super = models["T_Super_Teacher"]["fold_mean"]["per_drug_scc"]
    t_gbdt = models["T_GBDT_FullOmics"]["fold_mean"]["per_drug_scc"]
    ax.axhline(
        t_super,
        color="#111827",
        linestyle="-",
        linewidth=1.8,
        label=f"Super-Teacher (18,396 GE, {t_super:.4f})",
    )
    ax.axhline(
        t_gbdt,
        color="#059669",
        linestyle="--",
        linewidth=1.3,
        label=f"T-GBDT Full-Omics ({t_gbdt:.4f})",
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_ylabel("5-Fold Mean Per-Drug SCC (1 - AUC)", fontsize=10.5)
    ax.set_title(
        "A. Clinical Assay Ladder & Privileged OOF-KD Gain", fontsize=11.5, fontweight="bold"
    )
    ax.set_ylim(-0.01, 0.42)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.legend(
        fontsize=7.6, loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=True, framealpha=0.92
    )

    # Panel B: Net KD Gain (Delta Pooled Per-Drug SCC with 95% Bootstrap CI)
    ax2 = axes[1]
    comps = data["comparisons"]
    width = 0.25
    deltas_vs_scratch = [comps[t]["kd_full_vs_scratch_scc"]["delta_mean"] for t in tiers]
    err_lo_s = [
        comps[t]["kd_full_vs_scratch_scc"]["delta_mean"]
        - comps[t]["kd_full_vs_scratch_scc"]["ci_low"]
        for t in tiers
    ]
    err_hi_s = [
        comps[t]["kd_full_vs_scratch_scc"]["ci_high"]
        - comps[t]["kd_full_vs_scratch_scc"]["delta_mean"]
        for t in tiers
    ]

    deltas_vs_self = [comps[t]["kd_full_vs_self_kd_scc"]["delta_mean"] for t in tiers]
    err_lo_self = [
        comps[t]["kd_full_vs_self_kd_scc"]["delta_mean"]
        - comps[t]["kd_full_vs_self_kd_scc"]["ci_low"]
        for t in tiers
    ]
    err_hi_self = [
        comps[t]["kd_full_vs_self_kd_scc"]["ci_high"]
        - comps[t]["kd_full_vs_self_kd_scc"]["delta_mean"]
        for t in tiers
    ]

    deltas_resp = [comps[t]["kd_resp_vs_scratch_scc"]["delta_mean"] for t in tiers]
    err_lo_r = [
        comps[t]["kd_resp_vs_scratch_scc"]["delta_mean"]
        - comps[t]["kd_resp_vs_scratch_scc"]["ci_low"]
        for t in tiers
    ]
    err_hi_r = [
        comps[t]["kd_resp_vs_scratch_scc"]["ci_high"]
        - comps[t]["kd_resp_vs_scratch_scc"]["delta_mean"]
        for t in tiers
    ]

    ax2.bar(
        x_pos - width,
        deltas_resp,
        width,
        yerr=[err_lo_r, err_hi_r],
        capsize=3,
        color="#38bdf8",
        label="OOF-KD (Resp) vs Scratch",
    )
    ax2.bar(
        x_pos,
        deltas_vs_scratch,
        width,
        yerr=[err_lo_s, err_hi_s],
        capsize=3,
        color="#dc2626",
        label="OOF-KD (Full) vs Scratch",
    )
    ax2.bar(
        x_pos + width,
        deltas_vs_self,
        width,
        yerr=[err_lo_self, err_hi_self],
        capsize=3,
        color="#f59e0b",
        label="OOF-KD (Full) vs Self-KD",
    )

    for i, val in enumerate(deltas_vs_scratch):
        ax2.text(
            i,
            val + err_hi_s[i] + 0.0025,
            f"+{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#b91c1c",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.75,
            },
        )

    ax2.axhline(0.0, color="#111827", linewidth=1.0)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        ["S0\n(0 RNA)", "S1-64\n(64 RNA)", "S1-128\n(128 RNA)", "S2-512\n(512 RNA)"], fontsize=9.5
    )
    ax2.set_ylabel("Paired Δ Pooled Per-Drug SCC (95% Bootstrap CI)", fontsize=10.5)
    ax2.set_title(
        "B. Privileged KD Net Gain Scales with Information Gap", fontsize=11.5, fontweight="bold"
    )
    ax2.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax2.legend(fontsize=8.2, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_fig, bbox_inches="tight")
    print(f"Saved figure to {out_fig}")


if __name__ == "__main__":
    main()
