"""Generate Stage 2 publication-grade diagnostic figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    base = json.loads(
        Path("experiments/v2/stage2/stage2_baselines_summary.json").read_text(encoding="utf-8")
    )
    man = json.loads(Path("data/processed/v2/v2_data_manifest.json").read_text(encoding="utf-8"))
    out_dir = Path("plans&notes/v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    lco = base["lco_3x5_grand_summary"]
    lto = base["runs"]["p4_lto_s0"]["models"]

    # =========================================================================
    # Figure 1: LCO 3x5 vs LTO 9-fold Per-Drug SCC & Raw vs Centered NDCG@5
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=180)

    order = sorted(lco.keys(), key=lambda k: lco[k]["mean"]["per_drug_scc"], reverse=False)
    labels_short = {
        "Ridge_FullGE": "Ridge (Full 18k GE)",
        "S2_L1000_978__Ridge": "S2-L1000 Ridge (944 RNA)",
        "ElasticNet_TopGenes": "ElasticNet (2k HVG+Hallmark)",
        "S2_L1000_978__MLP_Scratch": "S2-L1000 MLP Scratch",
        "Naive_LineageDrugMean": "Naive Lineage+Drug Mean",
        "XGBoost_FullOmics": "XGBoost Global (GPU)",
        "LightGBM_FullOmics": "LightGBM Global",
        "S1_RNA_128_HVG__MLP_Scratch": "S1-128 HVG MLP Scratch",
        "CatBoost_FullOmics": "CatBoost Global (GPU)",
        "S1_RNA_64_HVG__MLP_Scratch": "S1-64 HVG MLP Scratch",
        "S0_DNA_Only__Ridge": "S0 DNA-Only Ridge",
        "S0_DNA_Only__MLP_Scratch": "S0 DNA-Only MLP Scratch",
        "Legacy_B0_Bilinear": "Legacy v1 B0 Bilinear",
        "Legacy_T0_Multimodal": "Legacy v1 T0 CrossAttn",
        "Naive_DrugMean": "Naive Drug-Mean",
    }

    y_pos = np.arange(len(order))
    lco_means = [lco[k]["mean"]["per_drug_scc"] for k in order]
    lco_sds = [lco[k]["sd"]["per_drug_scc"] for k in order]
    lto_means = [lto[k]["fold_mean"]["per_drug_scc"] for k in order]
    lto_sds = [lto[k]["fold_sd"]["per_drug_scc"] for k in order]

    ax = axes[0]
    h = 0.36
    ax.barh(
        y_pos + h / 2,
        lco_means,
        height=h,
        xerr=lco_sds,
        color="#2563eb",
        alpha=0.88,
        capsize=2.5,
        label="LCO (3 seeds × 5 folds)",
    )
    ax.barh(
        y_pos - h / 2,
        lto_means,
        height=h,
        xerr=lto_sds,
        color="#f97316",
        alpha=0.88,
        capsize=2.5,
        label="LTO (9 unseen tissues)",
    )
    ax.axvline(
        lco["Naive_LineageDrugMean"]["mean"]["per_drug_scc"],
        color="#dc2626",
        ls="--",
        lw=1.2,
        alpha=0.8,
        label="Lineage Shortcut (0.249)",
    )
    ax.axvline(0.0, color="#334155", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels_short.get(k, k) for k in order], fontsize=8.5)
    ax.set_xlabel("Mean Per-Drug Spearman Correlation (1 - AUC)", fontsize=10)
    ax.set_title(
        "A. Frozen DrEval Baselines: LCO (3×5) vs LTO (9 Tissues)", fontsize=11, fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    # Panel B: De-shortcutting proof (Raw NDCG@5 vs Centered-NDCG@5 & pHit@5)
    ax2 = axes[1]
    key_models = [
        "Naive_DrugMean",
        "Legacy_T0_Multimodal",
        "Legacy_B0_Bilinear",
        "S0_DNA_Only__MLP_Scratch",
        "S1_RNA_128_HVG__MLP_Scratch",
        "Naive_LineageDrugMean",
        "LightGBM_FullOmics",
        "S2_L1000_978__Ridge",
        "ElasticNet_TopGenes",
        "Ridge_FullGE",
    ]
    xk = np.arange(len(key_models))
    raw_n5 = [lco[k]["mean"]["per_cell_ndcg5"] for k in key_models]
    cen_n5 = [lco[k]["mean"]["centered_ndcg5"] for k in key_models]
    phit5 = [lco[k]["mean"]["personalized_hit5"] for k in key_models]

    ax2.plot(
        xk,
        raw_n5,
        marker="o",
        ls="--",
        color="#94a3b8",
        lw=2.0,
        label="Raw NDCG@5 (compressed by pan-cytotoxics)",
    )
    ax2.plot(
        xk,
        cen_n5,
        marker="D",
        ls="-",
        color="#dc2626",
        lw=2.4,
        label="Centered-NDCG@5 (fold-safe drug-mean removed)",
    )
    ax2.plot(
        xk, phit5, marker="^", ls="-.", color="#059669", lw=2.0, label="Personalized Top-5 Hit Rate"
    )

    ax2.annotate(
        f"Naive shortcut\nRaw={raw_n5[0]:.3f}\ncNDCG5={cen_n5[0]:.3f}",
        xy=(0, cen_n5[0]),
        xytext=(0.7, 0.21),
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
        fontsize=8,
        color="#991b1b",
    )
    ax2.annotate(
        f"Ridge FullGE\ncNDCG5={cen_n5[-1]:.3f} (+0.175)\npHit5={phit5[-1]:.3f} (5.5×)",
        xy=(len(key_models) - 1, cen_n5[-1]),
        xytext=(5.2, 0.63),
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
        fontsize=8,
        color="#991b1b",
    )
    short_x = {
        "Naive_DrugMean": "Naive\nDrugMean",
        "Legacy_T0_Multimodal": "Legacy T0\nCrossAttn",
        "Legacy_B0_Bilinear": "Legacy B0\nBilinear",
        "S0_DNA_Only__MLP_Scratch": "S0 DNA\nMLP",
        "S1_RNA_128_HVG__MLP_Scratch": "S1-128\nMLP",
        "Naive_LineageDrugMean": "Naive\nLineage",
        "LightGBM_FullOmics": "LightGBM\nGlobal",
        "S2_L1000_978__Ridge": "S2-L1000\nRidge",
        "ElasticNet_TopGenes": "ElasticNet\n2k+Hallmark",
        "Ridge_FullGE": "Ridge\n18k GE",
    }
    ax2.set_xticks(xk)
    ax2.set_xticklabels([short_x[k] for k in key_models], fontsize=8, rotation=22, ha="right")
    ax2.set_ylabel("Per-Cell Ranking Metric Score", fontsize=10)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title(
        "B. De-Shortcut Proof: Raw vs Centered Personalized Ranking (LCO)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), fontsize=8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "stage2_dreval_and_shortcut.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 2: LTO 9-Tissue Heatmap + Stage 2 Data Ecosystem Overview
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=180)

    # Panel A: LTO Heatmap
    ax_h = axes2[0]
    hm_models = [
        "Ridge_FullGE",
        "S2_L1000_978__Ridge",
        "ElasticNet_TopGenes",
        "S2_L1000_978__MLP_Scratch",
        "S0_DNA_Only__Ridge",
        "LightGBM_FullOmics",
        "S1_RNA_128_HVG__MLP_Scratch",
        "XGBoost_FullOmics",
    ]
    tissues = [f["test_groups"][0] for f in lto["Ridge_FullGE"]["per_fold"]]
    mat = np.zeros((len(tissues), len(hm_models)), dtype=np.float64)
    for j, mn in enumerate(hm_models):
        for i, pf in enumerate(lto[mn]["per_fold"]):
            mat[i, j] = float(pf["per_drug_scc"])

    im = ax_h.imshow(mat, cmap="YlOrRd", vmin=-0.03, vmax=0.31, aspect="auto")
    ax_h.set_yticks(np.arange(len(tissues)))
    ax_h.set_yticklabels(tissues, fontsize=9)
    ax_h.set_xticks(np.arange(len(hm_models)))
    ax_h.set_xticklabels(
        [labels_short[m].replace(" ", "\n") for m in hm_models],
        fontsize=7.5,
        rotation=20,
        ha="right",
    )
    for i in range(len(tissues)):
        for j in range(len(hm_models)):
            val = mat[i, j]
            txt_c = "white" if val > 0.19 else "#0f172a"
            ax_h.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=txt_c,
                fontsize=8,
                fontweight="bold",
            )
    fig2.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04, label="Per-Drug SCC (Unseen Tissue)")
    ax_h.set_title(
        "A. Leave-Tissue-Out (LTO) Cross-Cancer Generalization", fontsize=11, fontweight="bold"
    )

    # Panel B: Pan-Cancer TCGA 8-Tumor + I-SPY2 + External Holdout Sample Counts
    ax_d = axes2[1]
    tcga_counts = man["summaries"]["tcga_pancancer"]["clinical_8cancer"]["per_cancer_counts"]
    tcga_sorted = sorted(tcga_counts.items(), key=lambda kv: kv[1], reverse=True)
    bar_labels = [f"TCGA-{k}" for k, _ in tcga_sorted] + [
        "I-SPY2\n(GSE194040)",
        "GDSC2\nM-716",
        "External\nHoldout",
    ]
    bar_vals = [v for _, v in tcga_sorted] + [
        man["summaries"]["clinical_ispy2"]["n_patients"],
        man["summaries"]["gdsc2_master"]["n_cells"],
        man["summaries"]["external_holdout_lock"]["n_holdout_cells_union"],
    ]
    bar_colors = ["#0ea5e9"] * len(tcga_sorted) + ["#8b5cf6", "#10b981", "#f59e0b"]
    xb = np.arange(len(bar_labels))
    bars = ax_d.bar(xb, bar_vals, color=bar_colors, alpha=0.9, edgecolor="#1e293b", linewidth=0.5)
    for rect, v in zip(bars, bar_vals, strict=False):
        ax_d.text(
            rect.get_x() + rect.get_width() / 2,
            v + 22,
            f"{v}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax_d.set_xticks(xb)
    ax_d.set_xticklabels(bar_labels, fontsize=8, rotation=28, ha="right")
    ax_d.set_ylabel("Number of Patients / Cell Lines", fontsize=10)
    ax_d.set_ylim(0, max(bar_vals) * 1.16)
    ax_d.set_title(
        "B. Stage 2 Locked Multi-Cohort Ecosystem (n=3,790 TCGA + 987 I-SPY2)",
        fontsize=11,
        fontweight="bold",
    )
    ax_d.grid(axis="y", alpha=0.25)

    fig2.tight_layout()
    fig2.savefig(out_dir / "stage2_lto_heatmap_and_data.png", dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print("Saved Stage 2 figures to:", out_dir)


if __name__ == "__main__":
    main()
