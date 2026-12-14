"""Extract Stage 1 summary JSON from Colab output and print full diagnostic tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    src_path = Path(sys.argv[1])
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    parts: list[str] = []
    for o in raw.get("outputs", []):
        t = o.get("text", "")
        parts.append("".join(t) if isinstance(t, list) else str(t))
    full_text = "".join(parts)

    s_tag = "=== STAGE1_SUMMARY_JSON_START ==="
    e_tag = "=== STAGE1_SUMMARY_JSON_END ==="
    print(full_text.split(s_tag)[0])
    assert s_tag in full_text and e_tag in full_text, "Summary JSON markers not found!"

    js_str = full_text.split(s_tag)[1].split(e_tag)[0].strip()
    data = json.loads(js_str)

    out = Path("experiments/v2/stage1/stage1_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out}\n")
    print("Runtime:", json.dumps(data["runtime"], indent=2))
    print("Dataset:", json.dumps(data["dataset_summary"], indent=2))
    print("Gate G0:", json.dumps(data["gate_g0"], indent=2))
    print("\nStack weights per fold:")
    for i, sw in enumerate(data["stack_weights_per_fold"]):
        print(f"  Fold {i}: {sw}")

    print("\n--- MODELS (5-Fold Mean ± SD | Pooled 715 Cells) ---")
    for m, info in data["models"].items():
        fm, fs, p = info["fold_mean"], info["fold_sd"], info["pooled"]
        print(
            f"{m:28s} | DrugSCC {fm['per_drug_scc']:.4f}±{fs['per_drug_scc']:.4f} "
            f"(pool {p['per_drug_scc']:.4f}) | DrugPCC {fm['per_drug_pcc']:.4f} "
            f"| NDCG@5 {fm['per_cell_ndcg5']:.4f}±{fs['per_cell_ndcg5']:.4f} "
            f"| Hit@5 {fm['per_cell_hit5']:.4f} | CellSCC {fm['per_cell_scc']:.4f} "
            f"| RMSE {fm['global_rmse']:.4f} | R2 {fm['global_r2']:.4f} "
            f"| const {p['n_constant_pred_drugs']}"
        )

    print("\n--- PAIRED COMPARISONS (Pooled 715 Cells / 286 Drugs) ---")
    for tier, comp in data["comparisons"].items():
        print(f"\n[{tier}] deploy_params={comp['deploy_params']:,}")
        print(
            f"  Retention: Scratch={comp['retention_scratch_scc_pct']:.2f}% -> "
            f"OOF-KD-Full={comp['retention_kd_full_scc_pct']:.2f}% (SCC) | "
            f"NDCG@5 Retention={comp['retention_kd_full_ndcg5_pct']:.2f}%"
        )
        for k in (
            "teacher_gap_vs_scratch_scc",
            "kd_full_vs_scratch_scc",
            "kd_full_vs_scratch_ndcg5",
            "kd_resp_vs_scratch_scc",
            "kd_full_vs_self_kd_scc",
            "kd_full_vs_shuffled_scc",
        ):
            c = comp[k]
            print(
                f"  {k:28s}: delta={c['delta_mean']:+.4f} "
                f"95%CI=[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] "
                f"p={c['wilcoxon_p']:.3e} win={c['win_rate'] * 100:.1f}% (n={c['n_units']})"
            )


if __name__ == "__main__":
    main()
