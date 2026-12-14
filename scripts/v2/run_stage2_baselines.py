"""CLI entrypoint for KITE-DRP v2.0 Stage 2 DrEval baseline freezing (LCO 3x5 & LTO 9-fold)."""

from __future__ import annotations

import argparse
import json

from kite_drp.v2.baselines import run_stage2_baseline_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 DrEval baselines")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--out-dir", default="experiments/v2/stage2")
    parser.add_argument("--hallmark-npz", default="data/processed/v2/hallmark_pathways.npz")
    parser.add_argument("--panels-json", default="data/processed/v2/reference_gene_panels.json")
    parser.add_argument("--protocols", nargs="+", default=["lco", "lto"], choices=["lco", "lto"])
    parser.add_argument("--lco-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gbdt-estimators", type=int, default=800)
    parser.add_argument("--nn-epochs", type=int, default=80)
    args = parser.parse_args()

    summary = run_stage2_baseline_suite(
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        out_dir=args.out_dir,
        hallmark_npz=args.hallmark_npz,
        panels_json=args.panels_json,
        protocols=tuple(args.protocols),
        lco_seeds=tuple(args.lco_seeds),
        device_str=args.device,
        gbdt_estimators=args.gbdt_estimators,
        nn_epochs=args.nn_epochs,
    )
    print("\n=== STAGE 2 BASELINES COMPLETE ===")
    print(json.dumps(summary["runtime"], indent=2))
    if summary.get("lco_3x5_grand_summary"):
        print("\n--- LCO (3 seeds x 5 folds) Summary ---")
        for m, info in summary["lco_3x5_grand_summary"].items():
            fm, fs = info["mean"], info["sd"]
            print(
                f"  {m:28s} | DrugSCC {fm['per_drug_scc']:.4f}±{fs['per_drug_scc']:.4f} "
                f"| RawNDCG5 {fm['per_cell_ndcg5']:.4f} | cNDCG5 {fm['centered_ndcg5']:.4f} "
                f"| pHit5 {fm['personalized_hit5']:.4f} | RMSE {fm['global_rmse']:.4f}"
            )


if __name__ == "__main__":
    main()
