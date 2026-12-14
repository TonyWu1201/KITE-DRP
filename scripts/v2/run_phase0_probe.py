"""CLI entry point for KITE-DRP v2.0 Stage 1 (Phase 0) Rapid Probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kite_drp.v2.phase0_probe import Stage1ProbeConfig, run_stage1_probe


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KITE-DRP v2.0 Stage 1 (Phase 0) Probe")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--split-path", default="data/splits/p1_lco_s0.json")
    parser.add_argument("--out-dir", default="experiments/v2/stage1")
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--teacher-epochs", type=int, default=120)
    parser.add_argument("--student-epochs", type=int, default=160)
    parser.add_argument("--gbdt-backend", default="auto", choices=["auto", "lightgbm", "xgboost"])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    cfg = Stage1ProbeConfig(
        processed_dir=args.processed_dir,
        split_path=args.split_path,
        out_dir=args.out_dir,
        seed=args.seed,
        n_inner_folds=args.inner_folds,
        teacher_mlp_epochs=args.teacher_epochs,
        student_epochs=args.student_epochs,
        gbdt_backend=args.gbdt_backend,
        folds=tuple(args.folds),
    )
    result = run_stage1_probe(cfg)

    print("\n=== Stage 1 Quick Summary (Pooled 5-Fold LCO Test, 1 - AUC) ===")
    for name, info in result["models"].items():
        p = info["pooled"]
        fm = info["fold_mean"]
        fs = info["fold_sd"]
        print(
            f"{name:28s} | Drug SCC: {fm['per_drug_scc']:.4f}±{fs['per_drug_scc']:.4f} "
            f"(pooled {p['per_drug_scc']:.4f}) | "
            f"Cell NDCG@5: {fm['per_cell_ndcg5']:.4f}±{fs['per_cell_ndcg5']:.4f} "
            f"| Hit@5: {fm['per_cell_hit5']:.4f} | RMSE: {fm['global_rmse']:.4f}"
        )
    print("\n=== Gate G0 ===")
    print(json.dumps(result["gate_g0"], indent=2))
    print(f"Full JSON: {Path(args.out_dir) / 'stage1_summary.json'}")


if __name__ == "__main__":
    main()
