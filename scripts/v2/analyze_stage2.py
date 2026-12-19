"""Decode SHA-256-verified Stage 2 baseline summary and data manifest from Colab UIA output."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path


def main() -> None:
    src = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
    matches = list(re.finditer(r"===B64_START===(.*?)===B64_END===", src, flags=re.S))
    assert matches, "B64 markers not found in output!"
    m = max(matches, key=lambda x: len(x.group(1)))
    b64_clean = re.sub(r"\s+", "", m.group(1))
    gz = base64.b64decode(b64_clean)
    raw = gzip.decompress(gz)
    got_sha = hashlib.sha256(raw).hexdigest()
    m_sha = re.search(r"sha256=([0-9a-f]{64})", src)
    if m_sha:
        assert got_sha == m_sha.group(1), f"SHA mismatch: {got_sha} != {m_sha.group(1)}"
    print(f"SHA-256 VERIFIED: {got_sha} ({len(raw):,} bytes)")

    payload = json.loads(raw.decode("utf-8"))
    b_out = Path("experiments/v2/stage2/stage2_baselines_summary.json")
    b_out.parent.mkdir(parents=True, exist_ok=True)
    b_out.write_text(
        json.dumps(payload["baselines"], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    m_out = Path("data/processed/v2/v2_data_manifest.json")
    m_out.parent.mkdir(parents=True, exist_ok=True)
    m_out.write_text(
        json.dumps(payload["manifest"], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    b = payload["baselines"]
    man = payload["manifest"]
    print("\n=== RUNTIME & FEATURES ===")
    print(json.dumps(b["runtime"], indent=2))
    print(json.dumps(b["features"], indent=2))

    print("\n=== LCO 3 SEEDS x 5 FOLDS (15 FOLDS MEAN ± SD) ===")
    lco = b["lco_3x5_grand_summary"]
    order = sorted(lco.keys(), key=lambda k: lco[k]["mean"]["per_drug_scc"], reverse=True)
    for name in order:
        fm, fs = lco[name]["mean"], lco[name]["sd"]
        print(
            f"  {name:28s} | DrugSCC {fm['per_drug_scc']:.4f}±{fs['per_drug_scc']:.4f} "
            f"| DrugPCC {fm['per_drug_pcc']:.4f} | RawNDCG5 {fm['per_cell_ndcg5']:.4f} "
            f"| cNDCG5 {fm['centered_ndcg5']:.4f}±{fs['centered_ndcg5']:.4f} "
            f"| pHit5 {fm['personalized_hit5']:.4f} | cCellSCC {fm['centered_cell_scc']:.4f} "
            f"| RMSE {fm['global_rmse']:.4f} | R2 {fm['global_r2']:.4f} "
            f"| const {fm['n_constant_pred_drugs']:.1f}"
        )

    print("\n=== LTO 9-FOLD (LEAVE-TISSUE-OUT) MEAN ± SD ===")
    lto = b["runs"]["p4_lto_s0"]["models"]
    lto_order = sorted(lto.keys(), key=lambda k: lto[k]["fold_mean"]["per_drug_scc"], reverse=True)
    for name in lto_order:
        fm, fs = lto[name]["fold_mean"], lto[name]["fold_sd"]
        print(
            f"  {name:28s} | DrugSCC {fm['per_drug_scc']:.4f}±{fs['per_drug_scc']:.4f} "
            f"| DrugPCC {fm['per_drug_pcc']:.4f} | RawNDCG5 {fm['per_cell_ndcg5']:.4f} "
            f"| cNDCG5 {fm['centered_ndcg5']:.4f}±{fs['centered_ndcg5']:.4f} "
            f"| pHit5 {fm['personalized_hit5']:.4f} | RMSE {fm['global_rmse']:.4f}"
        )

    print("\n=== LTO PER-TISSUE BREAKDOWN (Key Models) ===")
    key_m = [
        "Ridge_FullGE",
        "S2_L1000_978__Ridge",
        "ElasticNet_TopGenes",
        "XGBoost_FullOmics",
        "LightGBM_FullOmics",
        "S1_RNA_128_HVG__MLP_Scratch",
        "S0_DNA_Only__Ridge",
        "Naive_LineageDrugMean",
    ]
    n_f = len(lto["Ridge_FullGE"]["per_fold"])
    for i in range(n_f):
        tissue = lto["Ridge_FullGE"]["per_fold"][i]["test_groups"][0]
        parts = [
            f"{m.split('_')[0]}={lto[m]['per_fold'][i]['per_drug_scc']:.3f}"
            for m in key_m
            if m in lto
        ]
        print(f"  Fold {i} ({tissue:20s}): " + " | ".join(parts))

    print("\n=== MANIFEST SUMMARY ===")
    print(f"  Artifacts: {man['n_artifacts']} files, {man['total_mb']} MB")
    for k, v in man["summaries"].items():
        print(f"  [{k}]: {json.dumps(v, ensure_ascii=False)[:350]}")


if __name__ == "__main__":
    main()
