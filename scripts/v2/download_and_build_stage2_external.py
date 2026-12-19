"""Download and build Stage 2 external assets.

Includes DepMap 24Q4, Hallmark 50+, L1000, TCGA 8-cancer and I-SPY2.

Designed to run on Colab High-RAM CPU (zero GPU compute units!) or locally with network access.
Writes compact, SHA-256-locked tensors into ``--out-dir`` (default ``data/processed/v2``) and
generates the master ``v2_data_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.data.clinical_cohorts import build_ispy2_cohort
from kite_drp.v2.data.crispr import (
    build_crispr_chronos_asset,
    build_external_cell_inputs,
    download_depmap_24q4_files,
)
from kite_drp.v2.data.pathways import build_hallmark_and_reference_panels
from kite_drp.v2.data.tcga_pancancer import build_tcga_pancancer_assets


def build_v2_data_manifest(out_dir: Path, summaries: dict[str, Any]) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name == "v2_data_manifest.json":
            continue
        artifacts.append(
            {
                "relpath": path.relative_to(out_dir).as_posix(),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": "v2.0-stage2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_artifacts": len(artifacts),
        "total_mb": round(sum(a["bytes"] for a in artifacts) / 1e6, 2),
        "summaries": summaries,
        "artifacts": artifacts,
    }
    manifest_path = out_dir / "v2_data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 external data builder")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed/v2")
    parser.add_argument("--skip-depmap", action="store_true")
    parser.add_argument("--skip-pathways", action="store_true")
    parser.add_argument("--skip-tcga", action="store_true")
    parser.add_argument("--skip-ispy2", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    pdir = Path(args.processed_dir)
    rdir = Path(args.raw_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}

    # Load existing summaries so partial resume still builds a complete manifest
    for key, fname in [
        ("gdsc2_master", "gdsc2_master_audit.json"),
        ("external_holdout_lock", "external_holdout_lock.json"),
        ("pathways_and_panels", "hallmark_pathways_summary.json"),
        ("crispr_chronos", "crispr_chronos_summary.json"),
        ("external_cell_inputs", "external_cell_inputs_summary.json"),
        ("tcga_pancancer", "tcga_pancancer/tcga_pancancer_summary.json"),
        ("clinical_ispy2", "clinical_ispy2/ispy2_summary.json"),
    ]:
        fp = out / fname
        if fp.is_file():
            summaries[key] = json.loads(fp.read_text(encoding="utf-8"))

    # 1. Hallmark 50+ pathways + LINCS L1000 + OncoKB + PAM50
    if not args.skip_pathways:
        print("\n=== [1/4] Hallmark 50+ Pathways & L1000 / OncoKB / PAM50 Panels ===")
        summaries["pathways_and_panels"] = build_hallmark_and_reference_panels(
            processed_dir=pdir,
            raw_dir=rdir / "pathways_v2",
            out_dir=out,
        )
        print(json.dumps(summaries["pathways_and_panels"], indent=2))

    # 2. DepMap 24Q4 CRISPR Chronos + External Holdout Cell Omics
    if not args.skip_depmap:
        print("\n=== [2/4] DepMap 24Q4 CRISPR Chronos & External Holdout Multi-Omics ===")
        dep_files = download_depmap_24q4_files(rdir / "depmap_24q4", need_mutation_cnv=True)
        summaries["crispr_chronos"] = build_crispr_chronos_asset(
            crispr_csv=dep_files["crispr"],
            common_essentials_csv=dep_files.get("common_essentials"),
            processed_dir=pdir,
            external_lock_path=out / "external_holdout_lock.json",
            out_dir=out,
            max_targets=400,
        )
        print(json.dumps(summaries["crispr_chronos"], indent=2))

        expr_24q4 = rdir / "depmap" / "OmicsExpressionProteinCodingGenesTPMLogp1_24Q4.csv"
        model_24q4 = rdir / "depmap" / "Model_24Q4.csv"
        if not expr_24q4.is_file() or not model_24q4.is_file():
            # Download from Figshare 27993248 if not bundled on Colab
            from kite_drp.v2.data.crispr import download_file_stream, fetch_depmap_24q4_urls

            cat = fetch_depmap_24q4_urls()
            if not model_24q4.is_file() and "Model.csv" in cat:
                model_24q4 = download_file_stream(
                    cat["Model.csv"]["download_url"], rdir / "depmap_24q4" / "Model_24Q4.csv"
                )
            if not expr_24q4.is_file() and "OmicsExpressionProteinCodingGenesTPMLogp1.csv" in cat:
                expr_24q4 = download_file_stream(
                    cat["OmicsExpressionProteinCodingGenesTPMLogp1.csv"]["download_url"],
                    rdir / "depmap_24q4" / "OmicsExpressionProteinCodingGenesTPMLogp1_24Q4.csv",
                )
        summaries["external_cell_inputs"] = build_external_cell_inputs(
            expr_csv=expr_24q4,
            mutations_csv=dep_files["mutations"],
            cnv_csv=dep_files["cnv"],
            model_csv=model_24q4,
            processed_dir=pdir,
            external_lock_path=out / "external_holdout_lock.json",
            out_dir=out,
        )
        print(json.dumps(summaries["external_cell_inputs"], indent=2))

    # 3. Pan-Cancer TCGA (8 Core Solid Tumors >3,500 + 33-Cancer Unlabeled Bulk-RNA)
    if not args.skip_tcga:
        print("\n=== [3/4] Pan-Cancer TCGA (UCSC Xena PanCanAtlas) ===")
        summaries["tcga_pancancer"] = build_tcga_pancancer_assets(
            raw_dir=rdir / "tcga_pancan_xena",
            processed_dir=pdir,
            out_dir=out / "tcga_pancancer",
            download=True,
        )
        print(json.dumps(summaries["tcga_pancancer"], indent=2))

    # 4. Independent Clinical Cohort: I-SPY2 (GSE194040)
    if not args.skip_ispy2:
        print("\n=== [4/4] Independent Clinical Cohort: I-SPY2 (GSE194040) ===")
        summaries["clinical_ispy2"] = build_ispy2_cohort(
            raw_dir=rdir / "clinical_ispy2",
            processed_dir=pdir,
            out_dir=out / "clinical_ispy2",
            download=True,
        )
        print(json.dumps(summaries["clinical_ispy2"], indent=2))

    manifest = build_v2_data_manifest(out, summaries)
    print(
        f"\n[DONE] Stage 2 external data build complete in {time.time() - t0:.1f}s "
        f"| {manifest['n_artifacts']} files | {manifest['total_mb']} MB"
    )


if __name__ == "__main__":
    main()
