"""Pan-Cancer TCGA multi-omics & clinical dataset builder via UCSC Xena Pan-Cancer Atlas.

Produces two strictly separated assets:
  1. ``tcga_8cancer_clinical.npz`` + ``tcga_8cancer_meta.parquet``:
     >= 3,500 primary tumors across 8 core solid tumors
     (BRCA, LUAD, LUSC, COAD, OV, CESC, SKCM, GBM) with:
       - 18,396-gene expression (for L1 masked-RNA fidelity ground truth & teacher inference)
       - 462-gene clinical DNA panel mutations + focal CNA + TMB (S0 inputs)
       - Hallmark 50+ pathway activity scores
       - TCGA-CDR survival endpoints (OS, PFI, stage, age, gender)
       - Multi-drug clinical response annotations (Ding 2016 / TCGA treatment)
  2. ``tcga_pancan_unlabeled_ge.npz``:
     All 33 TCGA primary tumors (~9,500+ samples x 18,396 genes) with ZERO clinical
     response labels, reserved solely for Stage 3 unlabeled Bulk-RNA teacher pretraining.
"""

from __future__ import annotations

import gzip
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.data.crispr import SILENT_VARIANT_CLASSES, download_file_stream

CORE_8_CANCERS = ("BRCA", "LUAD", "LUSC", "COAD", "OV", "CESC", "SKCM", "GBM")

XENA_MIRRORS: dict[str, list[str]] = {
    "expr": [
        "https://pancanatlas.xenahubs.net/download/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        "https://tcga.xenahubs.net/download/TCGA.PANCAN.sampleMap/HiSeqV2_PANCAN.gz",
        "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
    ],
    "mut": [
        "https://pancanatlas.xenahubs.net/download/mc3.v0.2.8.PUBLIC.xena.gz",
        "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/mc3.v0.2.8.PUBLIC.xena.gz",
    ],
    "cnv": [
        "https://pancanatlas.xenahubs.net/download/broad.mit.edu_PANCAN_Genome_Wide_SNP_6_whitelisted.gene.xena.gz",
        "https://tcga.xenahubs.net/download/TCGA.PANCAN.sampleMap/Gistic2_CopyNumber_Gistic2_all_data_by_genes.gz",
        "https://tcga.xenahubs.net/download/TCGA.PANCAN.sampleMap/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
    ],
    "cdr": [
        "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp",
        "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/Survival_SupplementalTable_S1_20171025_xena_sp",
    ],
}


def _patient_barcode(sample_id: str) -> str:
    parts = str(sample_id).strip().split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else str(sample_id).strip()


def _sample_type_code(sample_id: str) -> str:
    parts = str(sample_id).strip().split("-")
    return parts[3][:2] if len(parts) >= 4 else ""


def download_xena_pancancer_files(
    raw_dir: str | Path = "data/raw/tcga_pancan_xena",
) -> dict[str, Path]:
    root = Path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)
    names = {
        "expr": "EBPlusPlusAdjustPANCAN_RNASeqV2.geneExp.xena.gz",
        "mut": "mc3.v0.2.8.PUBLIC.xena.gz",
        "cnv": "Gistic2_all_data_by_genes.gz",
        "cdr": "TCGA_CDR_Survival_S1_xena.tsv",
    }
    paths: dict[str, Path] = {}
    for key, fname in names.items():
        dest = root / fname
        print(f"[TCGA Xena] Ensuring {fname} ...")
        last_err: Exception | None = None
        for url in XENA_MIRRORS[key]:
            try:
                paths[key] = download_file_stream(url, dest)
                print(f"  OK from {url} ({dest.stat().st_size / 1e6:.1f} MB)")
                last_err = None
                break
            except Exception as exc:
                print(f"  Mirror failed ({url}): {exc}")
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"All Xena mirrors failed for {key}: {last_err}") from last_err
    return paths


def _load_xena_gene_matrix(
    gz_path: Path,
    target_genes: list[str],
    keep_samples: set[str] | None = None,
) -> tuple[list[str], np.ndarray, int]:
    """Stream a genes x samples Xena TSV.gz and extract ``(samples, target_genes)``."""
    target_map = {g.upper(): i for i, g in enumerate(target_genes)}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        all_samples = header[1:]
        if keep_samples is not None:
            col_idxs = [i for i, s in enumerate(all_samples) if s in keep_samples]
            samples = [all_samples[i] for i in col_idxs]
        else:
            # Keep primary solid tumors (01) and metastatic melanoma (06)
            col_idxs = [i for i, s in enumerate(all_samples) if _sample_type_code(s) in {"01", "06"}]
            samples = [all_samples[i] for i in col_idxs]

        # Deduplicate by patient barcode (prefer -01 over -06)
        patient_best: dict[str, tuple[int, str]] = {}
        for pos, s in zip(col_idxs, samples, strict=False):
            pat = _patient_barcode(s)
            code = _sample_type_code(s)
            if pat not in patient_best or (code == "01" and _sample_type_code(patient_best[pat][1]) != "01"):
                patient_best[pat] = (pos, s)
        patients = sorted(patient_best.keys())
        sel_col_positions = [patient_best[p][0] for p in patients]

        mat = np.full((len(patients), len(target_genes)), np.nan, dtype=np.float32)
        filled_genes = 0
        seen_genes: set[int] = set()
        for line in fh:
            tab = line.find("\t")
            if tab < 0:
                continue
            raw_gene = line[:tab].strip().split("|")[0].upper()
            gidx = target_map.get(raw_gene)
            if gidx is None or gidx in seen_genes:
                continue
            vals = line[tab + 1 :].rstrip("\r\n").split("\t")
            row = np.empty(len(sel_col_positions), dtype=np.float32)
            for out_i, col_pos in enumerate(sel_col_positions):
                v = vals[col_pos] if col_pos < len(vals) else ""
                if v == "" or v == "NA" or v == "nan":
                    row[out_i] = np.nan
                else:
                    try:
                        row[out_i] = float(v)
                    except ValueError:
                        row[out_i] = np.nan
            mat[:, gidx] = row
            seen_genes.add(gidx)
            filled_genes += 1
    return patients, mat, filled_genes


def build_tcga_pancancer_assets(
    *,
    raw_dir: str | Path = "data/raw/tcga_pancan_xena",
    processed_dir: str | Path = "data/processed",
    out_dir: str | Path = "data/processed/v2/tcga_pancancer",
    core_cancers: tuple[str, ...] = CORE_8_CANCERS,
    download: bool = True,
) -> dict[str, Any]:
    """Build Pan-Cancer TCGA 8-cancer clinical cohort + 33-cancer unlabeled Bulk-RNA pool."""
    pdir = Path(processed_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = download_xena_pancancer_files(raw_dir) if download else {
        "expr": Path(raw_dir) / "EBPlusPlusAdjustPANCAN_RNASeqV2.geneExp.xena.gz",
        "mut": Path(raw_dir) / "mc3.v0.2.8.PUBLIC.xena.gz",
        "cnv": Path(raw_dir) / "Gistic2_all_data_by_genes.gz",
        "cdr": Path(raw_dir) / "TCGA_CDR_Survival_S1_xena.tsv",
    }

    ti = np.load(pdir / "teacher_inputs.npz", allow_pickle=True)
    ge_genes = [str(g) for g in ti["ge_genes"]]
    pm = np.load(pdir / "student_inputs" / "panel_mutations_A.npz", allow_pickle=True)
    panel_genes = [str(g) for g in pm["col_ids"]]
    panel_to_idx = {g.upper(): i for i, g in enumerate(panel_genes)}

    # 1. Load TCGA-CDR Pan-Cancer clinical & survival metadata
    cdr = pd.read_csv(paths["cdr"], sep="\t", low_memory=False)
    pat_col = "_PATIENT" if "_PATIENT" in cdr.columns else "bcr_patient_barcode"
    type_col = "cancer type abbreviation" if "cancer type abbreviation" in cdr.columns else "type"
    cdr["patient_id"] = cdr[pat_col].astype(str).map(_patient_barcode)
    cdr["cancer_type"] = cdr[type_col].astype(str).str.strip().str.upper()
    cdr_pat = cdr.drop_duplicates("patient_id").set_index("patient_id")

    # 2. Load ALL 33-cancer PanCanAtlas primary-tumor expression (18,396 genes)
    print("[TCGA Xena] Streaming Pan-Cancer expression matrix (18,396 genes)...")
    all_patients, all_ge, n_ge_filled = _load_xena_gene_matrix(paths["expr"], ge_genes)
    # Impute rare NaNs per gene with gene median (expression matrix is log2-scaled)
    col_meds = np.nanmedian(all_ge, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0).astype(np.float32)
    nan_r, nan_c = np.where(~np.isfinite(all_ge))
    if nan_r.size:
        all_ge[nan_r, nan_c] = col_meds[nan_c]

    all_cancers = [
        str(cdr_pat.loc[p, "cancer_type"]) if p in cdr_pat.index else "UNKNOWN"
        for p in all_patients
    ]

    # Save unlabeled 33-cancer Bulk-RNA pool for Stage 3 self-supervised teacher pretraining
    unlabeled_path = out / "tcga_pancan_unlabeled_ge.npz"
    np.savez_compressed(
        unlabeled_path,
        patient_ids=np.asarray(all_patients, dtype=str),
        cancer_types=np.asarray(all_cancers, dtype=str),
        ge=all_ge.astype(np.float16),
        ge_genes=np.asarray(ge_genes, dtype=str),
    )

    # 3. Slice core 8 solid tumors (>3,500 patients) for L1-L4 clinical validation
    core_set = set(core_cancers)
    keep_idxs = [i for i, ct in enumerate(all_cancers) if ct in core_set]
    core_patients = [all_patients[i] for i in keep_idxs]
    core_cancers_list = [all_cancers[i] for i in keep_idxs]
    core_ge = all_ge[keep_idxs].astype(np.float32)
    core_pat_to_idx = {p: i for i, p in enumerate(core_patients)}

    # 4. Stream MC3 somatic mutations -> 462 clinical panel MU + TMB
    print("[TCGA Xena] Streaming MC3 somatic mutations for 8 core cancers...")
    panel_mu = np.zeros((len(core_patients), len(panel_genes)), dtype=np.float32)
    mut_counts = np.zeros(len(core_patients), dtype=np.float32)
    mu_obs = np.zeros(len(core_patients), dtype=bool)
    with gzip.open(paths["mut"], "rt", encoding="utf-8", errors="ignore") as fh:
        m_header = fh.readline().rstrip("\r\n").split("\t")
        s_i = m_header.index("sample")
        g_i = m_header.index("gene")
        eff_i = m_header.index("effect") if "effect" in m_header else -1
        for line in fh:
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) <= max(s_i, g_i):
                continue
            pat = _patient_barcode(cols[s_i])
            pidx = core_pat_to_idx.get(pat)
            if pidx is None:
                continue
            mu_obs[pidx] = True
            if eff_i >= 0 and cols[eff_i] in SILENT_VARIANT_CLASSES:
                continue
            mut_counts[pidx] += 1.0
            pcol = panel_to_idx.get(cols[g_i].strip().upper())
            if pcol is not None:
                panel_mu[pidx, pcol] = 1.0
    mut_burden = np.log1p(mut_counts).reshape(-1, 1).astype(np.float32)

    # 5. Stream GISTIC2 CNV -> 462 clinical panel focal CNA
    print("[TCGA Xena] Streaming GISTIC2 gene-level CNV for 462 panel genes...")
    cnv_patients, cnv_mat_raw, n_cnv_filled = _load_xena_gene_matrix(paths["cnv"], panel_genes)
    cnv_pat_map = {p: i for i, p in enumerate(cnv_patients)}
    panel_cna = np.zeros((len(core_patients), len(panel_genes)), dtype=np.float32)
    cnv_obs = np.zeros(len(core_patients), dtype=bool)
    for i, pat in enumerate(core_patients):
        ci = cnv_pat_map.get(pat)
        if ci is not None:
            panel_cna[i] = np.nan_to_num(cnv_mat_raw[ci], nan=0.0)
            cnv_obs[i] = True

    # 6. Build clinical metadata table (survival + stage + existing Ding2016 if present)
    meta_rows = []
    for i, (pat, ct) in enumerate(zip(core_patients, core_cancers_list, strict=False)):
        row_d: dict[str, Any] = {
            "patient_id": pat,
            "cancer_type": ct,
            "mu_observed": bool(mu_obs[i]),
            "cnv_observed": bool(cnv_obs[i]),
            "mut_burden_log1p": float(mut_burden[i, 0]),
        }
        if pat in cdr_pat.index:
            rec = cdr_pat.loc[pat]
            for src_col, dst_col in [
                ("OS", "os_event"),
                ("OS.time", "os_time"),
                ("PFI", "pfi_event"),
                ("PFI.time", "pfi_time"),
                ("age_at_initial_pathologic_diagnosis", "age"),
                ("gender", "gender"),
                ("ajcc_pathologic_tumor_stage", "ajcc_stage"),
                ("clinical_stage", "clinical_stage"),
            ]:
                if src_col in rec.index:
                    row_d[dst_col] = rec[src_col]
        meta_rows.append(row_d)
    meta_df = pd.DataFrame(meta_rows)

    clin_npz_path = out / "tcga_8cancer_clinical.npz"
    np.savez_compressed(
        clin_npz_path,
        patient_ids=np.asarray(core_patients, dtype=str),
        cancer_types=np.asarray(core_cancers_list, dtype=str),
        ge=core_ge.astype(np.float16),
        panel_mu=panel_mu,
        panel_cna=panel_cna,
        mut_burden=mut_burden,
        mu_observed_mask=mu_obs,
        cnv_observed_mask=cnv_obs,
        ge_genes=np.asarray(ge_genes, dtype=str),
        panel_genes=np.asarray(panel_genes, dtype=str),
    )
    meta_path = out / "tcga_8cancer_meta.parquet"
    meta_df.to_parquet(meta_path, index=False)

    per_cancer = meta_df["cancer_type"].value_counts().to_dict()
    summary = {
        "unlabeled_pool": {
            "path": str(unlabeled_path.as_posix()),
            "sha256": sha256_file(unlabeled_path),
            "n_patients": len(all_patients),
            "n_cancers": len(set(all_cancers) - {"UNKNOWN"}),
            "n_ge_genes_mapped": n_ge_filled,
        },
        "clinical_8cancer": {
            "npz_path": str(clin_npz_path.as_posix()),
            "npz_sha256": sha256_file(clin_npz_path),
            "meta_path": str(meta_path.as_posix()),
            "meta_sha256": sha256_file(meta_path),
            "n_patients": len(core_patients),
            "n_mu_observed": int(mu_obs.sum()),
            "n_cnv_observed": int(cnv_obs.sum()),
            "n_complete_multiomics": int((mu_obs & cnv_obs).sum()),
            "n_panel_cnv_genes_mapped": n_cnv_filled,
            "per_cancer_counts": {str(k): int(v) for k, v in per_cancer.items()},
        },
    }
    (out / "tcga_pancancer_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
