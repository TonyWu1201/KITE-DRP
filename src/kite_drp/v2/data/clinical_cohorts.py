"""Independent clinical cohort builder: I-SPY2 (GSE194040) neoadjuvant breast cancer pCR."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.data.crispr import download_file_stream

ISPY2_MATRIX_DIR_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040/matrix/"
ISPY2_SUPPL_DIR_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040/suppl/"


def _list_ncbi_dir(dir_url: str) -> list[str]:
    import urllib.request

    req = urllib.request.Request(dir_url, headers={"User-Agent": "KITE-DRP-v2/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    hrefs = re.findall(r'href="([^"]+)"', html)
    return [h for h in hrefs if not h.startswith(("?", "/", "http")) and h != "../"]


def _parse_geo_series_matrix_metadata(matrix_gz: Path) -> pd.DataFrame:
    """Extract sample titles, GSM IDs, and clinical characteristics from GEO series matrix."""
    gsm_ids: list[str] = []
    titles: list[str] = []
    char_rows: list[list[str]] = []

    with gzip.open(matrix_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsm_ids = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                char_rows.append(vals)

    n = len(gsm_ids)
    records: list[dict[str, Any]] = []
    for i in range(n):
        rec: dict[str, Any] = {
            "gsm_id": gsm_ids[i],
            "sample_title": titles[i] if i < len(titles) else "",
        }
        # Extract numeric I-SPY2 patient ID from title (e.g. X100108 or Patient 100108)
        m = re.search(r"(\d{5,7})", rec["sample_title"])
        if m:
            rec["patient_num_id"] = m.group(1)
        for row in char_rows:
            if i >= len(row):
                continue
            cell = row[i]
            if ":" in cell:
                k, v = cell.split(":", 1)
                key = re.sub(r"[^a-z0-9]+", "_", k.strip().lower()).strip("_")
                rec[key] = v.strip()
        records.append(rec)
    return pd.DataFrame(records)


def build_ispy2_cohort(
    *,
    raw_dir: str | Path = "data/raw/clinical_ispy2",
    processed_dir: str | Path = "data/processed",
    out_dir: str | Path = "data/processed/v2/clinical_ispy2",
    download: bool = True,
) -> dict[str, Any]:
    """Download & align I-SPY2 (GSE194040, ~988 breast cancer patients, multi-arm pCR)."""
    rdir = Path(raw_dir)
    pdir = Path(processed_dir)
    out = Path(out_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    matrix_files: list[Path] = []
    expr_gz: Path | None = None
    if download:
        print("[I-SPY2] Discovering GSE194040 matrix & supplementary files from NCBI GEO...")
        m_names = [f for f in _list_ncbi_dir(ISPY2_MATRIX_DIR_URL) if f.endswith("series_matrix.txt.gz")]
        for mn in m_names:
            dest = rdir / mn
            print(f"  Downloading {mn} ...")
            matrix_files.append(download_file_stream(ISPY2_MATRIX_DIR_URL + mn, dest))

        s_names = _list_ncbi_dir(ISPY2_SUPPL_DIR_URL)
        # Strictly prefer GeneLevel (HGNC symbols, n=988) over ProbeLevel (Agilent probes)
        expr_candidates = (
            [f for f in s_names if "genelevel" in f.lower() and f.endswith(".gz")]
            or [f for f in s_names if "geneexp" in f.lower() and "probe" not in f.lower() and f.endswith(".gz")]
            or [f for f in s_names if f.endswith(".txt.gz")]
        )
        if not expr_candidates:
            raise FileNotFoundError(f"No gene expression file found in {ISPY2_SUPPL_DIR_URL}: {s_names}")
        chosen = expr_candidates[0]
        print(f"  Downloading {chosen} ...")
        expr_gz = download_file_stream(ISPY2_SUPPL_DIR_URL + chosen, rdir / chosen)
    else:
        matrix_files = sorted(rdir.glob("*series_matrix.txt.gz"))
        cands = sorted(rdir.glob("*gene*txt.gz")) or sorted(rdir.glob("*.txt.gz"))
        expr_gz = cands[0]

    meta_frames = [_parse_geo_series_matrix_metadata(mf) for mf in matrix_files]
    meta_df = pd.concat(meta_frames, ignore_index=True).drop_duplicates("gsm_id").reset_index(drop=True)
    assert expr_gz is not None
    expr_raw = pd.read_csv(expr_gz, sep="\t", index_col=0, low_memory=False)
    expr_raw.index = expr_raw.index.astype(str).str.strip().str.upper()
    expr_raw = expr_raw.loc[~expr_raw.index.duplicated()]

    # Match expression column IDs (e.g. X100108 or 100108) to series matrix metadata
    expr_cols = [str(c).strip() for c in expr_raw.columns]
    col_num_map: dict[str, str] = {}
    for c in expr_cols:
        m = re.search(r"(\d{5,7})", c)
        if m:
            col_num_map[m.group(1)] = c

    meta_df["expr_col"] = meta_df["patient_num_id"].map(col_num_map) if "patient_num_id" in meta_df.columns else None
    # Direct fallback match on sample_title / gsm_id
    col_set = set(expr_cols)
    miss = meta_df["expr_col"].isna()
    meta_df.loc[miss, "expr_col"] = meta_df.loc[miss, "sample_title"].map(
        lambda x: x if x in col_set else None
    )
    aligned_meta = meta_df.dropna(subset=["expr_col"]).drop_duplicates("expr_col").reset_index(drop=True)

    # Normalize pCR column
    pcr_col = next((c for c in aligned_meta.columns if "pcr" in c.lower()), None)
    arm_col = next((c for c in aligned_meta.columns if c.lower() in {"arm", "treatment_arm", "drug_arm"} or "arm" in c.lower()), None)
    if pcr_col is not None:
        aligned_meta["pcr_binary"] = pd.to_numeric(aligned_meta[pcr_col], errors="coerce")
    else:
        aligned_meta["pcr_binary"] = np.nan
    aligned_meta["treatment_arm"] = aligned_meta[arm_col].astype(str) if arm_col else "Unknown"

    # Align expression to GDSC2 18,396 gene vocabulary
    ti = np.load(pdir / "teacher_inputs.npz", allow_pickle=True)
    ge_genes = [str(g) for g in ti["ge_genes"]]
    expr_sub = expr_raw[aligned_meta["expr_col"].tolist()]
    mat = np.full((len(aligned_meta), len(ge_genes)), np.nan, dtype=np.float32)
    expr_idx_map = {g: i for i, g in enumerate(expr_sub.index)}
    expr_vals = expr_sub.to_numpy(dtype=np.float32)  # (G_raw, N)
    n_mapped_genes = 0
    for j, g in enumerate(ge_genes):
        ri = expr_idx_map.get(g.upper())
        if ri is not None:
            mat[:, j] = expr_vals[ri, :]
            n_mapped_genes += 1
    # Replace missing genes with 0 after storing gene_observed_mask
    gene_obs_mask = np.isfinite(mat).any(axis=0)
    col_meds = np.nanmedian(mat, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0).astype(np.float32)
    nr, nc = np.where(~np.isfinite(mat))
    if nr.size:
        mat[nr, nc] = col_meds[nc]

    npz_path = out / "ispy2_clinical.npz"
    np.savez_compressed(
        npz_path,
        sample_ids=aligned_meta["gsm_id"].to_numpy(dtype=str),
        ge=mat.astype(np.float16),
        gene_observed_mask=gene_obs_mask,
        ge_genes=np.asarray(ge_genes, dtype=str),
    )
    meta_path = out / "ispy2_meta.parquet"
    aligned_meta.to_parquet(meta_path, index=False)

    arm_counts = aligned_meta["treatment_arm"].value_counts().to_dict()
    pcr_valid = aligned_meta["pcr_binary"].dropna()
    summary = {
        "npz_path": str(npz_path.as_posix()),
        "npz_sha256": sha256_file(npz_path),
        "meta_path": str(meta_path.as_posix()),
        "meta_sha256": sha256_file(meta_path),
        "n_patients": int(len(aligned_meta)),
        "n_pcr_labeled": int(len(pcr_valid)),
        "pcr_positive_rate": float(pcr_valid.mean()) if len(pcr_valid) else float("nan"),
        "n_ge_genes_mapped": int(n_mapped_genes),
        "arm_counts": {str(k): int(v) for k, v in arm_counts.items()},
    }
    (out / "ispy2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
