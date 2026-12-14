"""DepMap 24Q4 CRISPR Chronos privileged supervision & external holdout cell omics builder."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kite_drp.v2.contracts import sha256_file

DEPMAP_24Q4_FIGSHARE_API = "https://api.figshare.com/v2/articles/27993248"

SILENT_VARIANT_CLASSES = {
    "Silent",
    "Intron",
    "3'UTR",
    "5'UTR",
    "3'Flank",
    "5'Flank",
    "IGR",
    "RNA",
    "lincRNA",
    "Noncoding",
    "SYNONYMOUS",
    "INTRON",
}


def _strip_depmap_gene(col: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", str(col)).strip()


def fetch_depmap_24q4_urls() -> dict[str, dict[str, Any]]:
    """Query Figshare API for exact DepMap 24Q4 Public download URLs."""
    req = urllib.request.Request(
        DEPMAP_24Q4_FIGSHARE_API,
        headers={"User-Agent": "KITE-DRP-v2/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files: dict[str, dict[str, Any]] = {}
    for item in data.get("files", []):
        name = str(item.get("name", ""))
        files[name] = {
            "download_url": item.get("download_url"),
            "size": int(item.get("size", 0)),
            "md5": item.get("computed_md5") or item.get("supplied_md5"),
        }
    return files


def download_file_stream(url: str, dest: str | Path, *, min_bytes: int = 100) -> Path:
    """Download a remote file atomically with streaming and resume-skip if valid."""
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.stat().st_size >= min_bytes:
        return out
    tmp = out.with_suffix(out.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "KITE-DRP-v2/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file too small from {url}")
    tmp.replace(out)
    return out


def download_depmap_24q4_files(
    raw_dir: str | Path = "data/raw/depmap_24q4",
    *,
    need_mutation_cnv: bool = True,
) -> dict[str, Path]:
    """Download DepMap 24Q4 CRISPRGeneEffect, CommonEssentials, Mutations, and CNV."""
    root = Path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)
    catalog = fetch_depmap_24q4_urls()

    targets = [
        ("crispr", ["CRISPRGeneEffect.csv"]),
        (
            "common_essentials",
            ["CRISPRInferredCommonEssentials.csv", "AchillesCommonEssentialControls.csv"],
        ),
    ]
    if need_mutation_cnv:
        targets.extend(
            [
                ("mutations", ["OmicsSomaticMutations.csv"]),
                ("cnv", ["OmicsCNGene.csv"]),
            ]
        )

    downloaded: dict[str, Path] = {}
    for key, candidates in targets:
        matched_name = next((c for c in candidates if c in catalog), None)
        if matched_name is None:
            # Case-insensitive fallback
            lower_map = {k.lower(): k for k in catalog}
            for c in candidates:
                if c.lower() in lower_map:
                    matched_name = lower_map[c.lower()]
                    break
        if matched_name is None:
            if key == "common_essentials":
                continue
            raise FileNotFoundError(
                f"Could not locate {candidates} in DepMap 24Q4 Figshare article 27993248"
            )
        url = catalog[matched_name]["download_url"]
        dest = root / matched_name
        print(f"[DepMap 24Q4] Downloading {matched_name} ({catalog[matched_name]['size']/1e6:.1f} MB)...")
        downloaded[key] = download_file_stream(url, dest)
    return downloaded


def build_crispr_chronos_asset(
    *,
    crispr_csv: str | Path,
    common_essentials_csv: str | Path | None = None,
    processed_dir: str | Path = "data/processed",
    external_lock_path: str | Path = "data/processed/v2/external_holdout_lock.json",
    out_dir: str | Path = "data/processed/v2",
    max_targets: int = 400,
) -> dict[str, Any]:
    """Align DepMap 24Q4 CRISPR Chronos scores to GDSC2 M-716 and external holdout cells.

    Selects up to ``max_targets`` selective (non-pan-essential) vulnerability genes:
      1. Direct GDSC2 drug targets present in CRISPR
      2. Clinical 462 DNA Panel genes present in CRISPR
      3. Top high-variance selective dependency genes across cell lines
    """
    pdir = Path(processed_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load GDSC2 cell order, drug targets, and panel genes
    ti = np.load(pdir / "teacher_inputs.npz", allow_pickle=True)
    eligible = ti["eligible_mask"].astype(bool)
    gdsc_cells = [str(c) for c in ti["cell_line_uid"][eligible]]
    # Exact 715 order matching gdsc2_master.parquet / V2DatasetBundle
    master_p = out / "gdsc2_master.parquet"
    if master_p.is_file():
        master = pd.read_parquet(master_p, columns=["cell_line_uid"])
        master_set = set(master["cell_line_uid"].astype(str).unique())
    else:
        tp = pd.read_parquet(pdir / "teacher_pairs.parquet", columns=["cell_line_uid", "has_teacher_omics", "eligible_cell_line", "auc"])
        tp = tp[tp["has_teacher_omics"].astype(bool) & tp["eligible_cell_line"].astype(bool) & tp["auc"].notna()]
        master_set = set(tp["cell_line_uid"].astype(str).unique())
    gdsc_cells = [c for c in gdsc_cells if c in master_set]

    df_drug = np.load(pdir / "drug_features.npz", allow_pickle=True)
    target_genes_all = [str(g) for g in df_drug["target_genes"]]
    active_target_mask = df_drug["targets"].astype(bool).any(axis=0)
    drug_target_set = {
        target_genes_all[i] for i in range(len(target_genes_all)) if active_target_mask[i]
    }

    pm = np.load(pdir / "student_inputs" / "panel_mutations_A.npz", allow_pickle=True)
    panel_gene_set = {str(g) for g in pm["col_ids"]}

    # External holdout cells
    ext_cells: list[str] = []
    if Path(external_lock_path).is_file():
        lock = json.loads(Path(external_lock_path).read_text(encoding="utf-8"))
        ext_cells = [str(c) for c in lock.get("holdout_cell_ids", [])]

    # Common essential genes exclusion set
    pan_essential_set: set[str] = set()
    if common_essentials_csv is not None and Path(common_essentials_csv).is_file():
        ce_df = pd.read_csv(common_essentials_csv)
        first_col = ce_df.columns[0]
        pan_essential_set = {_strip_depmap_gene(v) for v in ce_df[first_col].dropna().tolist()}

    crispr = pd.read_csv(crispr_csv, index_col=0, low_memory=False)
    crispr.index = crispr.index.astype(str)
    crispr.columns = [_strip_depmap_gene(c) for c in crispr.columns]
    # Keep first occurrence if duplicate symbols
    crispr = crispr.loc[:, ~crispr.columns.duplicated()]

    # Empirical pan-essential filter (in addition to official list)
    col_mean = crispr.mean(axis=0)
    col_frac_dep = (crispr < -0.5).mean(axis=0)
    col_std = crispr.std(axis=0)
    empirical_pan = set(col_mean[(col_mean < -1.0) & (col_frac_dep > 0.85)].index.tolist())
    excluded_pan = pan_essential_set | empirical_pan

    valid_genes = [
        g
        for g in crispr.columns
        if g not in excluded_pan
        and np.isfinite(col_std[g])
        and float(col_std[g]) >= 0.08
        and float(crispr[g].notna().mean()) >= 0.90
    ]
    valid_set = set(valid_genes)

    # Tiered gene selection (deterministic)
    tier1_targets = sorted(drug_target_set & valid_set)
    tier2_panel = sorted((panel_gene_set & valid_set) - set(tier1_targets))
    remaining = [g for g in valid_genes if g not in set(tier1_targets) and g not in set(tier2_panel)]
    remaining_sorted = sorted(remaining, key=lambda g: float(col_std[g]), reverse=True)

    selected = list(tier1_targets)
    for g in tier2_panel:
        if len(selected) >= max_targets:
            break
        selected.append(g)
    for g in remaining_sorted:
        if len(selected) >= max_targets:
            break
        selected.append(g)

    def _align_cells(cell_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        mat = np.full((len(cell_list), len(selected)), np.nan, dtype=np.float32)
        obs = np.zeros(len(cell_list), dtype=bool)
        crispr_sub = crispr[selected]
        idx_set = set(crispr_sub.index)
        for i, cid in enumerate(cell_list):
            if cid in idx_set:
                row = crispr_sub.loc[cid]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                mat[i] = row.to_numpy(dtype=np.float32)
                obs[i] = True
        return mat, obs

    gdsc_mat, gdsc_obs = _align_cells(gdsc_cells)
    ext_mat, ext_obs = _align_cells(ext_cells)

    npz_path = out / "crispr_chronos.npz"
    np.savez_compressed(
        npz_path,
        cell_ids=np.asarray(gdsc_cells, dtype=str),
        crispr_scores=gdsc_mat,
        observed_mask=gdsc_obs,
        ext_cell_ids=np.asarray(ext_cells, dtype=str),
        ext_crispr_scores=ext_mat,
        ext_observed_mask=ext_obs,
        gene_names=np.asarray(selected, dtype=str),
        is_drug_target=np.asarray([g in drug_target_set for g in selected], dtype=bool),
        is_panel_gene=np.asarray([g in panel_gene_set for g in selected], dtype=bool),
    )

    summary = {
        "path": str(npz_path.as_posix()),
        "sha256": sha256_file(npz_path),
        "n_raw_crispr_cells": int(crispr.shape[0]),
        "n_raw_crispr_genes": int(crispr.shape[1]),
        "n_pan_essential_excluded": int(len(excluded_pan)),
        "n_selected_genes": int(len(selected)),
        "n_selected_drug_targets": int(sum(g in drug_target_set for g in selected)),
        "n_selected_panel_genes": int(sum(g in panel_gene_set for g in selected)),
        "gdsc_n_cells": int(len(gdsc_cells)),
        "gdsc_n_observed": int(gdsc_obs.sum()),
        "gdsc_coverage_rate": float(gdsc_obs.mean()) if len(gdsc_cells) else 0.0,
        "ext_n_cells": int(len(ext_cells)),
        "ext_n_observed": int(ext_obs.sum()),
        "ext_coverage_rate": float(ext_obs.mean()) if len(ext_cells) else 0.0,
    }
    (out / "crispr_chronos_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def build_external_cell_inputs(
    *,
    expr_csv: str | Path = "data/raw/depmap/OmicsExpressionProteinCodingGenesTPMLogp1_24Q4.csv",
    mutations_csv: str | Path,
    cnv_csv: str | Path,
    model_csv: str | Path = "data/raw/depmap/Model_24Q4.csv",
    processed_dir: str | Path = "data/processed",
    external_lock_path: str | Path = "data/processed/v2/external_holdout_lock.json",
    out_dir: str | Path = "data/processed/v2",
) -> dict[str, Any]:
    """Build exact GDSC2-compatible multi-omics & S0 DNA panel tensors for external holdout cells."""
    pdir = Path(processed_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lock = json.loads(Path(external_lock_path).read_text(encoding="utf-8"))
    ext_cells = [str(c) for c in lock["holdout_cell_ids"]]
    ext_set = set(ext_cells)
    cell_to_idx = {c: i for i, c in enumerate(ext_cells)}

    ti = np.load(pdir / "teacher_inputs.npz", allow_pickle=True)
    ge_genes = [str(g) for g in ti["ge_genes"]]
    pm = np.load(pdir / "student_inputs" / "panel_mutations_A.npz", allow_pickle=True)
    panel_genes = [str(g) for g in pm["col_ids"]]
    panel_to_idx = {g: i for i, g in enumerate(panel_genes)}

    # 1. Expression (18,396 genes)
    expr_df = pd.read_csv(expr_csv, index_col=0, low_memory=False)
    expr_df.index = expr_df.index.astype(str)
    expr_df = expr_df[expr_df.index.isin(ext_set)].copy()
    expr_df.columns = [_strip_depmap_gene(c) for c in expr_df.columns]
    expr_df = expr_df.loc[:, ~expr_df.columns.duplicated()]

    ge_mat = np.zeros((len(ext_cells), len(ge_genes)), dtype=np.float32)
    ge_obs = np.zeros(len(ext_cells), dtype=bool)
    shared_ge = [g for g in ge_genes if g in expr_df.columns]
    ge_col_pos = [ge_genes.index(g) for g in shared_ge]
    for cid, row in expr_df[shared_ge].iterrows():
        i = cell_to_idx[str(cid)]
        ge_mat[i, ge_col_pos] = np.nan_to_num(row.to_numpy(dtype=np.float32), nan=0.0)
        ge_obs[i] = True

    # 2. Panel Mutations (462 genes) + TMB
    panel_mu = np.zeros((len(ext_cells), len(panel_genes)), dtype=np.float32)
    mut_counts = np.zeros(len(ext_cells), dtype=np.float32)
    mu_obs = np.zeros(len(ext_cells), dtype=bool)
    header_cols = pd.read_csv(mutations_csv, nrows=0).columns.tolist()
    model_col = "ModelID" if "ModelID" in header_cols else header_cols[0]
    gene_col = "HugoSymbol" if "HugoSymbol" in header_cols else "Gene"
    vclass_col = next(
        (c for c in ("VariantInfo", "VariantType", "MolecularConsequence", "VepImpact") if c in header_cols),
        None,
    )
    usecols = [model_col, gene_col] + ([vclass_col] if vclass_col else [])
    for chunk in pd.read_csv(mutations_csv, usecols=usecols, dtype=str, chunksize=500_000, low_memory=False):
        sub = chunk[chunk[model_col].isin(ext_set)]
        if len(sub) == 0:
            continue
        for mid in sub[model_col].unique():
            mu_obs[cell_to_idx[str(mid)]] = True
        if vclass_col is not None:
            sub = sub[~sub[vclass_col].isin(SILENT_VARIANT_CLASSES)]
        counts = sub[model_col].value_counts()
        for mid, cnt in counts.items():
            mut_counts[cell_to_idx[str(mid)]] += float(cnt)
        sub_panel = sub[sub[gene_col].isin(panel_to_idx)]
        for mid, gene in zip(sub_panel[model_col], sub_panel[gene_col], strict=False):
            panel_mu[cell_to_idx[str(mid)], panel_to_idx[str(gene)]] = 1.0
    mut_burden = np.log1p(mut_counts).reshape(-1, 1).astype(np.float32)

    # 3. Panel focal CNA (462 genes) — log2 ratio matching teacher_inputs.npz['cnv']
    cnv_df = pd.read_csv(cnv_csv, index_col=0, low_memory=False)
    cnv_df.index = cnv_df.index.astype(str)
    cnv_df = cnv_df[cnv_df.index.isin(ext_set)].copy()
    cnv_df.columns = [_strip_depmap_gene(c) for c in cnv_df.columns]
    cnv_df = cnv_df.loc[:, ~cnv_df.columns.duplicated()]

    panel_cna = np.zeros((len(ext_cells), len(panel_genes)), dtype=np.float32)
    cnv_obs = np.zeros(len(ext_cells), dtype=bool)
    shared_cnv = [g for g in panel_genes if g in cnv_df.columns]
    cnv_col_pos = [panel_to_idx[g] for g in shared_cnv]
    for cid, row in cnv_df[shared_cnv].iterrows():
        i = cell_to_idx[str(cid)]
        # DepMap OmicsCNGene is log2(CN ratio + 1); convert to centered log2(CN/2) scale ~ (2^x - 1) -> log2(max(r, 0.25))
        vals = np.nan_to_num(row.to_numpy(dtype=np.float32), nan=1.0)
        panel_cna[i, cnv_col_pos] = vals - 1.0
        cnv_obs[i] = True

    # 4. Lineages
    model_df = pd.read_csv(model_csv, usecols=["ModelID", "OncotreeLineage"], dtype=str, low_memory=False)
    lin_map = model_df.set_index("ModelID")["OncotreeLineage"].fillna("Unknown").to_dict()
    cell_lineages = [str(lin_map.get(c, "Unknown")) for c in ext_cells]

    npz_path = out / "external_cell_inputs.npz"
    np.savez_compressed(
        npz_path,
        cell_ids=np.asarray(ext_cells, dtype=str),
        ge=ge_mat,
        ge_observed_mask=ge_obs,
        panel_mu=panel_mu,
        mu_observed_mask=mu_obs,
        panel_cna=panel_cna,
        cnv_observed_mask=cnv_obs,
        mut_burden=mut_burden,
        cell_lineages=np.asarray(cell_lineages, dtype=str),
        ge_genes=np.asarray(ge_genes, dtype=str),
        panel_genes=np.asarray(panel_genes, dtype=str),
    )

    summary = {
        "path": str(npz_path.as_posix()),
        "sha256": sha256_file(npz_path),
        "n_external_cells": len(ext_cells),
        "n_ge_observed": int(ge_obs.sum()),
        "n_mu_observed": int(mu_obs.sum()),
        "n_cnv_observed": int(cnv_obs.sum()),
        "n_all_three_observed": int((ge_obs & mu_obs & cnv_obs).sum()),
        "ge_gene_overlap": len(shared_ge),
        "panel_cnv_gene_overlap": len(shared_cnv),
    }
    (out / "external_cell_inputs_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
