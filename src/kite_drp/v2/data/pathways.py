"""MSigDB Hallmark 50+ oncology pathway builder and LINCS L1000 / OncoKB / PAM50 reference panels."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from kite_drp.v2.contracts import sha256_file

HALLMARK_URLS = [
    "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/h.all.v2024.1.Hs.symbols.gmt",
    "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020",
]

REACTOME_URLS = [
    "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.reactome.v2024.1.Hs.symbols.gmt",
    "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022",
]

# Curated drug-resistance / DDR / efflux / targeted-therapy pathways supplementing Hallmark 50
CURATED_REACTOME_KEYWORDS = [
    "HOMOLOGOUS_DNA_PAIRING",
    "HDR_THROUGH_HOMOLOGOUS_RECOMBINATION",
    "BASE_EXCISION_REPAIR",
    "NUCLEOTIDE_EXCISION_REPAIR",
    "MISMATCH_REPAIR",
    "DNA_DOUBLE_STRAND_BREAK_REPAIR",
    "ABC_FAMILY_PROTEINS_MEDIATED_TRANSPORT",
    "INTRINSIC_PATHWAY_FOR_APOPTOSIS",
    "CELL_CYCLE_CHECKPOINTS",
    "SIGNALING_BY_EGFR",
    "SIGNALING_BY_ERBB2",
    "SIGNALING_BY_BRAF_AND_RAF_FUSIONS",
    "MAPK_FAMILY_SIGNALING_CASCADES",
    "PI3K_AKT_SIGNALING_IN_CANCER",
    "MTOR_SIGNALLING",
    "SIGNALING_BY_WNT",
    "SIGNALING_BY_NOTCH",
    "TRANSCRIPTIONAL_REGULATION_BY_TP53",
]

L1000_URLS = [
    "https://raw.githubusercontent.com/MaayanLab/L1000FWD/master/data/L1000_landmark_genes.txt",
    "https://maayanlab.cloud/static/hdfs/harmonizome/data/lincscmapchemical/gene_attribute_edges.txt.gz",
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_gene_info.txt.gz",
]

ONCOKB_URL = "https://www.oncokb.org/api/v1/utils/allCuratedGenes"

# Canonical Parker et al. (2009) PAM50 intrinsic breast cancer gene list
PAM50_GENES = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20", "CDC6",
    "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1",
    "FOXC1", "GPR160", "GRB7", "KIF2C", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]


def _fetch_text_with_fallback(urls: list[str], *, timeout: int = 120) -> tuple[str, str]:
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KITE-DRP-v2/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            if url.endswith(".gz"):
                import gzip

                text = gzip.decompress(raw).decode("utf-8", errors="ignore")
            else:
                text = raw.decode("utf-8", errors="ignore")
            if len(text) > 500:
                return text, url
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All URLs failed ({urls}): {last_err}")


def parse_gmt_text(text: str) -> dict[str, list[str]]:
    """Parse MSigDB/Enrichr GMT format into ``pathway_name -> [genes]``."""
    sets: dict[str, list[str]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) < 3:
            continue
        name = parts[0]
        # MSigDB has URL/description in col 2; Enrichr has empty col 2 (removed by filter above)
        start = 2 if (parts[1].startswith("http") or " " in parts[1] or parts[1] == "na") else 1
        genes = [g.split(",")[0].strip().upper() for g in parts[start:] if g.strip()]
        if len(genes) >= 5:
            sets[name] = sorted(set(genes))
    return sets


def fetch_l1000_landmarks() -> tuple[list[str], str]:
    """Retrieve the 978 LINCS L1000 landmark HGNC gene symbols."""
    # Try GSE92742 official Broad LINCS gene info first (most authoritative)
    import gzip

    urls = [
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_gene_info.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KITE-DRP-v2/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                text = gzip.decompress(resp.read()).decode("utf-8", errors="ignore")
            lines = text.splitlines()
            header = lines[0].split("\t")
            sym_idx = header.index("pr_gene_symbol")
            lm_idx = header.index("pr_is_lm")
            genes = []
            for ln in lines[1:]:
                cols = ln.split("\t")
                if len(cols) > max(sym_idx, lm_idx) and cols[lm_idx].strip() == "1":
                    genes.append(cols[sym_idx].strip().upper())
            if len(genes) >= 900:
                return sorted(set(genes)), url
        except Exception:
            continue
    raise RuntimeError("Failed to download LINCS L1000 landmark gene list from NCBI GEO")


def fetch_oncokb_genes() -> tuple[list[str], str]:
    """Fetch public OncoKB curated cancer gene list."""
    req = urllib.request.Request(
        ONCOKB_URL, headers={"User-Agent": "KITE-DRP-v2/1.0", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    genes = sorted({str(it.get("hugoSymbol", "")).strip().upper() for it in items if it.get("hugoSymbol")})
    return genes, ONCOKB_URL


def build_hallmark_and_reference_panels(
    *,
    processed_dir: str | Path = "data/processed",
    raw_dir: str | Path = "data/raw/pathways_v2",
    out_dir: str | Path = "data/processed/v2",
) -> dict[str, Any]:
    """Download & build Hallmark 50+ pathway matrix and L1000/OncoKB/PAM50 reference panels."""
    pdir = Path(processed_dir)
    rdir = Path(raw_dir)
    out = Path(out_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    ti = np.load(pdir / "teacher_inputs.npz", allow_pickle=True)
    ge_genes = [str(g) for g in ti["ge_genes"]]
    gene_to_idx = {g.upper(): i for i, g in enumerate(ge_genes)}

    pm = np.load(pdir / "student_inputs" / "panel_mutations_A.npz", allow_pickle=True)
    panel_462 = [str(g) for g in pm["col_ids"]]

    # 1. Hallmark 50
    hallmark_cache = rdir / "hallmark.gmt"
    if hallmark_cache.is_file():
        h_text = hallmark_cache.read_text(encoding="utf-8")
        h_src = "local_cache"
    else:
        h_text, h_src = _fetch_text_with_fallback(HALLMARK_URLS)
        hallmark_cache.write_text(h_text, encoding="utf-8")
    hallmark_sets = parse_gmt_text(h_text)

    # 2. Curated DDR / resistance Reactome pathways
    reactome_cache = rdir / "reactome.gmt"
    if reactome_cache.is_file():
        r_text = reactome_cache.read_text(encoding="utf-8")
        r_src = "local_cache"
    else:
        r_text, r_src = _fetch_text_with_fallback(REACTOME_URLS)
        reactome_cache.write_text(r_text, encoding="utf-8")
    all_reactome = parse_gmt_text(r_text)

    selected_reactome: dict[str, list[str]] = {}
    for kw in CURATED_REACTOME_KEYWORDS:
        kw_norm = kw.replace("_", " ")
        matches = [
            (name, genes)
            for name, genes in all_reactome.items()
            if kw in name.upper().replace(" ", "_") or kw_norm in name.upper().replace("_", " ")
        ]
        if matches:
            # Choose the most canonical (shortest name) match with >= 10 genes
            matches_valid = [m for m in matches if len(m[1]) >= 10] or matches
            matches_valid.sort(key=lambda x: len(x[0]))
            best_name, best_genes = matches_valid[0]
            clean_key = f"RESIST_{kw}"
            selected_reactome[clean_key] = best_genes

    pathway_names: list[str] = []
    pathway_sources: list[str] = []
    pathway_gene_counts: list[int] = []
    weight_rows: list[np.ndarray] = []

    def _add_pathway(name: str, src: str, genes: list[str]) -> None:
        idxs = [gene_to_idx[g] for g in genes if g in gene_to_idx]
        if len(idxs) < 5:
            return
        w = np.zeros(len(ge_genes), dtype=np.float32)
        w[idxs] = 1.0 / float(len(idxs))
        pathway_names.append(name)
        pathway_sources.append(src)
        pathway_gene_counts.append(len(idxs))
        weight_rows.append(w)

    for pname in sorted(hallmark_sets.keys()):
        _add_pathway(pname, "MSigDB_Hallmark", hallmark_sets[pname])
    for pname in sorted(selected_reactome.keys()):
        _add_pathway(pname, "Curated_Resistance_Reactome", selected_reactome[pname])

    weights = np.vstack(weight_rows).astype(np.float32)
    pw_path = out / "hallmark_pathways.npz"
    np.savez_compressed(
        pw_path,
        weights=weights,
        pathway_names=np.asarray(pathway_names, dtype=str),
        pathway_sources=np.asarray(pathway_sources, dtype=str),
        n_genes_covered=np.asarray(pathway_gene_counts, dtype=np.int32),
        genes=np.asarray(ge_genes, dtype=str),
    )

    # 3. Reference Gene Panels (L1000, OncoKB, PAM50, MSK-IMPACT 462)
    l1000_raw, l1000_src = fetch_l1000_landmarks()
    l1000_mapped = sorted([g for g in l1000_raw if g in gene_to_idx])

    try:
        oncokb_raw, oncokb_src = fetch_oncokb_genes()
    except Exception:
        oncokb_raw, oncokb_src = [], "unavailable"
    oncokb_mapped = sorted([g for g in oncokb_raw if g in gene_to_idx])
    pam50_mapped = sorted([g for g in PAM50_GENES if g in gene_to_idx])
    panel_462_ge = sorted([g for g in panel_462 if g.upper() in gene_to_idx])

    panels_payload = {
        "schema_version": "v2.0",
        "sources": {
            "hallmark": h_src,
            "reactome": r_src,
            "l1000": l1000_src,
            "oncokb": oncokb_src,
        },
        "l1000": {
            "n_raw": len(l1000_raw),
            "n_in_ge": len(l1000_mapped),
            "genes": l1000_mapped,
        },
        "oncokb": {
            "n_raw": len(oncokb_raw),
            "n_in_ge": len(oncokb_mapped),
            "genes": oncokb_mapped,
        },
        "pam50": {
            "n_raw": len(PAM50_GENES),
            "n_in_ge": len(pam50_mapped),
            "genes": pam50_mapped,
        },
        "msk_impact_panel_462": {
            "n_raw": len(panel_462),
            "n_in_ge": len(panel_462_ge),
            "genes": panel_462_ge,
        },
    }
    panels_path = out / "reference_gene_panels.json"
    panels_path.write_text(json.dumps(panels_payload, indent=2), encoding="utf-8")

    summary = {
        "hallmark_pathways_path": str(pw_path.as_posix()),
        "hallmark_pathways_sha256": sha256_file(pw_path),
        "reference_panels_path": str(panels_path.as_posix()),
        "reference_panels_sha256": sha256_file(panels_path),
        "n_total_pathways": int(len(pathway_names)),
        "n_hallmark": int(sum(s == "MSigDB_Hallmark" for s in pathway_sources)),
        "n_curated_resistance": int(sum(s == "Curated_Resistance_Reactome" for s in pathway_sources)),
        "median_genes_per_pathway": float(np.median(pathway_gene_counts)),
        "l1000_in_ge": len(l1000_mapped),
        "oncokb_in_ge": len(oncokb_mapped),
        "pam50_in_ge": len(pam50_mapped),
    }
    (out / "hallmark_pathways_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def compute_pathway_scores(
    ge_z: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute fold-safe pathway activity scores from standardized expression ``(N, G)``."""
    return (ge_z @ weights.T).astype(np.float32)
