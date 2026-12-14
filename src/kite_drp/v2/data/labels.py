"""GDSC2 v2 master labels (1 - AUC), concentration windows, and transitive-closure cell deduplication."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kite_drp.v2.contracts import assert_disjoint_sets, sha256_file, sha256_strings


def normalize_cell_name(name: object) -> str:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    text = str(name).strip().upper()
    return re.sub(r"[^A-Z0-9]", "", text)


def normalize_drug_name(name: object) -> str:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    text = str(name).strip().lower()
    return re.sub(r"[^a-z0-9]", "", text)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def _clean_id(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if s.lower() in {"", "nan", "none", "na", "null", "unknown"}:
        return ""
    return s


def build_source_group_closure(
    model_csv: str | Path = "data/raw/depmap/Model_24Q4.csv",
    sanger_dir: str | Path = "data/raw/ranking_sources",
    teacher_pairs_path: str | Path = "data/processed/teacher_pairs.parquet",
) -> tuple[dict[str, str], pd.DataFrame, dict[str, Any]]:
    """Build transitive-closure cell source groups across DepMap 24Q4, Sanger Passports, and GDSC2.

    Two cell models are placed in the same canonical source group whenever they share:
      - DepMap PatientID
      - RRID (Cellosaurus accession)
      - Sanger Model ID / COSMIC ID
      - Existing GDSC2 source_group
    """
    model_df = pd.read_csv(model_csv, low_memory=False)
    uf = _UnionFind()

    # Track secondary keys -> first ModelID seen
    key_owners: dict[str, str] = {}

    def _link(model_id: str, namespace: str, raw_val: object) -> None:
        cleaned = _clean_id(raw_val)
        if not cleaned:
            return
        key = f"{namespace}:{cleaned.upper()}"
        if key in key_owners:
            uf.union(model_id, key_owners[key])
        else:
            key_owners[key] = model_id

    all_models: set[str] = set()
    for row in model_df.itertuples(index=False):
        mid = _clean_id(getattr(row, "ModelID", None))
        if not mid:
            continue
        all_models.add(mid)
        uf.find(mid)
        _link(mid, "patient", getattr(row, "PatientID", None))
        _link(mid, "rrid", getattr(row, "RRID", None))
        _link(mid, "sanger", getattr(row, "SangerModelID", None))
        cosmic = getattr(row, "COSMICID", None)
        if cosmic is not None and not (isinstance(cosmic, float) and np.isnan(cosmic)):
            _link(mid, "cosmic", str(int(float(cosmic))))

    # Enrich links from Sanger Cell Model Passports JSON snapshots if present
    sanger_root = Path(sanger_dir)
    sanger_files = sorted(sanger_root.glob("sanger_models_*.json")) if sanger_root.is_dir() else []
    n_sanger_records = 0
    for sf in sanger_files:
        payload = json.loads(sf.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else payload.get("models", payload.get("data", []))
        for rec in records:
            if not isinstance(rec, dict):
                continue
            n_sanger_records += 1
            broad = _clean_id(rec.get("BROAD_ID") or rec.get("broad_id"))
            if not broad or broad not in all_models:
                continue
            _link(broad, "sanger", rec.get("model_id") or rec.get("sanger_model_id"))
            _link(broad, "sanger_patient", rec.get("patient_id"))
            _link(broad, "rrid", rec.get("rrid") or rec.get("RRID"))
            _link(broad, "cosmic", rec.get("COSMIC_ID") or rec.get("cosmic_id"))

    # Also incorporate existing GDSC2 source_group links so closure is a strict superset
    tp_path = Path(teacher_pairs_path)
    if tp_path.is_file():
        tp = pd.read_parquet(tp_path, columns=["cell_line_uid", "source_group"]).drop_duplicates()
        for row in tp.itertuples(index=False):
            cid = _clean_id(row.cell_line_uid)
            sg = _clean_id(row.source_group)
            if cid:
                all_models.add(cid)
                uf.find(cid)
                if sg:
                    _link(cid, "legacy_sg", sg)

    # Canonical group ID = deterministic smallest ModelID in each connected component
    comp_members: dict[str, list[str]] = {}
    for mid in sorted(all_models):
        comp_members.setdefault(uf.find(mid), []).append(mid)
    root_to_gid = {root: f"SG_{min(members)}" for root, members in comp_members.items()}
    model_to_group = {mid: root_to_gid[uf.find(mid)] for mid in sorted(all_models)}

    # Build clean cell metadata lookup table
    meta_rows = []
    for row in model_df.itertuples(index=False):
        mid = _clean_id(getattr(row, "ModelID", None))
        if not mid:
            continue
        meta_rows.append(
            {
                "cell_line_uid": mid,
                "canonical_source_group": model_to_group[mid],
                "patient_id": _clean_id(getattr(row, "PatientID", None)),
                "rrid": _clean_id(getattr(row, "RRID", None)),
                "cell_line_name": _clean_id(getattr(row, "CellLineName", None)),
                "stripped_name": _clean_id(getattr(row, "StrippedCellLineName", None)),
                "ccle_name": _clean_id(getattr(row, "CCLEName", None)),
                "oncotree_lineage": _clean_id(getattr(row, "OncotreeLineage", None)) or "Unknown",
                "oncotree_primary_disease": _clean_id(
                    getattr(row, "OncotreePrimaryDisease", None)
                ),
            }
        )
    meta_df = pd.DataFrame(meta_rows).drop_duplicates("cell_line_uid").reset_index(drop=True)
    summary = {
        "n_models": len(all_models),
        "n_canonical_source_groups": len(set(model_to_group.values())),
        "n_sanger_records_scanned": n_sanger_records,
        "multi_model_groups": int(sum(1 for m in comp_members.values() if len(m) > 1)),
    }
    return model_to_group, meta_df, summary


def audit_splits_zero_leakage(
    split_paths: list[str | Path],
    model_to_group: dict[str, str],
    eligible_cells: set[str],
) -> dict[str, Any]:
    """Verify every LCO/LTO split has zero cross-fold canonical source-group leakage."""
    report: dict[str, Any] = {}
    for sp_path in split_paths:
        p = Path(sp_path)
        sp = json.loads(p.read_text(encoding="utf-8"))
        fold_audits = []
        total_conflicts = 0
        for f in sp["folds"]:
            tr = [c for c in f["train"] if c in eligible_cells]
            va = [c for c in f["val"] if c in eligible_cells]
            te = [c for c in f["test"] if c in eligible_cells]
            g_tr = {model_to_group.get(c, c) for c in tr}
            g_va = {model_to_group.get(c, c) for c in va}
            g_te = {model_to_group.get(c, c) for c in te}
            tr_te = sorted(g_tr & g_te)
            tr_va = sorted(g_tr & g_va)
            va_te = sorted(g_va & g_te)
            n_conf = len(tr_te) + len(tr_va) + len(va_te)
            total_conflicts += n_conf
            fold_audits.append(
                {
                    "fold": int(f["fold"]),
                    "n_train": len(tr),
                    "n_val": len(va),
                    "n_test": len(te),
                    "tr_te_group_conflicts": tr_te,
                    "tr_va_group_conflicts": tr_va,
                    "va_te_group_conflicts": va_te,
                }
            )
        report[p.name] = {
            "protocol": sp.get("protocol"),
            "seed": sp.get("seed"),
            "n_folds": len(sp["folds"]),
            "total_group_conflicts": total_conflicts,
            "passed": total_conflicts == 0,
            "sha256": sha256_file(p),
            "folds": fold_audits,
        }
    return report


def extract_gdsc2_drug_conc_windows(
    gdsc2_fitted_csv: str | Path = "data/raw/ranking_sources/GDSC2_fitted_dose_response_27Oct23_cancerrxgene.csv",
    compounds_parquet: str | Path = "data/processed/compounds.parquet",
) -> pd.DataFrame:
    """Compute per-compound [MIN_CONC, MAX_CONC] (uM) tested in GDSC2."""
    compounds = pd.read_parquet(compounds_parquet)
    drug_id_to_uid: dict[str, str] = {}
    for row in compounds.itertuples(index=False):
        for did in row.drug_ids:
            drug_id_to_uid[str(did)] = str(row.compound_uid)

    raw = pd.read_csv(
        gdsc2_fitted_csv,
        usecols=["DRUG_ID", "MIN_CONC", "MAX_CONC", "AUC", "LN_IC50"],
        low_memory=False,
    )
    raw["DRUG_ID"] = raw["DRUG_ID"].astype(str).str.strip()
    raw["compound_uid"] = raw["DRUG_ID"].map(drug_id_to_uid)
    raw = raw.dropna(subset=["compound_uid"]).copy()
    raw["MIN_CONC"] = pd.to_numeric(raw["MIN_CONC"], errors="coerce")
    raw["MAX_CONC"] = pd.to_numeric(raw["MAX_CONC"], errors="coerce")
    raw = raw[(raw["MIN_CONC"] > 0) & (raw["MAX_CONC"] > raw["MIN_CONC"])].copy()

    # Use median min/max concentration across curves as the canonical screen window per compound
    agg = (
        raw.groupby("compound_uid", sort=True)
        .agg(
            gdsc_min_conc_umol=("MIN_CONC", "median"),
            gdsc_max_conc_umol=("MAX_CONC", "median"),
            gdsc_n_curves=("AUC", "size"),
        )
        .reset_index()
    )
    return agg


def build_gdsc2_master_labels(
    *,
    processed_dir: str | Path = "data/processed",
    model_csv: str | Path = "data/raw/depmap/Model_24Q4.csv",
    sanger_dir: str | Path = "data/raw/ranking_sources",
    gdsc2_fitted_csv: str | Path = "data/raw/ranking_sources/GDSC2_fitted_dose_response_27Oct23_cancerrxgene.csv",
    out_dir: str | Path = "data/processed/v2",
) -> dict[str, Any]:
    """Create frozen GDSC2 v2 master label table (y_auc = 1 - AUC) with closure audit."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdir = Path(processed_dir)

    model_to_group, meta_df, closure_info = build_source_group_closure(
        model_csv=model_csv,
        sanger_dir=sanger_dir,
        teacher_pairs_path=pdir / "teacher_pairs.parquet",
    )
    pairs = pd.read_parquet(pdir / "teacher_pairs.parquet")
    # Match M-716 eligible pool used across KITE-DRP v2.0 (715 cells x 286 drugs = 176,217 pairs)
    pairs = pairs[pairs["has_teacher_omics"].astype(bool) & pairs["eligible_cell_line"].astype(bool)].copy()
    pairs = pairs.dropna(subset=["auc"]).reset_index(drop=True)
    pairs["y_auc"] = (1.0 - pairs["auc"].astype(np.float64)).clip(0.0, 1.0).astype(np.float32)
    pairs["neg_ln_ic50"] = (-pairs["ln_ic50"].astype(np.float64)).astype(np.float32)
    pairs["non_extrapolated_mask"] = ~pairs["extrapolated"].astype(bool)
    pairs["canonical_source_group"] = pairs["cell_line_uid"].map(
        lambda c: model_to_group.get(str(c), str(c))
    )

    conc_df = extract_gdsc2_drug_conc_windows(gdsc2_fitted_csv, pdir / "compounds.parquet")
    pairs = pairs.merge(conc_df, on="compound_uid", how="left")

    master_path = out / "gdsc2_master.parquet"
    pairs.to_parquet(master_path, index=False)

    conc_path = out / "gdsc2_drug_conc_windows.parquet"
    conc_df.to_parquet(conc_path, index=False)

    meta_path = out / "cell_metadata_closure.parquet"
    meta_df.to_parquet(meta_path, index=False)

    eligible_cells = set(pairs["cell_line_uid"].astype(str).unique())
    split_files = [
        Path("data/splits/p1_lco_s0.json"),
        Path("data/splits/p1_lco_s1.json"),
        Path("data/splits/p1_lco_s2.json"),
        Path("data/splits/p4_lto_s0.json"),
    ]
    split_files = [p for p in split_files if p.is_file()]
    split_audit = audit_splits_zero_leakage(split_files, model_to_group, eligible_cells)

    summary = {
        "n_pairs": int(len(pairs)),
        "n_cells": int(pairs["cell_line_uid"].nunique()),
        "n_drugs": int(pairs["compound_uid"].nunique()),
        "n_canonical_source_groups": int(pairs["canonical_source_group"].nunique()),
        "y_auc_mean": float(pairs["y_auc"].mean()),
        "y_auc_std": float(pairs["y_auc"].std()),
        "extrapolated_ic50_fraction": float(pairs["extrapolated"].mean()),
        "drugs_with_conc_window": int(pairs["gdsc_min_conc_umol"].notna().groupby(pairs["compound_uid"]).any().sum()),
        "closure_info": closure_info,
        "split_audit": split_audit,
        "cell_ids_hash": sha256_strings(eligible_cells),
        "source_groups_hash": sha256_strings(pairs["canonical_source_group"].unique()),
        "master_sha256": sha256_file(master_path),
    }
    (out / "gdsc2_master_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
