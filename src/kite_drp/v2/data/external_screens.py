"""Cross-screen alignment (CTRPv2 & PRISM) with common-concentration-window 1 - AUC
and strict transitive-closure external holdout locking.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kite_drp.v2.contracts import assert_disjoint_sets, sha256_file, sha256_strings
from kite_drp.v2.data.labels import (
    build_source_group_closure,
    normalize_cell_name,
    normalize_drug_name,
)

try:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except Exception:  # pragma: no cover
    Chem = None  # type: ignore
    RDKIT_AVAILABLE = False


def smiles_to_inchikey(smiles: object) -> str | None:
    if not RDKIT_AVAILABLE or not isinstance(smiles, str) or not smiles.strip():
        return None
    first = re.split(r"[,;]", smiles)[0].strip()
    mol = Chem.MolFromSmiles(first)
    if mol is None:
        return None
    return str(Chem.MolToInchiKey(mol))


def compute_common_window_1_minus_auc(
    concs_umol: np.ndarray,
    viability: np.ndarray,
    win_min: float,
    win_max: float,
    *,
    min_log10_span: float = 0.25,
) -> tuple[float, int, float]:
    """Integrate clipped viability over the shared log10 concentration window.

    Returns ``(one_minus_auc, n_points_in_or_bracketing, shared_log10_span)``.
    If the shared window has insufficient span or does not overlap the screen's
    tested concentration range, returns ``(nan, 0, 0.0)``.
    """
    c = np.asarray(concs_umol, dtype=np.float64)
    v = np.asarray(viability, dtype=np.float64)
    mask = np.isfinite(c) & np.isfinite(v) & (c > 0.0)
    if mask.sum() < 2:
        return float("nan"), 0, 0.0
    c = c[mask]
    v = np.clip(v[mask], 0.0, 1.0)

    # Collapse duplicate concentrations by median viability
    order = np.argsort(c)
    c, v = c[order], v[order]
    uniq_c, inv = np.unique(c, return_inverse=True)
    if uniq_c.size < 2:
        return float("nan"), 0, 0.0
    if uniq_c.size != c.size:
        uniq_v = np.array([float(np.median(v[inv == i])) for i in range(uniq_c.size)], dtype=np.float64)
        c, v = uniq_c, uniq_v

    lo = max(float(win_min), float(c[0]))
    hi = min(float(win_max), float(c[-1]))
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        return float("nan"), 0, 0.0
    log_c = np.log10(c)
    log_lo = float(np.log10(lo))
    log_hi = float(np.log10(hi))
    span = log_hi - log_lo
    if span < min_log10_span:
        return float("nan"), 0, float(span)

    inside = (log_c > log_lo + 1e-9) & (log_c < log_hi - 1e-9)
    n_inside = int(inside.sum())
    # Require at least 2 interior/boundary-spanning measurements
    v_lo = float(np.interp(log_lo, log_c, v))
    v_hi = float(np.interp(log_hi, log_c, v))
    x_grid = np.concatenate([[log_lo], log_c[inside], [log_hi]])
    y_grid = np.concatenate([[v_lo], v[inside], [v_hi]])
    n_pts = int(n_inside + 2)
    auc_norm = float(np.trapezoid(y_grid, x_grid) / span)
    auc_norm = float(np.clip(auc_norm, 0.0, 1.0))
    return float(1.0 - auc_norm), n_pts, float(span)


def _build_unique_name_index(meta_df: pd.DataFrame) -> tuple[dict[str, str], set[str]]:
    buckets: dict[str, set[str]] = {}
    for row in meta_df.itertuples(index=False):
        mid = str(row.cell_line_uid)
        for val in (row.cell_line_name, row.stripped_name, row.ccle_name):
            key = normalize_cell_name(val)
            if key:
                buckets.setdefault(key, set()).add(mid)
    unique = {k: next(iter(v)) for k, v in buckets.items() if len(v) == 1}
    ambiguous = {k for k, v in buckets.items() if len(v) > 1}
    return unique, ambiguous


def _build_gdsc2_compound_maps(
    compounds: pd.DataFrame,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    ik_full: dict[str, str] = {}
    ik_conn: dict[str, str] = {}
    name_map: dict[str, str] = {}
    for row in compounds.itertuples(index=False):
        uid = str(row.compound_uid)
        ik = getattr(row, "inchikey", None)
        if isinstance(ik, str) and len(ik) >= 14:
            ik_full[ik] = uid
            ik_conn.setdefault(ik[:14], uid)
        names = [getattr(row, "drug_name", None)]
        gdsc_names = getattr(row, "gdsc_names", None)
        if isinstance(gdsc_names, (list, tuple, np.ndarray)):
            names.extend(list(gdsc_names))
        for nm in names:
            kn = normalize_drug_name(nm)
            if kn:
                name_map.setdefault(kn, uid)
    return ik_full, ik_conn, name_map


def _map_compound(
    smiles: object,
    name: object,
    ik_full: dict[str, str],
    ik_conn: dict[str, str],
    name_map: dict[str, str],
) -> tuple[str | None, str]:
    ik = smiles_to_inchikey(smiles)
    if ik is not None:
        if ik in ik_full:
            return ik_full[ik], "inchikey_exact"
        if ik[:14] in ik_conn:
            return ik_conn[ik[:14]], "inchikey_connectivity"
    kn = normalize_drug_name(name)
    if kn and kn in name_map:
        return name_map[kn], "drug_name_norm"
    return None, "unmatched"


def build_ctrpv2_aligned(
    *,
    ctrp_v20_zip: str | Path = "data/raw/ctrp/CTRPv2.0_2015_ctd2_ExpandedDataset.zip",
    compounds: pd.DataFrame,
    gdsc_conc: pd.DataFrame,
    meta_df: pd.DataFrame,
    model_to_group: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build CTRPv2 common-concentration-window 1 - AUC table aligned to GDSC2."""
    name_index, ambiguous = _build_unique_name_index(meta_df)
    ik_full, ik_conn, name_map = _build_gdsc2_compound_maps(compounds)
    conc_lookup = gdsc_conc.set_index("compound_uid")[
        ["gdsc_min_conc_umol", "gdsc_max_conc_umol"]
    ].to_dict(orient="index")

    with zipfile.ZipFile(ctrp_v20_zip) as zf:
        with zf.open("v20.meta.per_cell_line.txt") as f:
            ccl = pd.read_csv(f, sep="\t", dtype=str)
        with zf.open("v20.meta.per_experiment.txt") as f:
            exp = pd.read_csv(f, sep="\t", dtype=str)
        with zf.open("v20.meta.per_compound.txt") as f:
            cpd = pd.read_csv(f, sep="\t", dtype=str)
        with zf.open("v20.data.curves_post_qc.txt") as f:
            curves = pd.read_csv(
                f,
                sep="\t",
                usecols=["experiment_id", "master_cpd_id", "area_under_curve", "conc_pts_fit"],
                dtype={"experiment_id": str, "master_cpd_id": str},
                low_memory=False,
            )

        # Map cells
        ccl["cell_line_uid"] = ccl["ccl_name"].map(lambda x: name_index.get(normalize_cell_name(x)))
        ccl_map = ccl.dropna(subset=["cell_line_uid"]).set_index("master_ccl_id")["cell_line_uid"].to_dict()
        exp["cell_line_uid"] = exp["master_ccl_id"].map(ccl_map)
        exp_map = exp.dropna(subset=["cell_line_uid"]).set_index("experiment_id")["cell_line_uid"].to_dict()

        # Map compounds
        mapped_uids: list[str | None] = []
        mapped_methods: list[str] = []
        for row in cpd.itertuples(index=False):
            uid, method = _map_compound(
                getattr(row, "cpd_smiles", None),
                getattr(row, "cpd_name", None),
                ik_full,
                ik_conn,
                name_map,
            )
            mapped_uids.append(uid)
            mapped_methods.append(method)
        cpd["compound_uid"] = mapped_uids
        cpd["match_method"] = mapped_methods
        shared_cpd = cpd.dropna(subset=["compound_uid"]).copy()
        cpd_to_uid = shared_cpd.set_index("master_cpd_id")["compound_uid"].to_dict()
        cpd_to_method = shared_cpd.set_index("master_cpd_id")["match_method"].to_dict()
        cpd_to_name = shared_cpd.set_index("master_cpd_id")["cpd_name"].to_dict()
        shared_cpd_ids = set(cpd_to_uid.keys())

        # Compute native normalized 1 - AUC from curves_post_qc
        curves = curves[
            curves["master_cpd_id"].isin(shared_cpd_ids) & curves["experiment_id"].isin(exp_map)
        ].copy()
        curves["area_under_curve"] = pd.to_numeric(curves["area_under_curve"], errors="coerce")
        curves["conc_pts_fit"] = pd.to_numeric(curves["conc_pts_fit"], errors="coerce").clip(lower=2.0)
        # CTRPv2 integrates viability over 2-fold dilution steps => max area ~= (conc_pts_fit - 1)
        curves["raw_1_minus_auc"] = (
            1.0 - (curves["area_under_curve"] / (curves["conc_pts_fit"] - 1.0)).clip(0.0, 1.0)
        )
        raw_lookup = (
            curves.set_index(["experiment_id", "master_cpd_id"])["raw_1_minus_auc"].to_dict()
        )

        # Stream per_cpd_post_qc in chunks and retain only shared compounds + mapped experiments
        dose_chunks: list[pd.DataFrame] = []
        with zf.open("v20.data.per_cpd_post_qc.txt") as f:
            reader = pd.read_csv(
                f,
                sep="\t",
                usecols=["experiment_id", "master_cpd_id", "cpd_conc_umol", "cpd_pred_pv", "cpd_avg_pv"],
                dtype={"experiment_id": str, "master_cpd_id": str},
                chunksize=500_000,
                low_memory=False,
            )
            for chunk in reader:
                sub = chunk[
                    chunk["master_cpd_id"].isin(shared_cpd_ids)
                    & chunk["experiment_id"].isin(exp_map)
                ]
                if len(sub):
                    dose_chunks.append(sub.copy())

    dose_df = pd.concat(dose_chunks, ignore_index=True) if dose_chunks else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    if len(dose_df):
        dose_df["cpd_conc_umol"] = pd.to_numeric(dose_df["cpd_conc_umol"], errors="coerce")
        # Prefer curve-fitted predicted percent viability (denoised); fallback to avg observed pv
        pv = pd.to_numeric(dose_df["cpd_pred_pv"], errors="coerce")
        pv_obs = pd.to_numeric(dose_df["cpd_avg_pv"], errors="coerce")
        dose_df["viability"] = pv.fillna(pv_obs)

        for (eid, mcid), grp in dose_df.groupby(["experiment_id", "master_cpd_id"], sort=False):
            uid = cpd_to_uid[mcid]
            cid = exp_map[eid]
            w = conc_lookup.get(uid)
            if w is not None:
                cw_val, n_pts, span = compute_common_window_1_minus_auc(
                    grp["cpd_conc_umol"].to_numpy(dtype=np.float64),
                    grp["viability"].to_numpy(dtype=np.float64),
                    float(w["gdsc_min_conc_umol"]),
                    float(w["gdsc_max_conc_umol"]),
                )
            else:
                cw_val, n_pts, span = float("nan"), 0, 0.0
            raw_val = float(raw_lookup.get((eid, mcid), np.nan))
            rows.append(
                {
                    "cell_line_uid": cid,
                    "canonical_source_group": model_to_group.get(cid, cid),
                    "compound_uid": uid,
                    "external_drug_name": cpd_to_name.get(mcid, ""),
                    "match_method": cpd_to_method.get(mcid, ""),
                    "common_window_1_minus_auc": cw_val,
                    "raw_1_minus_auc": raw_val,
                    "window_valid": bool(np.isfinite(cw_val)),
                    "n_window_pts": int(n_pts),
                    "shared_log10_span": float(span),
                }
            )

    raw_frame = pd.DataFrame(rows)
    if len(raw_frame) == 0:
        return raw_frame, {"n_rows": 0}

    # Aggregate multiple replicate experiments per (cell_line_uid, compound_uid)
    agg = (
        raw_frame.groupby(["cell_line_uid", "compound_uid"], sort=True)
        .agg(
            canonical_source_group=("canonical_source_group", "first"),
            external_drug_name=("external_drug_name", "first"),
            match_method=("match_method", "first"),
            common_window_1_minus_auc=("common_window_1_minus_auc", "mean"),
            raw_1_minus_auc=("raw_1_minus_auc", "mean"),
            window_valid=("window_valid", "any"),
            n_window_pts=("n_window_pts", "max"),
            shared_log10_span=("shared_log10_span", "mean"),
            n_replicates=("raw_1_minus_auc", "size"),
        )
        .reset_index()
    )
    agg["screen"] = "CTRPv2"
    info = {
        "n_pairs": int(len(agg)),
        "n_window_valid_pairs": int(agg["window_valid"].sum()),
        "n_cells": int(agg["cell_line_uid"].nunique()),
        "n_drugs": int(agg["compound_uid"].nunique()),
        "n_window_valid_drugs": int(agg.loc[agg["window_valid"], "compound_uid"].nunique()),
        "match_methods": agg.drop_duplicates("compound_uid")["match_method"].value_counts().to_dict(),
        "ambiguous_cell_names_excluded": len(ambiguous),
    }
    return agg, info


def build_prism_aligned(
    *,
    prism_dir: str | Path = "data/raw/prism",
    compounds: pd.DataFrame,
    gdsc_conc: pd.DataFrame,
    meta_df: pd.DataFrame,
    model_to_group: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build PRISM Secondary common-concentration-window 1 - AUC table aligned to GDSC2."""
    root = Path(prism_dir)
    valid_models = set(meta_df["cell_line_uid"].astype(str))
    ik_full, ik_conn, name_map = _build_gdsc2_compound_maps(compounds)
    conc_lookup = gdsc_conc.set_index("compound_uid")[
        ["gdsc_min_conc_umol", "gdsc_max_conc_umol"]
    ].to_dict(orient="index")

    treat = pd.read_csv(
        root / "secondary-screen-replicate-collapsed-treatment-info.csv",
        usecols=["column_name", "broad_id", "dose", "screen_id", "name", "smiles"],
        dtype=str,
        low_memory=False,
    )
    uniq_broad = treat[["broad_id", "name", "smiles"]].drop_duplicates("broad_id").copy()
    uids: list[str | None] = []
    methods: list[str] = []
    for row in uniq_broad.itertuples(index=False):
        uid, method = _map_compound(row.smiles, row.name, ik_full, ik_conn, name_map)
        uids.append(uid)
        methods.append(method)
    uniq_broad["compound_uid"] = uids
    uniq_broad["match_method"] = methods
    shared_broad = uniq_broad.dropna(subset=["compound_uid"]).copy()
    broad_to_uid = shared_broad.set_index("broad_id")["compound_uid"].to_dict()
    broad_to_method = shared_broad.set_index("broad_id")["match_method"].to_dict()
    broad_to_name = shared_broad.set_index("broad_id")["name"].to_dict()

    # Load native PRISM curve-fitted AUC for shared compounds
    curve = pd.read_csv(
        root / "secondary-screen-dose-response-curve-parameters.csv",
        usecols=["broad_id", "depmap_id", "auc", "passed_str_profiling"],
        low_memory=False,
    )
    curve = curve[curve["broad_id"].isin(broad_to_uid)].copy()
    curve["depmap_id"] = curve["depmap_id"].astype(str)
    curve = curve[curve["depmap_id"].isin(valid_models)].copy()
    if "passed_str_profiling" in curve.columns:
        curve = curve[curve["passed_str_profiling"].astype(str).str.lower() != "false"].copy()
    curve["compound_uid"] = curve["broad_id"].map(broad_to_uid)
    curve["raw_1_minus_auc"] = 1.0 - pd.to_numeric(curve["auc"], errors="coerce").clip(0.0, 1.0)
    raw_df = (
        curve.groupby(["depmap_id", "compound_uid"], sort=True)["raw_1_minus_auc"]
        .mean()
        .reset_index()
        .rename(columns={"depmap_id": "cell_line_uid"})
    )

    # Read ONLY columns belonging to shared compounds from the collapsed LFC matrix
    treat_shared = treat[treat["broad_id"].isin(broad_to_uid)].copy()
    treat_shared["dose"] = pd.to_numeric(treat_shared["dose"], errors="coerce")
    treat_shared = treat_shared.dropna(subset=["column_name", "dose"])
    treat_shared["compound_uid"] = treat_shared["broad_id"].map(broad_to_uid)

    lfc_path = root / "secondary-screen-replicate-collapsed-logfold-change.csv"
    header = pd.read_csv(lfc_path, nrows=0)
    id_col = header.columns[0]
    header_set = set(header.columns)
    treat_shared = treat_shared[treat_shared["column_name"].isin(header_set)].copy()
    usecols = [id_col] + sorted(treat_shared["column_name"].unique().tolist())

    lfc_wide = pd.read_csv(lfc_path, usecols=usecols, low_memory=False)
    lfc_wide = lfc_wide.rename(columns={id_col: "cell_line_uid"})
    lfc_wide["cell_line_uid"] = lfc_wide["cell_line_uid"].astype(str)
    lfc_wide = lfc_wide[lfc_wide["cell_line_uid"].isin(valid_models)].reset_index(drop=True)

    # Group columns by compound_uid and compute common-window 1 - AUC per cell
    uid_to_cols: dict[str, list[tuple[str, float]]] = {}
    uid_to_meta: dict[str, tuple[str, str]] = {}
    for row in treat_shared.itertuples(index=False):
        uid = str(row.compound_uid)
        uid_to_cols.setdefault(uid, []).append((str(row.column_name), float(row.dose)))
        uid_to_meta.setdefault(
            uid, (broad_to_name.get(str(row.broad_id), ""), broad_to_method.get(str(row.broad_id), ""))
        )

    cell_ids = lfc_wide["cell_line_uid"].to_numpy(dtype=str)
    cw_rows: list[dict[str, Any]] = []
    for uid, col_doses in sorted(uid_to_cols.items()):
        w = conc_lookup.get(uid)
        if w is None:
            continue
        col_names = [cd[0] for cd in col_doses]
        doses = np.asarray([cd[1] for cd in col_doses], dtype=np.float64)
        mat = lfc_wide[col_names].to_numpy(dtype=np.float64)
        # Convert log2 fold-change to clipped viability in [0, 1]
        viab_mat = np.clip(np.power(2.0, np.clip(mat, -20.0, 5.0)), 0.0, 1.0)
        ext_name, method = uid_to_meta[uid]
        w_min, w_max = float(w["gdsc_min_conc_umol"]), float(w["gdsc_max_conc_umol"])
        for i in range(len(cell_ids)):
            v_row = viab_mat[i]
            if np.isfinite(v_row).sum() < 2:
                continue
            cw_val, n_pts, span = compute_common_window_1_minus_auc(doses, v_row, w_min, w_max)
            cw_rows.append(
                {
                    "cell_line_uid": str(cell_ids[i]),
                    "compound_uid": uid,
                    "external_drug_name": ext_name,
                    "match_method": method,
                    "common_window_1_minus_auc": cw_val,
                    "window_valid": bool(np.isfinite(cw_val)),
                    "n_window_pts": int(n_pts),
                    "shared_log10_span": float(span),
                }
            )

    cw_df = pd.DataFrame(cw_rows)
    merged = raw_df.merge(cw_df, on=["cell_line_uid", "compound_uid"], how="outer")
    merged["canonical_source_group"] = merged["cell_line_uid"].map(
        lambda c: model_to_group.get(str(c), str(c))
    )
    merged["window_valid"] = merged["window_valid"].fillna(False).astype(bool)
    merged["n_window_pts"] = merged["n_window_pts"].fillna(0).astype(int)
    merged["screen"] = "PRISM"

    # Fill metadata for rows present only in raw_df
    uid_name_fallback = {
        uid: broad_to_name.get(bid, "") for bid, uid in broad_to_uid.items()
    }
    uid_method_fallback = {
        uid: broad_to_method.get(bid, "") for bid, uid in broad_to_uid.items()
    }
    merged["external_drug_name"] = merged["external_drug_name"].fillna(
        merged["compound_uid"].map(uid_name_fallback)
    )
    merged["match_method"] = merged["match_method"].fillna(
        merged["compound_uid"].map(uid_method_fallback)
    )
    merged = merged.sort_values(["cell_line_uid", "compound_uid"]).reset_index(drop=True)

    info = {
        "n_pairs": int(len(merged)),
        "n_window_valid_pairs": int(merged["window_valid"].sum()),
        "n_cells": int(merged["cell_line_uid"].nunique()),
        "n_drugs": int(merged["compound_uid"].nunique()),
        "n_window_valid_drugs": int(merged.loc[merged["window_valid"], "compound_uid"].nunique()),
        "match_methods": merged.drop_duplicates("compound_uid")["match_method"].value_counts().to_dict(),
    }
    return merged, info


def build_and_lock_external_screens(
    *,
    processed_dir: str | Path = "data/processed",
    model_csv: str | Path = "data/raw/depmap/Model_24Q4.csv",
    sanger_dir: str | Path = "data/raw/ranking_sources",
    ctrp_v20_zip: str | Path = "data/raw/ctrp/CTRPv2.0_2015_ctd2_ExpandedDataset.zip",
    prism_dir: str | Path = "data/raw/prism",
    out_dir: str | Path = "data/processed/v2",
) -> dict[str, Any]:
    """Build CTRPv2 & PRISM common-window tables and lock strictly disjoint external holdout."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdir = Path(processed_dir)

    gdsc_master = pd.read_parquet(out / "gdsc2_master.parquet")
    gdsc_conc = pd.read_parquet(out / "gdsc2_drug_conc_windows.parquet")
    compounds = pd.read_parquet(pdir / "compounds.parquet")
    model_to_group, meta_df, _ = build_source_group_closure(
        model_csv=model_csv,
        sanger_dir=sanger_dir,
        teacher_pairs_path=pdir / "teacher_pairs.parquet",
    )

    gdsc_cells = set(gdsc_master["cell_line_uid"].astype(str).unique())
    gdsc_groups = set(gdsc_master["canonical_source_group"].astype(str).unique())
    # Also exclude ALL GDSC2 cells (even non-M716) from external_holdout for maximum purity
    all_gdsc_raw = pd.read_parquet(pdir / "teacher_pairs.parquet", columns=["cell_line_uid"])
    all_gdsc_cells = set(all_gdsc_raw["cell_line_uid"].astype(str).unique())
    all_gdsc_groups = {model_to_group.get(c, c) for c in all_gdsc_cells} | gdsc_groups

    ctrp_df, ctrp_info = build_ctrpv2_aligned(
        ctrp_v20_zip=ctrp_v20_zip,
        compounds=compounds,
        gdsc_conc=gdsc_conc,
        meta_df=meta_df,
        model_to_group=model_to_group,
    )
    prism_df, prism_info = build_prism_aligned(
        prism_dir=prism_dir,
        compounds=compounds,
        gdsc_conc=gdsc_conc,
        meta_df=meta_df,
        model_to_group=model_to_group,
    )

    def _split_and_save(df: pd.DataFrame, prefix: str) -> dict[str, Any]:
        in_m716_group = df["canonical_source_group"].isin(gdsc_groups)
        in_any_gdsc_group = df["canonical_source_group"].isin(all_gdsc_groups)
        aug = df.loc[in_m716_group].copy().reset_index(drop=True)
        ext = df.loc[~in_any_gdsc_group].copy().reset_index(drop=True)

        assert_disjoint_sets(
            "all_gdsc2_cells", all_gdsc_cells, f"{prefix}_external_cells", ext["cell_line_uid"].unique()
        )
        assert_disjoint_sets(
            "all_gdsc2_source_groups",
            all_gdsc_groups,
            f"{prefix}_external_source_groups",
            ext["canonical_source_group"].unique(),
        )

        aug_p = out / f"{prefix}_train_augment.parquet"
        ext_p = out / f"{prefix}_external_holdout.parquet"
        aug.to_parquet(aug_p, index=False)
        ext.to_parquet(ext_p, index=False)
        return {
            "train_augment": {
                "path": str(aug_p.as_posix()),
                "sha256": sha256_file(aug_p),
                "n_pairs": int(len(aug)),
                "n_window_valid_pairs": int(aug["window_valid"].sum()),
                "n_cells": int(aug["cell_line_uid"].nunique()),
                "n_drugs": int(aug["compound_uid"].nunique()),
            },
            "external_holdout": {
                "path": str(ext_p.as_posix()),
                "sha256": sha256_file(ext_p),
                "n_pairs": int(len(ext)),
                "n_window_valid_pairs": int(ext["window_valid"].sum()),
                "n_cells": int(ext["cell_line_uid"].nunique()),
                "n_source_groups": int(ext["canonical_source_group"].nunique()),
                "n_drugs": int(ext["compound_uid"].nunique()),
                "n_window_valid_drugs": int(ext.loc[ext["window_valid"], "compound_uid"].nunique()),
                "cell_ids": sorted(ext["cell_line_uid"].astype(str).unique().tolist()),
                "source_groups": sorted(ext["canonical_source_group"].astype(str).unique().tolist()),
            },
        }

    ctrp_split = _split_and_save(ctrp_df, "ctrpv2")
    prism_split = _split_and_save(prism_df, "prism")

    holdout_cells = sorted(
        set(ctrp_split["external_holdout"]["cell_ids"])
        | set(prism_split["external_holdout"]["cell_ids"])
    )
    holdout_groups = sorted(
        set(ctrp_split["external_holdout"]["source_groups"])
        | set(prism_split["external_holdout"]["source_groups"])
    )
    assert_disjoint_sets("gdsc2_cells", gdsc_cells, "all_external_holdout_cells", holdout_cells)
    assert_disjoint_sets(
        "gdsc2_source_groups", gdsc_groups, "all_external_holdout_groups", holdout_groups
    )

    lock_payload = {
        "schema_version": "v2.0",
        "policy": "STRICT_EXTERNAL_HOLDOUT_DO_NOT_USE_IN_TRAINING_OR_TUNING",
        "gdsc2_n_cells": len(gdsc_cells),
        "gdsc2_n_source_groups": len(gdsc_groups),
        "gdsc2_source_groups_hash": sha256_strings(gdsc_groups),
        "n_holdout_cells_union": len(holdout_cells),
        "n_holdout_source_groups_union": len(holdout_groups),
        "holdout_cells_hash": sha256_strings(holdout_cells),
        "holdout_source_groups_hash": sha256_strings(holdout_groups),
        "holdout_cell_ids": holdout_cells,
        "holdout_source_groups": holdout_groups,
        "ctrpv2_summary": ctrp_info,
        "prism_summary": prism_info,
        "ctrpv2": {
            "train_augment": ctrp_split["train_augment"],
            "external_holdout": {
                k: v for k, v in ctrp_split["external_holdout"].items() if k not in {"cell_ids", "source_groups"}
            },
        },
        "prism": {
            "train_augment": prism_split["train_augment"],
            "external_holdout": {
                k: v for k, v in prism_split["external_holdout"].items() if k not in {"cell_ids", "source_groups"}
            },
        },
    }
    lock_path = out / "external_holdout_lock.json"
    lock_path.write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return lock_payload
