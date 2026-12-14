"""Clinical low-cost student input builder and M-716 LCO dataset loader for v2.0.

Strictly replaces the old pseudo-low-cost Route A (18,396-gene pathways) with true
clinical assay tiers:
  - S0 (DNA-Only): 462-gene clinical panel MU + 462-gene focal CNA + TMB + OncoTree lineage
  - S1-K (DNA + K Sentinel RNA): S0 + K genes selected strictly inside each training fold
  - Full-Teacher: 18,396-gene GE + 18,396-gene CNV + Panel MU + TMB + Lineage
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class V2DatasetBundle:
    """Self-contained M-716 processed dataset bundle for v2.0 experiments."""

    cell_ids: list[str]
    drug_ids: list[str]
    drug_names: dict[str, str]
    ge: np.ndarray  # (N_cells, 18396) float32
    cnv: np.ndarray  # (N_cells, 18396) float32
    panel_mu: np.ndarray  # (N_cells, 462) float32
    panel_cna: np.ndarray  # (N_cells, 462) float32
    mut_burden: np.ndarray  # (N_cells, 1) float32
    lineage_onehot: np.ndarray  # (N_cells, N_lineages) float32
    lineage_names: list[str]
    cell_lineages: list[str]
    cell_source_groups: list[str]
    ge_genes: list[str]
    panel_genes: list[str]
    drug_morgan: np.ndarray  # (N_drugs, 2048) float32
    drug_targets: np.ndarray  # (N_drugs, 18396) float32
    pairs: (
        pd.DataFrame
    )  # columns: cell_idx, drug_idx, cell_line_uid, compound_uid, y_auc, ln_ic50, extrapolated
    y_matrix: np.ndarray  # (N_cells, N_drugs) float32, NaN where unobserved
    obs_mask: np.ndarray  # (N_cells, N_drugs) bool


def load_v2_bundle(
    processed_dir: str | Path = "data/processed",
    *,
    eligible_only: bool = True,
) -> V2DatasetBundle:
    """Load processed GDSC2 M-716 multi-omics, clinical panel, drug features, and 1-AUC labels."""
    root = Path(processed_dir)
    ti = np.load(root / "teacher_inputs.npz")
    pm = np.load(root / "student_inputs" / "panel_mutations_A.npz")
    df_drug = np.load(root / "drug_features.npz")
    mb_df = pd.read_parquet(root / "student_inputs" / "mut_burden.parquet")
    pairs_raw = pd.read_parquet(root / "teacher_pairs.parquet")

    raw_cells = [str(c) for c in ti["cell_line_uid"].tolist()]
    pm_cells = [str(c) for c in pm["row_ids"].tolist()]
    if raw_cells != pm_cells:
        raise ValueError("Cell order mismatch between teacher_inputs.npz and panel_mutations_A.npz")

    eligible_mask = ti["eligible_mask"].astype(bool)
    keep_idx = np.where(eligible_mask)[0] if eligible_only else np.arange(len(raw_cells))
    cell_ids = [raw_cells[i] for i in keep_idx]
    cell_to_idx = {cid: i for i, cid in enumerate(cell_ids)}

    ge = ti["ge"][keep_idx].astype(np.float32)
    cnv = ti["cnv"][keep_idx].astype(np.float32)
    ge_genes = [str(g) for g in ti["ge_genes"].tolist()]
    cnv_genes = [str(g) for g in ti["cnv_genes"].tolist()]

    # Unpack clinical DNA panel mutations (462 genes) and slice matching focal CNA
    n_panel_genes = int(pm["matrix_shape"][1])
    panel_mu_full = np.unpackbits(pm["matrix_packed"], axis=1)[:, :n_panel_genes]
    panel_mu = panel_mu_full[keep_idx].astype(np.float32)
    panel_genes = [str(g) for g in pm["col_ids"].tolist()]

    cnv_gene_to_idx = {g: i for i, g in enumerate(cnv_genes)}
    panel_cnv_idx = [cnv_gene_to_idx[g] for g in panel_genes]
    panel_cna = cnv[:, panel_cnv_idx].astype(np.float32)

    # Mutation burden (log1p transformed for numerical stability)
    mb_map = mb_df.set_index("cell_line_uid")["mut_burden_A"].to_dict()
    mut_burden = np.asarray(
        [np.log1p(max(0.0, float(mb_map.get(cid, 0.0)))) for cid in cell_ids],
        dtype=np.float32,
    )[:, None]

    # Filter pairs to selected cells and valid AUC
    pairs = pairs_raw[pairs_raw["cell_line_uid"].isin(cell_to_idx)].copy()
    if eligible_only:
        pairs = pairs[pairs["eligible_cell_line"].astype(bool)].copy()
    pairs = pairs[pairs["auc"].notna()].copy()

    # Cell lineage and source group metadata
    cell_meta = (
        pairs[["cell_line_uid", "oncotree_lineage", "source_group"]]
        .drop_duplicates("cell_line_uid")
        .set_index("cell_line_uid")
    )
    cell_lineages = [
        str(cell_meta.loc[cid, "oncotree_lineage"]) if cid in cell_meta.index else "Unknown"
        for cid in cell_ids
    ]
    cell_source_groups = [
        str(cell_meta.loc[cid, "source_group"]) if cid in cell_meta.index else cid
        for cid in cell_ids
    ]
    lineage_names = sorted(set(cell_lineages))
    lineage_to_idx = {name: i for i, name in enumerate(lineage_names)}
    lineage_onehot = np.zeros((len(cell_ids), len(lineage_names)), dtype=np.float32)
    for i, lin in enumerate(cell_lineages):
        lineage_onehot[i, lineage_to_idx[lin]] = 1.0

    # Drug arrays
    drug_ids = [str(d) for d in df_drug["compound_uid"].tolist()]
    drug_to_idx = {did: i for i, did in enumerate(drug_ids)}
    drug_morgan = df_drug["morgan"].astype(np.float32)
    drug_targets = df_drug["targets"].astype(np.float32)

    pairs = pairs[pairs["compound_uid"].isin(drug_to_idx)].copy()
    pairs["cell_idx"] = pairs["cell_line_uid"].map(cell_to_idx).astype(np.int64)
    pairs["drug_idx"] = pairs["compound_uid"].map(drug_to_idx).astype(np.int64)
    pairs["y_auc"] = (1.0 - pairs["auc"].astype(np.float64)).astype(np.float32)
    pairs = pairs[
        [
            "cell_idx",
            "drug_idx",
            "cell_line_uid",
            "compound_uid",
            "drug_name",
            "oncotree_lineage",
            "source_group",
            "y_auc",
            "ln_ic50",
            "extrapolated",
        ]
    ].reset_index(drop=True)

    drug_names = (
        pairs[["compound_uid", "drug_name"]]
        .drop_duplicates("compound_uid")
        .set_index("compound_uid")["drug_name"]
        .to_dict()
    )

    # Dense (N_cells, N_drugs) label matrix
    y_matrix = np.full((len(cell_ids), len(drug_ids)), np.nan, dtype=np.float32)
    obs_mask = np.zeros((len(cell_ids), len(drug_ids)), dtype=bool)
    c_idx = pairs["cell_idx"].to_numpy()
    d_idx = pairs["drug_idx"].to_numpy()
    y_matrix[c_idx, d_idx] = pairs["y_auc"].to_numpy(dtype=np.float32)
    obs_mask[c_idx, d_idx] = True

    return V2DatasetBundle(
        cell_ids=cell_ids,
        drug_ids=drug_ids,
        drug_names=drug_names,
        ge=ge,
        cnv=cnv,
        panel_mu=panel_mu,
        panel_cna=panel_cna,
        mut_burden=mut_burden,
        lineage_onehot=lineage_onehot,
        lineage_names=lineage_names,
        cell_lineages=cell_lineages,
        cell_source_groups=cell_source_groups,
        ge_genes=ge_genes,
        panel_genes=panel_genes,
        drug_morgan=drug_morgan,
        drug_targets=drug_targets,
        pairs=pairs,
        y_matrix=y_matrix,
        obs_mask=obs_mask,
    )


def load_lco_fold_indices(
    bundle: V2DatasetBundle,
    split_path: str | Path = "data/splits/p1_lco_s0.json",
) -> list[dict[str, np.ndarray]]:
    """Map LCO split JSON cell IDs to bundle cell indices with strict disjointness check."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    cell_to_idx = {cid: i for i, cid in enumerate(bundle.cell_ids)}
    folds: list[dict[str, np.ndarray]] = []
    for fold_obj in split["folds"]:
        train_idx = np.asarray(
            sorted(cell_to_idx[c] for c in fold_obj["train"] if c in cell_to_idx),
            dtype=np.int64,
        )
        val_idx = np.asarray(
            sorted(cell_to_idx[c] for c in fold_obj["val"] if c in cell_to_idx),
            dtype=np.int64,
        )
        test_idx = np.asarray(
            sorted(cell_to_idx[c] for c in fold_obj["test"] if c in cell_to_idx),
            dtype=np.int64,
        )
        # Strict anti-leakage assertions on both cell IDs and source groups
        assert len(set(train_idx) & set(val_idx)) == 0
        assert len(set(train_idx) & set(test_idx)) == 0
        assert len(set(val_idx) & set(test_idx)) == 0
        tr_g = {bundle.cell_source_groups[i] for i in train_idx}
        va_g = {bundle.cell_source_groups[i] for i in val_idx}
        te_g = {bundle.cell_source_groups[i] for i in test_idx}
        assert len(tr_g & va_g) == 0, "Source group leakage between train and val"
        assert len(tr_g & te_g) == 0, "Source group leakage between train and test"
        assert len(va_g & te_g) == 0, "Source group leakage between val and test"
        folds.append(
            {
                "fold": int(fold_obj["fold"]),
                "train": train_idx,
                "val": val_idx,
                "test": test_idx,
            }
        )
    return folds


def _fit_standardize(
    x: np.ndarray, train_idx: np.ndarray, *, clip: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean/std strictly on train_idx and transform all rows."""
    arr = np.clip(x, clip[0], clip[1]) if clip is not None else x
    tr = arr[train_idx]
    mean = tr.mean(axis=0, keepdims=True).astype(np.float32)
    std = tr.std(axis=0, ddof=1, keepdims=True).astype(np.float32)
    valid = std > 1e-6
    safe_std = np.where(valid, std, 1.0)
    out = np.where(valid, (arr - mean) / safe_std, 0.0).astype(np.float32)
    return out, mean.squeeze(0), std.squeeze(0)


def select_fold_hvg(ge: np.ndarray, train_idx: np.ndarray, k: int) -> np.ndarray:
    """Select Top-K highest-variance genes strictly inside train_idx."""
    if k <= 0:
        return np.asarray([], dtype=np.int64)
    variances = ge[train_idx].var(axis=0, ddof=1)
    k_eff = min(int(k), int(ge.shape[1]))
    top_idx = np.argsort(-variances, kind="mergesort")[:k_eff]
    return np.sort(top_idx.astype(np.int64))


def fit_fold_svd(
    x_std: np.ndarray, train_idx: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit truncated SVD strictly on train_idx (zero leakage) via fast Gram trick."""
    x_tr = x_std[train_idx].astype(np.float64)
    mean = x_tr.mean(axis=0, keepdims=True)
    x_tr_c = x_tr - mean
    n_samples, n_features = x_tr_c.shape
    k_eff = min(int(n_components), n_samples - 1, n_features)
    if n_features > n_samples:
        gram = x_tr_c @ x_tr_c.T  # (n_samples, n_samples)
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(-eigvals)[:k_eff]
        s_vals = np.sqrt(np.maximum(eigvals[order], 1e-12))
        u_top = eigvecs[:, order]
        components = (u_top.T @ x_tr_c) / s_vals[:, None]  # (k_eff, n_features)
    else:
        _, _, vt = np.linalg.svd(x_tr_c, full_matrices=False)
        components = vt[:k_eff]
    proj = ((x_std.astype(np.float64) - mean) @ components.T).astype(np.float32)
    proj_std, _, _ = _fit_standardize(proj, train_idx)
    return proj_std, components.astype(np.float32)


def build_fold_features(
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    *,
    rna_k_list: tuple[int, ...] = (64, 128, 512),
    ge_pca_dim: int = 128,
    cnv_pca_dim: int = 64,
    teacher_hvg_k: int = 2000,
) -> dict[str, Any]:
    """Construct fold-safe teacher and tiered student feature matrices.

    All scalers, HVG selections, and SVD projections are fit strictly on ``train_idx``.
    """
    ge_std, _, _ = _fit_standardize(bundle.ge, train_idx)
    # Clip CNV at train [1%, 99%] percentiles before standardizing
    cnv_low, cnv_high = np.quantile(bundle.cnv[train_idx], [0.01, 0.99])
    cnv_std, _, _ = _fit_standardize(bundle.cnv, train_idx, clip=(float(cnv_low), float(cnv_high)))
    panel_cna_std, _, _ = _fit_standardize(
        bundle.panel_cna, train_idx, clip=(float(cnv_low), float(cnv_high))
    )
    tmb_std, _, _ = _fit_standardize(bundle.mut_burden, train_idx)
    # Panel MU is binary; standardize with train stats or keep binary (keep binary + centered copy)
    panel_mu = bundle.panel_mu.astype(np.float32)
    lineage = bundle.lineage_onehot.astype(np.float32)

    # S0 (DNA-Only): 462 Panel MU + 462 Panel CNA + 1 TMB + N_lineage
    x_s0 = np.concatenate([panel_mu, panel_cna_std, tmb_std, lineage], axis=1).astype(np.float32)

    # S1-K / S2-K: S0 + Top-K fold-HVG expression
    student_tiers: dict[str, np.ndarray] = {"S0_DNA_Only": x_s0}
    selected_genes: dict[str, list[str]] = {"S0_DNA_Only": []}
    for k in rna_k_list:
        gene_idx = select_fold_hvg(bundle.ge, train_idx, k)
        x_sk = np.concatenate([x_s0, ge_std[:, gene_idx]], axis=1).astype(np.float32)
        tier_name = f"S1_RNA_{k}" if k <= 128 else f"S2_RNA_{k}"
        student_tiers[tier_name] = x_sk
        selected_genes[tier_name] = [bundle.ge_genes[i] for i in gene_idx.tolist()]

    # Teacher full multi-omics features (strictly fold-safe)
    ge_pca, _ = fit_fold_svd(ge_std, train_idx, n_components=ge_pca_dim)
    cnv_pca, _ = fit_fold_svd(cnv_std, train_idx, n_components=cnv_pca_dim)
    teacher_hvg_idx = select_fold_hvg(bundle.ge, train_idx, teacher_hvg_k)
    teacher_ge_hvg = ge_std[:, teacher_hvg_idx]

    # Compact teacher tabular feature matrix (GE PCA + CNV PCA + Panel MU + TMB + Lineage)
    x_teacher_tab = np.concatenate([ge_pca, cnv_pca, panel_mu, tmb_std, lineage], axis=1).astype(
        np.float32
    )
    # Rich neural teacher features (2000 HVG GE + GE/CNV PCA + Panel MU/CNA + TMB + Lineage)
    x_teacher_neural = np.concatenate(
        [teacher_ge_hvg, ge_pca, cnv_pca, panel_mu, panel_cna_std, tmb_std, lineage], axis=1
    ).astype(np.float32)

    # Full 18,396-gene GE + full 18,396-gene CNV + panel MU + lineage for dual-kernel Ridge
    x_teacher_full_ge = ge_std  # (N_cells, 18396)

    # Ranked HVG order on train_idx (highest variance first)
    hvg_variances = bundle.ge[train_idx].var(axis=0, ddof=1)
    hvg_order = np.argsort(-hvg_variances, kind="mergesort").astype(np.int64)

    return {
        "student_tiers": student_tiers,
        "selected_genes": selected_genes,
        "ge_pca": ge_pca,
        "cnv_pca": cnv_pca,
        "x_teacher_tab": x_teacher_tab,
        "x_teacher_neural": x_teacher_neural,
        "x_teacher_full_ge": x_teacher_full_ge,
        "x_s0": x_s0,
        "ge_z": ge_std,
        "cnv_z": cnv_std,
        "panel_cna_z": panel_cna_std,
        "mut_burden_z": tmb_std,
        "teacher_ge_hvg": teacher_ge_hvg,
        "hvg_order": hvg_order,
    }
