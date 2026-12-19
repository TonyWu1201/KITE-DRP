"""DrEval-grade Stage 2 baseline suite on unified 1 - AUC labels (LCO 3x5 & LTO 9-fold).

Includes:
  1. Shortcut zero-baselines: Naive_DrugMean, Naive_LineageDrugMean
  2. Full-omics tabular benchmarks (DrEval):
       - Ridge_FullGE (18k dual kernel ridge)
       - ElasticNet_TopGenes (fold-safe Top-2000 HVG + Hallmark 50+ ElasticNet)
       - LightGBM_FullOmics (upgraded compact cell + Hallmark + drug PCA + 0-hop DTI)
       - XGBoost_FullOmics (GPU hist)
       - CatBoost_FullOmics (GPU)
  3. Legacy v1 neural architectures re-evaluated on 1 - AUC:
       - Legacy_B0_Bilinear (1,000-pathway bilinear dual-tower)
       - Legacy_T0_Multimodal (multimodal cross-attention with 0-hop DTI)
  4. Clinical low-cost Scratch baselines (frozen starting points for Stage 4 KD):
       - S0_DNA_Only__Ridge, S0_DNA_Only__MLP_Scratch
       - S1_RNA_64_HVG__MLP_Scratch, S1_RNA_128_HVG__MLP_Scratch
       - S2_L1000_978__Ridge, S2_L1000_978__MLP_Scratch
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import ElasticNet, Ridge
from torch import Tensor, nn

from kite_drp.v2.contracts import RunContract, sha256_strings
from kite_drp.v2.metrics import (
    benjamini_hochberg_fdr,
    evaluate_predictions,
    paired_comparison,
)
from kite_drp.v2.phase0_probe import EdgeBottleneckStudent
from kite_drp.v2.phase0_probe import _seed_everything as _set_seed
from kite_drp.v2.student_inputs import (
    V2DatasetBundle,
    build_fold_features,
    load_lco_fold_indices,
    load_v2_bundle,
)

warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")


def load_optional_hallmark_weights(
    path: str | Path = "data/processed/v2/hallmark_pathways.npz",
) -> tuple[np.ndarray | None, list[str]]:
    p = Path(path)
    if not p.is_file():
        return None, []
    npz = np.load(p, allow_pickle=True)
    return npz["weights"].astype(np.float32), [str(x) for x in npz["pathway_names"].tolist()]


def load_optional_l1000_indices(
    ge_genes: list[str],
    path: str | Path = "data/processed/v2/reference_gene_panels.json",
) -> np.ndarray | None:
    p = Path(path)
    if not p.is_file():
        return None
    payload = json.loads(p.read_text(encoding="utf-8"))
    l1000_genes = {g.upper() for g in payload.get("l1000", {}).get("genes", [])}
    idxs = [i for i, g in enumerate(ge_genes) if g.upper() in l1000_genes]
    return np.asarray(idxs, dtype=np.int64) if len(idxs) >= 10 else None


def load_legacy_pathway_weights(
    processed_dir: str | Path = "data/processed",
) -> np.ndarray | None:
    p = Path(processed_dir) / "student_inputs" / "pathway_weights.npz"
    if not p.is_file() or p.stat().st_size < 10_000:
        return None
    try:
        return np.load(p, allow_pickle=False)["weights"].astype(np.float32)
    except Exception:
        return None


def _compute_train_drug_stats(
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    y_tr = bundle.y_matrix[train_idx]
    m_tr = bundle.obs_mask[train_idx]
    n_drugs = len(bundle.drug_ids)
    global_mean = float(np.nanmean(y_tr[m_tr])) if m_tr.any() else 0.5
    means = np.full(n_drugs, global_mean, dtype=np.float32)
    stds = np.ones(n_drugs, dtype=np.float32)
    for d in range(n_drugs):
        vals = y_tr[m_tr[:, d], d]
        if vals.size >= 1:
            means[d] = float(np.mean(vals))
        if vals.size >= 2 and float(np.std(vals)) > 1e-6:
            stds[d] = float(np.std(vals))
    mean_map = {bundle.drug_ids[d]: float(means[d]) for d in range(n_drugs)}
    std_map = {bundle.drug_ids[d]: float(stds[d]) for d in range(n_drugs)}
    return means, stds, mean_map, std_map


def predict_naive_drug_mean(
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
) -> np.ndarray:
    means, _, _, _ = _compute_train_drug_stats(bundle, train_idx)
    return np.repeat(means[None, :], len(eval_idx), axis=0).astype(np.float32)


def predict_naive_lineage_drug_mean(
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    prior_strength: float = 5.0,
) -> np.ndarray:
    """Empirical-Bayes shrunk (lineage, drug) mean baseline (tests lineage-only shortcut)."""
    drug_means, _, _, _ = _compute_train_drug_stats(bundle, train_idx)
    n_drugs = len(bundle.drug_ids)
    y_tr = bundle.y_matrix[train_idx]
    m_tr = bundle.obs_mask[train_idx]
    tr_lin = [bundle.cell_lineages[i] for i in train_idx.tolist()]

    lin_to_rows: dict[str, list[int]] = {}
    for pos, lin in enumerate(tr_lin):
        lin_to_rows.setdefault(lin, []).append(pos)

    lin_drug_pred: dict[str, np.ndarray] = {}
    for lin, rows in lin_to_rows.items():
        r_idx = np.asarray(rows, dtype=np.int64)
        pred_vec = drug_means.copy()
        for d in range(n_drugs):
            vals = y_tr[r_idx[m_tr[r_idx, d]], d]
            if vals.size > 0:
                pred_vec[d] = (float(np.sum(vals)) + prior_strength * drug_means[d]) / (
                    float(vals.size) + prior_strength
                )
        lin_drug_pred[lin] = pred_vec

    out = np.empty((len(eval_idx), n_drugs), dtype=np.float32)
    for out_i, cidx in enumerate(eval_idx.tolist()):
        lin = bundle.cell_lineages[cidx]
        out[out_i] = lin_drug_pred.get(lin, drug_means)
    return out


def _dual_kernel_ridge_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    alpha: float = 2000.0,
) -> np.ndarray:
    """Fast exact dual linear kernel ridge regression per drug (handles missing labels)."""
    x_tr64 = x_tr.astype(np.float64, copy=False)
    x_ev64 = x_ev.astype(np.float64, copy=False)
    K_tr = x_tr64 @ x_tr64.T
    K_ev = x_ev64 @ x_tr64.T
    n_drugs = y_tr.shape[1]
    out = np.zeros((x_ev.shape[0], n_drugs), dtype=np.float32)
    for d in range(n_drugs):
        obs = m_tr[:, d]
        n_obs = int(obs.sum())
        if n_obs < 5:
            out[:, d] = float(np.nanmean(y_tr[obs, d])) if n_obs else 0.5
            continue
        yd = y_tr[obs, d].astype(np.float64)
        mu = float(np.mean(yd))
        k_sub = K_tr[np.ix_(obs, obs)].copy()
        k_sub[np.diag_indices_from(k_sub)] += float(alpha)
        coef = np.linalg.solve(k_sub, yd - mu)
        out[:, d] = (mu + K_ev[:, obs] @ coef).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def predict_ridge_matrix(
    x_all: np.ndarray,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alpha: float = 2000.0,
) -> np.ndarray:
    x_tr = x_all[train_idx]
    x_ev = x_all[eval_idx]
    if x_tr.shape[1] >= x_tr.shape[0]:
        return _dual_kernel_ridge_predict(
            x_tr, bundle.y_matrix[train_idx], bundle.obs_mask[train_idx], x_ev, alpha=alpha
        )
    # Primal ridge when D < N
    n_drugs = len(bundle.drug_ids)
    y_tr = bundle.y_matrix[train_idx]
    m_tr = bundle.obs_mask[train_idx]
    out = np.zeros((len(eval_idx), n_drugs), dtype=np.float32)
    for d in range(n_drugs):
        obs = m_tr[:, d]
        if obs.sum() < 5:
            out[:, d] = float(np.nanmean(y_tr[obs, d])) if obs.any() else 0.5
            continue
        reg = Ridge(alpha=alpha, random_state=0)
        reg.fit(x_tr[obs], y_tr[obs, d])
        out[:, d] = reg.predict(x_ev).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def predict_elasticnet_top_genes(
    x_cell: np.ndarray,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alpha: float = 0.02,
    l1_ratio: float = 0.2,
) -> np.ndarray:
    """DrEval ElasticNet benchmark on fold-safe Top-HVG + Hallmark features."""
    x_tr = x_cell[train_idx]
    x_ev = x_cell[eval_idx]
    y_tr = bundle.y_matrix[train_idx]
    m_tr = bundle.obs_mask[train_idx]
    n_drugs = len(bundle.drug_ids)
    out = np.zeros((len(eval_idx), n_drugs), dtype=np.float32)
    for d in range(n_drugs):
        obs = m_tr[:, d]
        if obs.sum() < 10:
            out[:, d] = float(np.nanmean(y_tr[obs, d])) if obs.any() else 0.5
            continue
        enet = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=500, tol=1e-3, random_state=0)
        enet.fit(x_tr[obs], y_tr[obs, d])
        out[:, d] = enet.predict(x_ev).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def _build_global_tabular_features(
    bundle: V2DatasetBundle,
    feats: dict[str, Any],
    hallmark_scores: np.ndarray | None,
    train_idx: np.ndarray,
    *,
    n_tree_hvg: int = 128,
    drug_pca_dim: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build compact, high-signal cell + drug + 0-hop DTI pair features for global GBDTs.

    Returns:
      - cell_tab: (N_cells, D_c) float32
      - drug_tab: (N_drugs, D_d) float32 (Morgan SVD + drug target count + train mean prior)
      - pair_dti_ge: (N_cells, N_drugs) float32 mean standardized target GE
      - pair_dti_cnv_mu: (N_cells, N_drugs, 2) float32 mean target CNV & max target MU
    """
    ge_z = feats["ge_z"]
    cnv_z = feats["cnv_z"]
    hvg_idx = feats["hvg_order"][: min(n_tree_hvg, ge_z.shape[1])]
    ge_top = ge_z[:, hvg_idx]

    parts = [
        feats["ge_pca"],  # 64
        feats["cnv_pca"],  # 32
        ge_top,  # 128
        feats["mut_burden_z"],  # 1
        bundle.lineage_onehot,  # 27
    ]
    if hallmark_scores is not None:
        parts.append(hallmark_scores)  # ~68
    # Keep top-64 most frequent panel mutations on train fold to avoid sparse noise
    mu_freq = bundle.panel_mu[train_idx].mean(axis=0)
    top_mu = np.argsort(-mu_freq)[: min(64, bundle.panel_mu.shape[1])]
    parts.append(bundle.panel_mu[:, top_mu])
    parts.append(feats["panel_cna_z"][:, top_mu])
    cell_tab = np.concatenate(parts, axis=1).astype(np.float32)

    # Drug compact embedding via TruncatedSVD on Morgan fingerprints
    n_comp = min(drug_pca_dim, bundle.drug_morgan.shape[1] - 1, bundle.drug_morgan.shape[0] - 1)
    svd = TruncatedSVD(n_components=max(4, n_comp), random_state=0)
    drug_emb = svd.fit_transform(bundle.drug_morgan).astype(np.float32)
    drug_means, drug_stds, _, _ = _compute_train_drug_stats(bundle, train_idx)
    n_targets = np.log1p(bundle.drug_targets.sum(axis=1, keepdims=True)).astype(np.float32)
    drug_tab = np.concatenate(
        [drug_emb, n_targets, drug_means[:, None], drug_stds[:, None]], axis=1
    ).astype(np.float32)

    # Vectorized 0-hop DTI pair features: mean target GE, mean target CNV, and drug target flag
    t_mat = bundle.drug_targets.astype(np.float32)  # (D, G)
    t_cnt = np.maximum(t_mat.sum(axis=1), 1.0)  # (D,)
    t_norm = t_mat / t_cnt[:, None]  # (D, G)
    has_t = (t_mat.sum(axis=1) > 0).astype(np.float32)  # (D,)
    pair_dti_ge = (ge_z @ t_norm.T) * has_t[None, :]  # (N, D)
    pair_dti_cnv = (cnv_z @ t_norm.T) * has_t[None, :]  # (N, D)

    # Target panel mutation indicator
    ge_gene_to_idx = {g: i for i, g in enumerate(bundle.ge_genes)}
    panel_ge_idx = [ge_gene_to_idx[g] for g in bundle.panel_genes if g in ge_gene_to_idx]
    panel_valid_cols = [i for i, g in enumerate(bundle.panel_genes) if g in ge_gene_to_idx]
    if panel_ge_idx:
        t_panel = t_mat[:, panel_ge_idx]  # (D, P)
        pair_dti_mu = (bundle.panel_mu[:, panel_valid_cols] @ t_panel.T > 0.5).astype(np.float32)
    else:
        pair_dti_mu = np.zeros_like(pair_dti_ge)
    pair_dti = np.stack([pair_dti_ge, pair_dti_cnv, pair_dti_mu], axis=-1).astype(np.float32)
    return cell_tab, drug_tab, pair_dti, drug_means


def _assemble_pair_matrix(
    cell_tab: np.ndarray,
    drug_tab: np.ndarray,
    pair_dti: np.ndarray,
    cell_idxs: np.ndarray,
    obs_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``(M, D_c + D_d + 4)`` pair matrix for global GBDT train or eval."""
    n_drugs = drug_tab.shape[0]
    if obs_mask is not None:
        local_c, d_idx = np.where(obs_mask[cell_idxs])
        global_c = cell_idxs[local_c]
    else:
        local_c = np.repeat(np.arange(len(cell_idxs), dtype=np.int64), n_drugs)
        global_c = cell_idxs[local_c]
        d_idx = np.tile(np.arange(n_drugs, dtype=np.int64), len(cell_idxs))

    x_c = cell_tab[global_c]
    x_d = drug_tab[d_idx]
    x_dti = pair_dti[global_c, d_idx]  # (M, 3)
    d_id = d_idx.astype(np.float32)[:, None]
    X = np.concatenate([x_c, x_d, x_dti, d_id], axis=1).astype(np.float32)
    return X, local_c, d_idx


def _predict_global_gbdt(
    backend: str,
    cell_tab: np.ndarray,
    drug_tab: np.ndarray,
    pair_dti: np.ndarray,
    drug_means: np.ndarray,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    use_gpu: bool,
    seed: int,
    n_estimators: int = 800,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Train global residual GBDT (predicting y - drug_mean) with early stopping on val_idx."""
    X_tr, lc_tr, d_tr = _assemble_pair_matrix(
        cell_tab, drug_tab, pair_dti, train_idx, obs_mask=bundle.obs_mask
    )
    y_tr = bundle.y_matrix[train_idx[lc_tr], d_tr] - drug_means[d_tr]

    X_va, lc_va, d_va = _assemble_pair_matrix(
        cell_tab, drug_tab, pair_dti, val_idx, obs_mask=bundle.obs_mask
    )
    y_va = bundle.y_matrix[val_idx[lc_va], d_va] - drug_means[d_va]

    X_va_full, _, _ = _assemble_pair_matrix(cell_tab, drug_tab, pair_dti, val_idx, obs_mask=None)
    X_te_full, _, _ = _assemble_pair_matrix(cell_tab, drug_tab, pair_dti, test_idx, obs_mask=None)
    n_drugs = len(bundle.drug_ids)

    if backend == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError:
            return None
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=0.04,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_samples=40,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pred_va = model.predict(X_va_full).reshape(len(val_idx), n_drugs) + drug_means[None, :]
        pred_te = model.predict(X_te_full).reshape(len(test_idx), n_drugs) + drug_means[None, :]
        return np.clip(pred_va, 0.0, 1.0).astype(np.float32), np.clip(pred_te, 0.0, 1.0).astype(
            np.float32
        )

    if backend == "xgboost":
        try:
            import xgboost as xgb
        except ImportError:
            return None
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=20.0,
            reg_lambda=5.0,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            early_stopping_rounds=50,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        pred_va = model.predict(X_va_full).reshape(len(val_idx), n_drugs) + drug_means[None, :]
        pred_te = model.predict(X_te_full).reshape(len(test_idx), n_drugs) + drug_means[None, :]
        return np.clip(pred_va, 0.0, 1.0).astype(np.float32), np.clip(pred_te, 0.0, 1.0).astype(
            np.float32
        )

    if backend == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError:
            return None
        task_type = "GPU" if use_gpu else "CPU"
        model = CatBoostRegressor(
            iterations=n_estimators,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=6.0,
            random_seed=seed,
            task_type=task_type,
            verbose=0,
        )
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=60, verbose=False)
        pred_va = model.predict(X_va_full).reshape(len(val_idx), n_drugs) + drug_means[None, :]
        pred_te = model.predict(X_te_full).reshape(len(test_idx), n_drugs) + drug_means[None, :]
        return np.clip(pred_va, 0.0, 1.0).astype(np.float32), np.clip(pred_te, 0.0, 1.0).astype(
            np.float32
        )

    raise ValueError(f"Unknown GBDT backend: {backend}")


class LegacyB0BilinearNet(nn.Module):
    """v1 B0 Bilinear dual-tower baseline adapted cleanly to 1 - AUC."""

    def __init__(
        self,
        ge_dim: int,
        cnv_dim: int,
        panel_dim: int,
        drug_dim: int,
        d_model: int = 192,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.ge_proj = nn.Sequential(
            nn.Linear(ge_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.cnv_proj = nn.Sequential(
            nn.Linear(cnv_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.mu_proj = nn.Sequential(
            nn.Linear(panel_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.cell_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.drug_head = nn.Sequential(
            nn.Linear(drug_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.drug_bias = nn.Parameter(torch.zeros(1))
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, ge_p: Tensor, cnv_p: Tensor, mu_p: Tensor, drug_f: Tensor) -> Tensor:
        z_c = self.cell_head(
            torch.cat([self.ge_proj(ge_p), self.cnv_proj(cnv_p), self.mu_proj(mu_p)], dim=-1)
        )
        z_d = self.drug_head(drug_f)
        return (z_c @ z_d.T) * self.scale + self.drug_bias


class LegacyT0CrossAttnNet(nn.Module):
    """v1 T0 cross-attention with GE/CNV/MU tokens, drug query and 0-hop DTI on 1 - AUC."""

    def __init__(
        self,
        ge_dim: int,
        cnv_dim: int,
        mu_dim: int,
        drug_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.ge_tok = nn.Sequential(nn.Linear(ge_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.cnv_tok = nn.Sequential(nn.Linear(cnv_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.mu_tok = nn.Sequential(nn.Linear(mu_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2 + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.drug_bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        ge_x: Tensor,
        cnv_x: Tensor,
        mu_x: Tensor,
        drug_f: Tensor,
        dti_ge: Tensor,
        dti_cnv: Tensor,
    ) -> Tensor:
        # Cell modality tokens: (B, 3, D)
        kv = torch.stack([self.ge_tok(ge_x), self.cnv_tok(cnv_x), self.mu_tok(mu_x)], dim=1)
        # Drug queries: (B, N_drugs, D)
        q = self.drug_proj(drug_f).unsqueeze(0).expand(ge_x.size(0), -1, -1)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        pair_feat = torch.cat([attn_out, q, dti_ge.unsqueeze(-1), dti_cnv.unsqueeze(-1)], dim=-1)
        return self.out_proj(pair_feat).squeeze(-1) + self.drug_bias


def _train_torch_matrix_model(
    model: nn.Module,
    forward_fn: Any,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    epochs: int = 80,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-4,
    batch_size: int = 64,
    patience: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    _set_seed(seed)
    model = model.to(device)
    y_all = torch.tensor(
        np.nan_to_num(bundle.y_matrix, nan=0.0), dtype=torch.float32, device=device
    )
    m_all = torch.tensor(bundle.obs_mask.astype(np.float32), dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)

    best_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    no_imp = 0

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(train_idx)
        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = forward_fn(model, b)
            mb = m_all[b]
            diff = (pred - y_all[b]) * mb
            loss = (diff**2).sum() / mb.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = forward_fn(model, val_idx)
            mv = m_all[val_idx]
            vloss = float((((vp - y_all[val_idx]) * mv) ** 2).sum() / mv.sum().clamp_min(1.0))
        if vloss < best_loss - 1e-6:
            best_loss = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_pred = torch.clamp(forward_fn(model, val_idx), 0.0, 1.0).cpu().numpy().astype(np.float32)
        te_pred = (
            torch.clamp(forward_fn(model, test_idx), 0.0, 1.0).cpu().numpy().astype(np.float32)
        )
    return va_pred, te_pred


def _train_scratch_student(
    x_all: np.ndarray,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    epochs: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    x_t = torch.tensor(x_all, dtype=torch.float32, device=device)
    model = EdgeBottleneckStudent(x_all.shape[1], len(bundle.drug_ids), latent_dim=128)
    return _train_torch_matrix_model(
        model,
        lambda m, idx: m(x_t[idx])[0],
        bundle,
        train_idx,
        val_idx,
        test_idx,
        device=device,
        seed=seed,
        epochs=epochs,
    )


def _eval_pred_matrix(
    pred_mat: np.ndarray,
    bundle: V2DatasetBundle,
    cell_idxs: np.ndarray,
    train_drug_mean: dict[str, float],
    train_drug_std: dict[str, float],
) -> dict[str, Any]:
    rows = []
    for local_i, cidx in enumerate(cell_idxs.tolist()):
        cid = bundle.cell_ids[cidx]
        obs_d = np.where(bundle.obs_mask[cidx])[0]
        for d in obs_d.tolist():
            rows.append(
                {
                    "cell_line_uid": cid,
                    "compound_uid": bundle.drug_ids[d],
                    "y_true": float(bundle.y_matrix[cidx, d]),
                    "y_pred": float(pred_mat[local_i, d]),
                }
            )
    frame = pd.DataFrame(rows)
    return evaluate_predictions(
        frame,
        drug_ref_mean=train_drug_mean,
        drug_ref_std=train_drug_std,
        min_cells_per_drug=10,
        min_drugs_per_cell=10,
    )


def run_single_fold_baselines(
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    protocol: str,
    seed: int,
    fold_id: int,
    device: torch.device,
    hallmark_weights: np.ndarray | None = None,
    l1000_gene_idx: np.ndarray | None = None,
    legacy_pw_weights: np.ndarray | None = None,
    gbdt_estimators: int = 800,
    nn_epochs: int = 80,
) -> dict[str, Any]:
    """Run all Stage 2 DrEval baselines on one fold and return test predictions & metrics."""
    t0 = time.time()
    feats = build_fold_features(
        bundle,
        train_idx,
        rna_k_list=(64, 128),
        ge_pca_dim=min(64, max(4, len(train_idx) - 2)),
        cnv_pca_dim=min(32, max(4, len(train_idx) - 2)),
        teacher_hvg_k=min(2000, bundle.ge.shape[1]),
    )
    ge_z = feats["ge_z"]
    cnv_z = feats["cnv_z"]
    hallmark_scores = (
        (ge_z @ hallmark_weights.T).astype(np.float32) if hallmark_weights is not None else None
    )

    _, _, train_drug_mean, train_drug_std = _compute_train_drug_stats(bundle, train_idx)
    cell_tab, drug_tab, pair_dti, drug_means = _build_global_tabular_features(
        bundle, feats, hallmark_scores, train_idx
    )

    test_preds: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}

    def _rec(name: str, fn: Any) -> None:
        ts = time.time()
        res = fn()
        if res is not None:
            test_preds[name] = res
            timings[name] = round(time.time() - ts, 2)

    # 1. Zero-baselines (shortcut detectors)
    _rec("Naive_DrugMean", lambda: predict_naive_drug_mean(bundle, train_idx, test_idx))
    _rec(
        "Naive_LineageDrugMean",
        lambda: predict_naive_lineage_drug_mean(bundle, train_idx, test_idx),
    )

    # 2. Full-omics linear / DrEval benchmarks
    _rec(
        "Ridge_FullGE",
        lambda: predict_ridge_matrix(ge_z, bundle, train_idx, test_idx, alpha=5000.0),
    )

    enet_x = (
        np.concatenate([feats["teacher_ge_hvg"], hallmark_scores], axis=1)
        if hallmark_scores is not None
        else feats["teacher_ge_hvg"]
    )
    _rec(
        "ElasticNet_TopGenes",
        lambda: predict_elasticnet_top_genes(enet_x, bundle, train_idx, test_idx),
    )

    # 3. Upgraded global multi-drug GBDTs (LightGBM, XGBoost GPU, CatBoost GPU)
    use_gpu = device.type == "cuda"
    for b_name, m_name in [
        ("lightgbm", "LightGBM_FullOmics"),
        ("xgboost", "XGBoost_FullOmics"),
        ("catboost", "CatBoost_FullOmics"),
    ]:
        ts = time.time()
        res = _predict_global_gbdt(
            b_name,
            cell_tab,
            drug_tab,
            pair_dti,
            drug_means,
            bundle,
            train_idx,
            val_idx,
            test_idx,
            use_gpu=use_gpu,
            seed=seed * 100 + fold_id,
            n_estimators=gbdt_estimators,
        )
        if res is not None:
            test_preds[m_name] = res[1]
            timings[m_name] = round(time.time() - ts, 2)

    # 4. Legacy v1 neural baselines (B0 & T0) re-evaluated on 1 - AUC
    ts = time.time()
    if legacy_pw_weights is not None and legacy_pw_weights.shape[1] == ge_z.shape[1]:
        ge_pw = (ge_z @ legacy_pw_weights.T).astype(np.float32)
        cnv_pw = (cnv_z @ legacy_pw_weights.T).astype(np.float32)
    else:
        ge_pw = feats["teacher_ge_hvg"]
        cnv_pw = feats["cnv_pca"]
    drug_f_t = torch.tensor(drug_tab, dtype=torch.float32, device=device)
    ge_pw_t = torch.tensor(ge_pw, dtype=torch.float32, device=device)
    cnv_pw_t = torch.tensor(cnv_pw, dtype=torch.float32, device=device)
    mu_t = torch.tensor(bundle.panel_mu, dtype=torch.float32, device=device)
    b0 = LegacyB0BilinearNet(
        ge_pw.shape[1], cnv_pw.shape[1], bundle.panel_mu.shape[1], drug_tab.shape[1]
    )
    _, b0_te = _train_torch_matrix_model(
        b0,
        lambda m, idx: m(ge_pw_t[idx], cnv_pw_t[idx], mu_t[idx], drug_f_t),
        bundle,
        train_idx,
        val_idx,
        test_idx,
        device=device,
        seed=seed * 100 + fold_id + 11,
        epochs=nn_epochs,
    )
    test_preds["Legacy_B0_Bilinear"] = b0_te
    timings["Legacy_B0_Bilinear"] = round(time.time() - ts, 2)

    ts = time.time()
    ge_t0_t = torch.tensor(feats["teacher_ge_hvg"], dtype=torch.float32, device=device)
    cnv_t0_t = torch.tensor(feats["cnv_pca"], dtype=torch.float32, device=device)
    dti_ge_t = torch.tensor(pair_dti[:, :, 0], dtype=torch.float32, device=device)
    dti_cnv_t = torch.tensor(pair_dti[:, :, 1], dtype=torch.float32, device=device)
    t0_net = LegacyT0CrossAttnNet(
        feats["teacher_ge_hvg"].shape[1],
        feats["cnv_pca"].shape[1],
        bundle.panel_mu.shape[1],
        drug_tab.shape[1],
    )
    _, t0_te = _train_torch_matrix_model(
        t0_net,
        lambda m, idx: m(
            ge_t0_t[idx], cnv_t0_t[idx], mu_t[idx], drug_f_t, dti_ge_t[idx], dti_cnv_t[idx]
        ),
        bundle,
        train_idx,
        val_idx,
        test_idx,
        device=device,
        seed=seed * 100 + fold_id + 23,
        epochs=nn_epochs,
    )
    test_preds["Legacy_T0_Multimodal"] = t0_te
    timings["Legacy_T0_Multimodal"] = round(time.time() - ts, 2)

    # 5. Clinical low-cost Scratch baselines (S0, S1-64, S1-128, S2-L1000)
    s0_x = feats["student_tiers"]["S0_DNA_Only"]
    _rec(
        "S0_DNA_Only__Ridge",
        lambda: predict_ridge_matrix(s0_x, bundle, train_idx, test_idx, alpha=500.0),
    )

    tier_runs: list[tuple[str, np.ndarray]] = [
        ("S0_DNA_Only__MLP_Scratch", s0_x),
        ("S1_RNA_64_HVG__MLP_Scratch", feats["student_tiers"]["S1_RNA_64"]),
        ("S1_RNA_128_HVG__MLP_Scratch", feats["student_tiers"]["S1_RNA_128"]),
    ]
    if l1000_gene_idx is not None:
        s2_l1000 = np.concatenate([s0_x, ge_z[:, l1000_gene_idx]], axis=1).astype(np.float32)
        _rec(
            "S2_L1000_978__Ridge",
            lambda: predict_ridge_matrix(s2_l1000, bundle, train_idx, test_idx, alpha=1000.0),
        )
        tier_runs.append(("S2_L1000_978__MLP_Scratch", s2_l1000))

    for idx_t, (m_name, x_mat) in enumerate(tier_runs):
        ts = time.time()
        _, te_p = _train_scratch_student(
            x_mat,
            bundle,
            train_idx,
            val_idx,
            test_idx,
            device=device,
            seed=seed * 100 + fold_id + 40 + idx_t,
            epochs=nn_epochs,
        )
        test_preds[m_name] = te_p
        timings[m_name] = round(time.time() - ts, 2)

    # Evaluate every baseline with both raw and centered personalized ranking metrics
    metrics_out: dict[str, dict[str, Any]] = {}
    for m_name, pmat in test_preds.items():
        ev = _eval_pred_matrix(pmat, bundle, test_idx, train_drug_mean, train_drug_std)
        metrics_out[m_name] = {
            k: v for k, v in ev.items() if k not in {"per_drug_detail", "per_cell_detail"}
        }

    contract = RunContract(
        protocol=protocol,
        seed=seed,
        fold=fold_id,
        label_column="1_minus_auc",
        train_cells_hash=sha256_strings([bundle.cell_ids[i] for i in train_idx.tolist()]),
        val_cells_hash=sha256_strings([bundle.cell_ids[i] for i in val_idx.tolist()]),
        test_cells_hash=sha256_strings([bundle.cell_ids[i] for i in test_idx.tolist()]),
        drug_ids_hash=sha256_strings(bundle.drug_ids),
        feature_spec_hash=sha256_strings(
            [f"hallmark={hallmark_weights is not None}", f"l1000={l1000_gene_idx is not None}"]
        ),
    )

    return {
        "contract": contract.to_dict(),
        "contract_digest": contract.digest(),
        "elapsed_s": round(time.time() - t0, 2),
        "timings": timings,
        "train_drug_mean": train_drug_mean,
        "train_drug_std": train_drug_std,
        "metrics": metrics_out,
        "test_preds": test_preds,
    }


def run_stage2_baseline_suite(
    *,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    out_dir: str | Path = "experiments/v2/stage2",
    hallmark_npz: str | Path = "data/processed/v2/hallmark_pathways.npz",
    panels_json: str | Path = "data/processed/v2/reference_gene_panels.json",
    protocols: tuple[str, ...] = ("lco", "lto"),
    lco_seeds: tuple[int, ...] = (0, 1, 2),
    device_str: str = "auto",
    gbdt_estimators: int = 800,
    nn_epochs: int = 80,
) -> dict[str, Any]:
    """Run and atomically cache DrEval Stage 2 baselines across LCO (3x5) and LTO (9-fold)."""
    t_start = time.time()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    out = Path(out_dir)
    folds_dir = out / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_v2_bundle(processed_dir, eligible_only=True)
    hallmark_w, hallmark_names = load_optional_hallmark_weights(hallmark_npz)
    l1000_idx = load_optional_l1000_indices(bundle.ge_genes, panels_json)
    legacy_pw = load_legacy_pathway_weights(processed_dir)

    print(
        f"[Stage 2 Baselines] device={device} | cells={len(bundle.cell_ids)} | "
        f"drugs={len(bundle.drug_ids)} | hallmark={len(hallmark_names)} | "
        f"l1000={0 if l1000_idx is None else len(l1000_idx)}"
    )

    jobs: list[tuple[str, int, Path]] = []
    sdir = Path(splits_dir)
    if "lco" in protocols:
        for s in lco_seeds:
            jobs.append(("p1_lco", s, sdir / f"p1_lco_s{s}.json"))
    if "lto" in protocols:
        jobs.append(("p4_lto", 0, sdir / "p4_lto_s0.json"))

    protocol_results: dict[str, Any] = {}
    metric_keys = [
        "per_drug_scc",
        "per_drug_pcc",
        "per_cell_ndcg5",
        "per_cell_hit5",
        "centered_ndcg5",
        "centered_ndcg10",
        "personalized_hit5",
        "centered_cell_scc",
        "global_rmse",
        "global_r2",
        "n_constant_pred_drugs",
    ]

    for proto, seed, sp_path in jobs:
        sp_raw = json.loads(sp_path.read_text(encoding="utf-8"))
        folds = load_lco_fold_indices(bundle, sp_path)
        run_key = f"{proto}_s{seed}"
        fold_meta_list: list[dict[str, Any]] = []
        pooled_frames: dict[str, list[pd.DataFrame]] = {}

        for f_idx, fold in enumerate(folds):
            fid = int(fold["fold"])
            tag = f"{run_key}_fold{fid}"
            meta_p = folds_dir / f"{tag}_meta.json"
            pred_p = folds_dir / f"{tag}_preds.npz"
            test_groups = sp_raw["folds"][f_idx].get("test_groups", [])

            if meta_p.is_file() and pred_p.is_file():
                print(f"  [Resume] Skipping completed {tag}")
                fmeta = json.loads(meta_p.read_text(encoding="utf-8"))
                preds_npz = np.load(pred_p)
                test_preds = {k: preds_npz[k] for k in preds_npz.files}
            else:
                print(
                    f"  [Run] {tag} (train={len(fold['train'])}, val={len(fold['val'])}, "
                    f"test={len(fold['test'])}, groups={test_groups[:2]})"
                )
                res = run_single_fold_baselines(
                    bundle,
                    fold["train"],
                    fold["val"],
                    fold["test"],
                    protocol=proto,
                    seed=seed,
                    fold_id=fid,
                    device=device,
                    hallmark_weights=hallmark_w,
                    l1000_gene_idx=l1000_idx,
                    legacy_pw_weights=legacy_pw,
                    gbdt_estimators=gbdt_estimators,
                    nn_epochs=nn_epochs,
                )
                test_preds = res["test_preds"]
                fmeta = {
                    "protocol": proto,
                    "seed": seed,
                    "fold": fid,
                    "test_groups": test_groups,
                    "contract": res["contract"],
                    "contract_digest": res["contract_digest"],
                    "elapsed_s": res["elapsed_s"],
                    "timings": res["timings"],
                    "train_drug_mean": res["train_drug_mean"],
                    "train_drug_std": res["train_drug_std"],
                    "metrics": res["metrics"],
                }
                # Atomic save
                tmp_npz = pred_p.with_suffix(".tmp.npz")
                np.savez_compressed(tmp_npz, **test_preds)
                tmp_npz.replace(pred_p)
                tmp_meta = meta_p.with_suffix(".tmp.json")
                tmp_meta.write_text(json.dumps(fmeta, indent=2), encoding="utf-8")
                tmp_meta.replace(meta_p)
                print(
                    f"    Done {tag} in {fmeta['elapsed_s']:.1f}s | "
                    f"Ridge SCC={fmeta['metrics']['Ridge_FullGE']['per_drug_scc']:.4f}, "
                    f"cNDCG5={fmeta['metrics']['Ridge_FullGE']['centered_ndcg5']:.4f}"
                )

            fold_meta_list.append(fmeta)
            # Collect pooled out-of-fold rows (with fold-safe centered reference columns)
            te_idx = fold["test"]
            mu_map = fmeta["train_drug_mean"]
            sd_map = fmeta["train_drug_std"]
            for m_name, pmat in test_preds.items():
                rows = []
                for li, ci in enumerate(te_idx.tolist()):
                    cid = bundle.cell_ids[ci]
                    for d in np.where(bundle.obs_mask[ci])[0].tolist():
                        did = bundle.drug_ids[d]
                        rows.append(
                            {
                                "cell_line_uid": cid,
                                "compound_uid": did,
                                "y_true": float(bundle.y_matrix[ci, d]),
                                "y_pred": float(pmat[li, d]),
                                "mu_ref": float(mu_map.get(did, 0.5)),
                                "sd_ref": float(sd_map.get(did, 1.0)),
                            }
                        )
                pooled_frames.setdefault(m_name, []).append(pd.DataFrame(rows))

        # Aggregate per-seed fold stats + pooled evaluation
        models_summary: dict[str, Any] = {}
        pooled_evals: dict[str, dict[str, Any]] = {}
        model_names = sorted(pooled_frames.keys())
        for m_name in model_names:
            fold_mean: dict[str, float] = {}
            fold_sd: dict[str, float] = {}
            per_fold_scc: list[dict[str, Any]] = []
            for k in metric_keys:
                vals = [
                    float(fm["metrics"][m_name][k])
                    for fm in fold_meta_list
                    if m_name in fm["metrics"] and np.isfinite(fm["metrics"][m_name].get(k, np.nan))
                ]
                fold_mean[k] = float(np.mean(vals)) if vals else float("nan")
                fold_sd[k] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            for fm in fold_meta_list:
                if m_name in fm["metrics"]:
                    per_fold_scc.append(
                        {
                            "fold": fm["fold"],
                            "test_groups": fm["test_groups"],
                            "per_drug_scc": fm["metrics"][m_name]["per_drug_scc"],
                            "centered_ndcg5": fm["metrics"][m_name]["centered_ndcg5"],
                        }
                    )
            df_pool = pd.concat(pooled_frames[m_name], ignore_index=True)
            # Historical pooled summary. Fold-wise drug references are reported separately.
            ev_pool = evaluate_predictions(df_pool, min_cells_per_drug=10, min_drugs_per_cell=10)
            pooled_evals[m_name] = ev_pool
            models_summary[m_name] = {
                "fold_mean": fold_mean,
                "fold_sd": fold_sd,
                "pooled": {
                    k: v
                    for k, v in ev_pool.items()
                    if k not in {"per_drug_detail", "per_cell_detail"}
                },
                "per_fold": per_fold_scc,
            }

        # Paired comparisons vs Naive_DrugMean & Ridge_FullGE (with BH-FDR)
        comparisons: dict[str, Any] = {}
        if "Naive_DrugMean" in pooled_evals and "Ridge_FullGE" in pooled_evals:
            p_list = []
            keys_order = []
            for m_name in model_names:
                if m_name == "Naive_DrugMean":
                    continue
                c_scc = paired_comparison(
                    pooled_evals[m_name], pooled_evals["Naive_DrugMean"], level="drug", metric="scc"
                )
                c_cndcg = paired_comparison(
                    pooled_evals[m_name],
                    pooled_evals["Naive_DrugMean"],
                    level="cell",
                    metric="centered_ndcg5",
                )
                comparisons[m_name] = {
                    "vs_naive_drug_scc": c_scc,
                    "vs_naive_centered_ndcg5": c_cndcg,
                }
                p_list.append(c_scc["wilcoxon_p"])
                keys_order.append(m_name)
            q_vals = benjamini_hochberg_fdr(p_list)
            for mn, qv in zip(keys_order, q_vals, strict=False):
                comparisons[mn]["vs_naive_drug_scc"]["bh_fdr_q"] = float(qv)

        protocol_results[run_key] = {
            "protocol": proto,
            "seed": seed,
            "n_folds": len(folds),
            "models": models_summary,
            "comparisons": comparisons,
        }

    # Aggregate LCO 3 seeds x 5 folds (15 folds) grand summary
    lco_keys = [k for k in protocol_results if k.startswith("p1_lco_s")]
    lco_grand: dict[str, Any] = {}
    if lco_keys:
        all_m = sorted(set().union(*(protocol_results[k]["models"].keys() for k in lco_keys)))
        for m_name in all_m:
            agg_mean: dict[str, float] = {}
            agg_sd: dict[str, float] = {}
            for mk in metric_keys:
                # Pool across all seeds' fold_means and report seed-level + 15-fold mean/sd
                vals_15 = []
                for lk in lco_keys:
                    # Read directly from fold meta files for exact 15-fold mean/sd
                    for fid in range(protocol_results[lk]["n_folds"]):
                        mp = folds_dir / f"{lk}_fold{fid}_meta.json"
                        fm = json.loads(mp.read_text(encoding="utf-8"))
                        if m_name in fm["metrics"]:
                            v = fm["metrics"][m_name].get(mk, np.nan)
                            if np.isfinite(v):
                                vals_15.append(float(v))
                agg_mean[mk] = float(np.mean(vals_15)) if vals_15 else float("nan")
                agg_sd[mk] = float(np.std(vals_15, ddof=1)) if len(vals_15) > 1 else 0.0
            lco_grand[m_name] = {"n_folds": len(lco_keys) * 5, "mean": agg_mean, "sd": agg_sd}

    summary = {
        "schema_version": "v2.0-stage2-baselines",
        "runtime": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "total_elapsed_s": round(time.time() - t_start, 2),
        },
        "features": {
            "n_hallmark_pathways": len(hallmark_names),
            "n_l1000_genes": 0 if l1000_idx is None else len(l1000_idx),
        },
        "lco_3x5_grand_summary": lco_grand,
        "runs": protocol_results,
    }
    summary_path = out / "stage2_baselines_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
