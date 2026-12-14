"""Stage 1 (Phase 0) Rapid Probe: Privileged Full-Omics Super-Teacher vs Low-Cost Students.

This module implements an end-to-end, leak-free 5-fold LCO probe on GDSC2 (1 - AUC):
  1. Inner 5-fold GroupKFold OOF Super-Teacher combining:
     - T_Ridge_FullGE: Exact dual-kernel per-drug Ridge on 18,396 GE + CNV + Panel MU + Lineage
     - T_GBDT_FullOmics: Per-drug LightGBM (or XGBoost fallback) on multi-omics features
     - T_MLP_FullOmics: Neural residual + drug-aware dual-tower teacher on GPU/CPU
     - Stacked via non-negative simplex weights fit strictly on inner OOF predictions
  2. Low-cost clinical student tiers:
     - S0_DNA_Only (0 RNA)
     - S1_RNA_64 (DNA + 64 fold-HVG RNA)
     - S1_RNA_128 (DNA + 128 fold-HVG RNA)
     - S2_RNA_512 (DNA + 512 fold-HVG RNA)
  3. Matched conditions per tier:
     - Scratch (observed 1-AUC supervision only)
     - Self_KD (same-input inner-OOF Ridge soft target distillation)
     - OOF_KD_Resp (privileged Super-Teacher dense OOF response distillation)
     - OOF_KD_Full (response + listwise ranking + manifold + RKD relational distillation)
     - Shuffled_Teacher (row-permuted teacher OOF negative control)
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from kite_drp.v2.metrics import evaluate_predictions, paired_comparison
from kite_drp.v2.student_inputs import (
    V2DatasetBundle,
    build_fold_features,
    load_lco_fold_indices,
    load_v2_bundle,
)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Teacher Pillar A: Exact Dual-Kernel Multi-Omics Per-Drug Ridge
# ---------------------------------------------------------------------------


def _build_kernel_feature_matrix(
    ge_std: np.ndarray,
    cnv_pca: np.ndarray,
    panel_mu: np.ndarray,
    lineage: np.ndarray,
) -> np.ndarray:
    """Variance-balanced multi-omics feature matrix for dual-kernel Ridge."""
    f_ge = ge_std / math.sqrt(max(1, ge_std.shape[1]))
    f_cnv = 0.25 * cnv_pca / math.sqrt(max(1, cnv_pca.shape[1]))
    f_mu = 0.25 * panel_mu / math.sqrt(max(1, panel_mu.shape[1]))
    f_lin = 0.40 * lineage / math.sqrt(max(1, lineage.shape[1]))
    return np.concatenate([f_ge, f_cnv, f_mu, f_lin], axis=1).astype(np.float64)


def fit_predict_dual_ridge(
    x_feat: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alphas: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> np.ndarray:
    """Per-drug kernel Ridge with closed-form LOO alpha selection (zero leakage).

    Returns dense predictions of shape ``(len(eval_idx), n_drugs)``.
    """
    x_tr = x_feat[train_idx].astype(np.float64)
    x_ev = x_feat[eval_idx].astype(np.float64)
    # Center using train mean
    mu_x = x_tr.mean(axis=0, keepdims=True)
    x_tr_c = x_tr - mu_x
    x_ev_c = x_ev - mu_x

    k_tr_full = x_tr_c @ x_tr_c.T  # (n_tr, n_tr)
    k_ev_full = x_ev_c @ x_tr_c.T  # (n_ev, n_tr)

    n_ev = len(eval_idx)
    n_drugs = y_mat.shape[1]
    preds = np.zeros((n_ev, n_drugs), dtype=np.float32)

    y_tr_all = y_mat[train_idx]
    m_tr_all = obs_mask[train_idx]

    for d in range(n_drugs):
        valid = m_tr_all[:, d]
        n_obs = int(valid.sum())
        if n_obs < 15:
            mean_val = float(y_tr_all[valid, d].mean()) if n_obs > 0 else 0.0
            preds[:, d] = mean_val
            continue

        y_d = y_tr_all[valid, d].astype(np.float64)
        y_mean = float(y_d.mean())
        y_c = y_d - y_mean

        k_sub = k_tr_full[np.ix_(valid, valid)]
        eigvals, eigvecs = np.linalg.eigh(k_sub)
        eigvals = np.maximum(eigvals, 0.0)
        uty = eigvecs.T @ y_c

        best_alpha = alphas[0]
        best_loo = float("inf")
        for alpha in alphas:
            inv = 1.0 / (eigvals + alpha)
            # Hat diagonal: h_ii = sum_j U_ij^2 * (eig_j / (eig_j + alpha))
            # (I - H)_ii = alpha * sum_j U_ij^2 / (eig_j + alpha)
            denom = alpha * ((eigvecs**2) @ inv)
            denom = np.maximum(denom, 1e-8)
            resid = eigvecs @ ((alpha * inv) * uty)
            loo_err = float(np.mean((resid / denom) ** 2))
            if loo_err < best_loo:
                best_loo = loo_err
                best_alpha = alpha

        dual_coef = eigvecs @ ((1.0 / (eigvals + best_alpha)) * uty)
        k_ev_sub = k_ev_full[:, valid]
        preds[:, d] = (y_mean + k_ev_sub @ dual_coef).astype(np.float32)

    return preds


# ---------------------------------------------------------------------------
# 2. Teacher Pillar B: Per-Drug GBDT (LightGBM preferred, XGBoost fallback)
# ---------------------------------------------------------------------------


def fit_predict_per_drug_gbdt(
    x_tab: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    seed: int = 42,
    backend: str = "auto",
) -> tuple[np.ndarray, str]:
    """Fit per-drug GBDT regressors strictly on train_idx and predict eval_idx."""
    use_lgbm = False
    if backend in ("auto", "lightgbm"):
        try:
            import lightgbm as lgb  # type: ignore[import-untyped]

            use_lgbm = True
        except ImportError:
            use_lgbm = False

    if not use_lgbm:
        import xgboost as xgb

    x_tr = x_tab[train_idx].astype(np.float32)
    x_ev = x_tab[eval_idx].astype(np.float32)
    y_tr_all = y_mat[train_idx]
    m_tr_all = obs_mask[train_idx]

    n_ev = len(eval_idx)
    n_drugs = y_mat.shape[1]
    preds = np.zeros((n_ev, n_drugs), dtype=np.float32)

    for d in range(n_drugs):
        valid = m_tr_all[:, d]
        n_obs = int(valid.sum())
        if n_obs < 20:
            mean_val = float(y_tr_all[valid, d].mean()) if n_obs > 0 else 0.0
            preds[:, d] = mean_val
            continue

        x_sub = x_tr[valid]
        y_sub = y_tr_all[valid, d].astype(np.float32)

        if use_lgbm:
            model = lgb.LGBMRegressor(
                n_estimators=160,
                learning_rate=0.035,
                num_leaves=15,
                max_depth=5,
                min_child_samples=15,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.4,
                reg_alpha=0.1,
                reg_lambda=2.0,
                random_state=seed + d,
                n_jobs=-1,
                verbose=-1,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                model.fit(x_sub, y_sub)
                preds[:, d] = model.predict(x_ev).astype(np.float32)
        else:
            model = xgb.XGBRegressor(
                n_estimators=120,
                learning_rate=0.04,
                max_depth=4,
                min_child_weight=10,
                subsample=0.8,
                colsample_bytree=0.4,
                reg_alpha=0.1,
                reg_lambda=2.0,
                tree_method="hist",
                random_state=seed + d,
                n_jobs=-1,
                verbosity=0,
            )
            model.fit(x_sub, y_sub)
            preds[:, d] = model.predict(x_ev).astype(np.float32)

    return preds, ("lightgbm" if use_lgbm else "xgboost")


# ---------------------------------------------------------------------------
# 3. Teacher Pillar C: Neural Multi-Omics + Drug-Aware Teacher (PyTorch)
# ---------------------------------------------------------------------------


class NeuralFullOmicsTeacher(nn.Module):
    """Multi-omics cell tower + Morgan/DTI drug tower with bilinear + bias readout."""

    def __init__(
        self,
        cell_in_dim: int,
        drug_feat_dim: int,
        n_drugs: int,
        hidden_dim: int = 384,
        latent_dim: int = 192,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.cell_in = nn.Sequential(
            nn.LayerNorm(cell_in_dim),
            nn.Linear(cell_in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cell_res = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cell_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.drug_proj = nn.Sequential(
            nn.LayerNorm(drug_feat_dim),
            nn.Linear(drug_feat_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(latent_dim, latent_dim),
        )
        self.drug_embed = nn.Parameter(torch.randn(n_drugs, latent_dim) * 0.02)
        self.drug_bias = nn.Parameter(torch.zeros(n_drugs))
        self.scale = 1.0 / math.sqrt(latent_dim)

    def forward(
        self, x_cell: torch.Tensor, x_drug: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.cell_in(x_cell)
        h = h + self.cell_res(h)
        z_cell = self.cell_proj(h)  # (B, D)
        z_drug = self.drug_proj(x_drug) + self.drug_embed  # (N_drugs, D)
        logits = (z_cell @ z_drug.T) * self.scale + self.drug_bias
        return logits, z_cell


def _build_compact_drug_matrix(bundle: V2DatasetBundle, n_target_svd: int = 64) -> np.ndarray:
    """Combine Morgan FP (2048) + compact SVD of 0-hop DTI targets (64)."""
    # Drug features are cell-independent; SVD on binary drug target matrix has zero cell leakage.
    t_mat = bundle.drug_targets.astype(np.float64)
    k = min(n_target_svd, min(t_mat.shape) - 1)
    u, s, _ = np.linalg.svd(t_mat, full_matrices=False)
    t_emb = (u[:, :k] * s[:k]).astype(np.float32)
    t_std = t_emb.std(axis=0, keepdims=True)
    t_emb = np.where(t_std > 1e-6, (t_emb - t_emb.mean(axis=0, keepdims=True)) / t_std, 0.0)
    return np.concatenate([bundle.drug_morgan.astype(np.float32), t_emb.astype(np.float32)], axis=1)


def _drug_stats(
    y_mat: np.ndarray, obs_mask: np.ndarray, train_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y_tr = y_mat[train_idx]
    m_tr = obs_mask[train_idx]
    n_drugs = y_mat.shape[1]
    means = np.zeros(n_drugs, dtype=np.float32)
    stds = np.ones(n_drugs, dtype=np.float32)
    for d in range(n_drugs):
        vals = y_tr[m_tr[:, d], d]
        if vals.size >= 2:
            means[d] = float(vals.mean())
            stds[d] = max(float(vals.std(ddof=1)), 0.025)
        elif vals.size == 1:
            means[d] = float(vals[0])
            stds[d] = 0.05
    return means, stds


def _balanced_supervised_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    drug_std: torch.Tensor,
) -> torch.Tensor:
    """Raw 1-AUC Huber + per-drug scale-balanced Huber so targeted drugs get equal signal."""
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    raw_huber = (F.huber_loss(pred, target, delta=0.1, reduction="none") * m).sum() / denom
    norm_diff = (pred - target) / drug_std.unsqueeze(0)
    norm_huber = (
        F.huber_loss(norm_diff, torch.zeros_like(norm_diff), delta=1.5, reduction="none") * m
    ).sum() / denom
    return raw_huber + 0.15 * norm_huber


def _listwise_kl_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Per-cell softmax KL divergence aligning top-drug prioritization."""
    if mask is not None:
        neg_inf = torch.tensor(-1e4, device=pred.device, dtype=pred.dtype)
        p_logits = torch.where(mask, pred / temperature, neg_inf)
        t_logits = torch.where(mask, target / temperature, neg_inf)
    else:
        p_logits = pred / temperature
        t_logits = target / temperature
    log_p = F.log_softmax(p_logits, dim=-1)
    q = F.softmax(t_logits, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean")
    return kl


def _quick_per_drug_scc(
    pred: np.ndarray, y_mat: np.ndarray, obs_mask: np.ndarray, idx: np.ndarray
) -> float:
    """Fast mean per-drug Spearman correlation for early stopping."""
    from scipy import stats

    y_sub = y_mat[idx]
    m_sub = obs_mask[idx]
    sccs: list[float] = []
    for d in range(pred.shape[1]):
        v = m_sub[:, d]
        if int(v.sum()) < 8:
            continue
        yt = y_sub[v, d]
        yp = pred[v, d]
        if np.std(yt) == 0.0:
            continue
        if np.std(yp) == 0.0:
            sccs.append(0.0)
        else:
            val = float(stats.spearmanr(yt, yp).statistic)
            sccs.append(0.0 if not np.isfinite(val) else val)
    return float(np.mean(sccs)) if sccs else 0.0


def fit_predict_neural_teacher(
    x_cell: np.ndarray,
    x_drug: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_indices: list[np.ndarray],
    *,
    device: torch.device,
    seed: int = 42,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 2e-2,
) -> list[np.ndarray]:
    """Train NeuralFullOmicsTeacher on train_idx with early stopping on val_idx."""
    _seed_everything(seed)
    drug_means, drug_stds = _drug_stats(y_mat, obs_mask, train_idx)

    model = NeuralFullOmicsTeacher(
        cell_in_dim=x_cell.shape[1],
        drug_feat_dim=x_drug.shape[1],
        n_drugs=y_mat.shape[1],
    ).to(device)
    with torch.no_grad():
        model.drug_bias.copy_(torch.from_numpy(drug_means).to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_tr_t = torch.from_numpy(x_cell[train_idx]).to(device)
    y_tr_clean = np.nan_to_num(y_mat[train_idx], nan=0.0).astype(np.float32)
    y_tr_t = torch.from_numpy(y_tr_clean).to(device)
    m_tr_t = torch.from_numpy(obs_mask[train_idx]).to(device)
    x_drug_t = torch.from_numpy(x_drug).to(device)
    d_std_t = torch.from_numpy(drug_stds).to(device)
    x_val_t = torch.from_numpy(x_cell[val_idx]).to(device)

    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    patience = 22
    no_improve = 0
    n_tr = len(train_idx)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            b = perm[start : start + batch_size]
            pred, _ = model(x_tr_t[b], x_drug_t)
            loss_sup = _balanced_supervised_loss(pred, y_tr_t[b], m_tr_t[b], d_std_t)
            loss_rank = _listwise_kl_loss(pred, y_tr_t[b], m_tr_t[b], temperature=0.05)
            loss = loss_sup + 0.05 * loss_rank
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_pred, _ = model(x_val_t, x_drug_t)
            val_np = val_pred.cpu().numpy()
            score = _quick_per_drug_scc(val_np, y_mat, obs_mask, val_idx)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 3
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for idx in eval_indices:
            p, _ = model(torch.from_numpy(x_cell[idx]).to(device), x_drug_t)
            outputs.append(p.cpu().numpy().astype(np.float32))
    return outputs


# ---------------------------------------------------------------------------
# 4. Inner 5-Fold OOF Super-Teacher Builder (Zero Leakage)
# ---------------------------------------------------------------------------


def _fit_simplex_weights(
    oof_list: list[np.ndarray], y_tr: np.ndarray, m_tr: np.ndarray, drug_stds: np.ndarray
) -> np.ndarray:
    """Find non-negative simplex weights minimizing scale-balanced OOF MSE."""
    k = len(oof_list)
    if k == 1:
        return np.asarray([1.0], dtype=np.float64)

    # Flatten observed entries normalized by drug_std
    inv_std = 1.0 / drug_stds[None, :]
    y_flat = (y_tr * inv_std)[m_tr].astype(np.float64)
    p_mat = np.stack([(arr * inv_std)[m_tr].astype(np.float64) for arr in oof_list], axis=1)

    def obj(w: np.ndarray) -> float:
        diff = p_mat @ w - y_flat
        return float(np.mean(diff**2))

    res = minimize(
        obj,
        x0=np.ones(k, dtype=np.float64) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / max(float(w.sum()), 1e-8)
    return w


def build_oof_super_teacher(
    bundle: V2DatasetBundle,
    fold_feats: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    device: torch.device,
    seed: int = 42,
    n_inner_folds: int = 5,
    mlp_epochs: int = 120,
    gbdt_backend: str = "auto",
) -> dict[str, Any]:
    """Run Inner GroupKFold OOF for Ridge + GBDT + Neural MLP and stack Super-Teacher."""
    n_tr = len(train_idx)
    n_val = len(val_idx)
    n_test = len(test_idx)
    n_drugs = len(bundle.drug_ids)

    x_kernel = _build_kernel_feature_matrix(
        fold_feats["x_teacher_full_ge"],
        fold_feats["cnv_pca"],
        bundle.panel_mu,
        bundle.lineage_onehot,
    )
    x_tab = fold_feats["x_teacher_tab"]
    x_neural = fold_feats["x_teacher_neural"]
    x_drug = _build_compact_drug_matrix(bundle)

    groups_tr = np.asarray([bundle.cell_source_groups[i] for i in train_idx])
    gkf = GroupKFold(n_splits=min(n_inner_folds, len(set(groups_tr.tolist()))))

    oof_ridge = np.zeros((n_tr, n_drugs), dtype=np.float32)
    oof_gbdt = np.zeros((n_tr, n_drugs), dtype=np.float32)
    oof_mlp = np.zeros((n_tr, n_drugs), dtype=np.float32)

    val_ridge_acc = np.zeros((n_val, n_drugs), dtype=np.float32)
    test_ridge_acc = np.zeros((n_test, n_drugs), dtype=np.float32)
    val_gbdt_acc = np.zeros((n_val, n_drugs), dtype=np.float32)
    test_gbdt_acc = np.zeros((n_test, n_drugs), dtype=np.float32)
    val_mlp_acc = np.zeros((n_val, n_drugs), dtype=np.float32)
    test_mlp_acc = np.zeros((n_test, n_drugs), dtype=np.float32)

    gbdt_used = gbdt_backend
    n_splits_actual = 0

    for inner_i, (in_tr_rel, in_va_rel) in enumerate(gkf.split(train_idx, groups=groups_tr)):
        n_splits_actual += 1
        in_tr = train_idx[in_tr_rel]
        in_va = train_idx[in_va_rel]
        eval_concat = np.concatenate([in_va, val_idx, test_idx])

        # 1. Dual-Kernel Ridge
        p_r = fit_predict_dual_ridge(x_kernel, bundle.y_matrix, bundle.obs_mask, in_tr, eval_concat)
        oof_ridge[in_va_rel] = p_r[: len(in_va)]
        val_ridge_acc += p_r[len(in_va) : len(in_va) + n_val]
        test_ridge_acc += p_r[len(in_va) + n_val :]

        # 2. Per-Drug GBDT
        p_g, gbdt_used = fit_predict_per_drug_gbdt(
            x_tab,
            bundle.y_matrix,
            bundle.obs_mask,
            in_tr,
            eval_concat,
            seed=seed * 100 + inner_i,
            backend=gbdt_backend,
        )
        oof_gbdt[in_va_rel] = p_g[: len(in_va)]
        val_gbdt_acc += p_g[len(in_va) : len(in_va) + n_val]
        test_gbdt_acc += p_g[len(in_va) + n_val :]

        # 3. Neural Full-Omics MLP (inner val early stopping -> zero leakage to outer val/test)
        p_m_va, p_m_val, p_m_test = fit_predict_neural_teacher(
            x_neural,
            x_drug,
            bundle.y_matrix,
            bundle.obs_mask,
            in_tr,
            in_va,
            [in_va, val_idx, test_idx],
            device=device,
            seed=seed * 100 + inner_i,
            epochs=mlp_epochs,
        )
        oof_mlp[in_va_rel] = p_m_va
        val_mlp_acc += p_m_val
        test_mlp_acc += p_m_test

    val_ridge = val_ridge_acc / n_splits_actual
    test_ridge = test_ridge_acc / n_splits_actual
    val_gbdt = val_gbdt_acc / n_splits_actual
    test_gbdt = test_gbdt_acc / n_splits_actual
    val_mlp = val_mlp_acc / n_splits_actual
    test_mlp = test_mlp_acc / n_splits_actual

    _, drug_stds = _drug_stats(bundle.y_matrix, bundle.obs_mask, train_idx)
    weights = _fit_simplex_weights(
        [oof_ridge, oof_gbdt, oof_mlp],
        bundle.y_matrix[train_idx],
        bundle.obs_mask[train_idx],
        drug_stds,
    )

    oof_super = (weights[0] * oof_ridge + weights[1] * oof_gbdt + weights[2] * oof_mlp).astype(
        np.float32
    )
    val_super = (weights[0] * val_ridge + weights[1] * val_gbdt + weights[2] * val_mlp).astype(
        np.float32
    )
    test_super = (weights[0] * test_ridge + weights[1] * test_gbdt + weights[2] * test_mlp).astype(
        np.float32
    )

    return {
        "gbdt_backend": gbdt_used,
        "stack_weights": {
            "T_Ridge_FullGE": float(weights[0]),
            "T_GBDT_FullOmics": float(weights[1]),
            "T_MLP_FullOmics": float(weights[2]),
        },
        "oof": {
            "T_Ridge_FullGE": oof_ridge,
            "T_GBDT_FullOmics": oof_gbdt,
            "T_MLP_FullOmics": oof_mlp,
            "T_Super_Teacher": oof_super,
        },
        "val": {
            "T_Ridge_FullGE": val_ridge,
            "T_GBDT_FullOmics": val_gbdt,
            "T_MLP_FullOmics": val_mlp,
            "T_Super_Teacher": val_super,
        },
        "test": {
            "T_Ridge_FullGE": test_ridge,
            "T_GBDT_FullOmics": test_gbdt,
            "T_MLP_FullOmics": test_mlp,
            "T_Super_Teacher": test_super,
        },
    }


def build_same_input_self_oof(
    x_student: np.ndarray,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    *,
    n_inner_folds: int = 5,
) -> np.ndarray:
    """Inner-OOF Ridge using ONLY the same low-cost student input (Self-KD baseline)."""
    n_tr = len(train_idx)
    n_drugs = len(bundle.drug_ids)
    groups_tr = np.asarray([bundle.cell_source_groups[i] for i in train_idx])
    gkf = GroupKFold(n_splits=min(n_inner_folds, len(set(groups_tr.tolist()))))
    x_norm = x_student / math.sqrt(max(1, x_student.shape[1]))
    oof = np.zeros((n_tr, n_drugs), dtype=np.float32)
    for in_tr_rel, in_va_rel in gkf.split(train_idx, groups=groups_tr):
        oof[in_va_rel] = fit_predict_dual_ridge(
            x_norm, bundle.y_matrix, bundle.obs_mask, train_idx[in_tr_rel], train_idx[in_va_rel]
        )
    return oof


# ---------------------------------------------------------------------------
# 5. Lightweight Edge Student & OOF-PKD Probe Trainer
# ---------------------------------------------------------------------------


class EdgeBottleneckStudent(nn.Module):
    """Zero-GNN, zero-FM ultra-lightweight edge student (~0.38M–0.55M deploy params)."""

    def __init__(
        self,
        in_dim: int,
        n_drugs: int,
        manifold_dim: int = 64,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_block = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.bottleneck = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.GELU(),
        )
        # Edge-deployed drug interaction table (single matmul for all 286 drugs!)
        self.drug_head = nn.Linear(latent_dim, n_drugs)
        # Training-only biological manifold reconstruction head (pruned at deployment)
        self.manifold_head = nn.Linear(latent_dim, manifold_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_block(x)
        h = h + self.res_block(h)
        z = self.bottleneck(h)
        preds = self.drug_head(z)
        manifold = self.manifold_head(z)
        return preds, z, manifold

    def count_deploy_params(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        aux = sum(p.numel() for p in self.manifold_head.parameters())
        return int(total - aux)


def _rkd_similarity_loss(z_student: torch.Tensor, z_teacher: torch.Tensor) -> torch.Tensor:
    """Rotation-invariant relational KD matching pairwise cell-cell cosine similarity."""
    zs = F.normalize(z_student, p=2, dim=-1)
    zt = F.normalize(z_teacher, p=2, dim=-1)
    sim_s = zs @ zs.T
    sim_t = zt @ zt.T
    return F.smooth_l1_loss(sim_s, sim_t)


def train_student_condition(
    x_student: np.ndarray,
    bundle: V2DatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    condition: str,
    teacher_oof: np.ndarray | None = None,
    teacher_manifold: np.ndarray | None = None,
    device: torch.device,
    seed: int = 42,
    epochs: int = 160,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Train one student condition and return (val_pred, test_pred, deploy_params).

    Supported conditions:
      - ``Scratch``: observed 1-AUC supervision only
      - ``Self_KD``: observed supervision + same-input OOF response KD
      - ``OOF_KD_Resp``: observed supervision + privileged Super-Teacher dense OOF response KD
      - ``OOF_KD_Full``: response + listwise ranking + manifold reconstruction + RKD similarity
      - ``Shuffled_Teacher``: identical to OOF_KD_Full but with row-permuted teacher targets
    """
    _seed_everything(seed)
    drug_means, drug_stds = _drug_stats(bundle.y_matrix, bundle.obs_mask, train_idx)
    manifold_dim = teacher_manifold.shape[1] if teacher_manifold is not None else 64

    model = EdgeBottleneckStudent(
        in_dim=x_student.shape[1],
        n_drugs=len(bundle.drug_ids),
        manifold_dim=manifold_dim,
    ).to(device)
    with torch.no_grad():
        model.drug_head.bias.copy_(torch.from_numpy(drug_means).to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_tr_t = torch.from_numpy(x_student[train_idx]).to(device)
    y_tr_clean = np.nan_to_num(bundle.y_matrix[train_idx], nan=0.0).astype(np.float32)
    y_tr_t = torch.from_numpy(y_tr_clean).to(device)
    m_tr_t = torch.from_numpy(bundle.obs_mask[train_idx]).to(device)
    d_std_t = torch.from_numpy(drug_stds).to(device)
    d_mean_t = torch.from_numpy(drug_means).to(device)

    x_val_t = torch.from_numpy(x_student[val_idx]).to(device)
    x_test_t = torch.from_numpy(x_student[test_idx]).to(device)

    t_oof_t: torch.Tensor | None = None
    t_man_t: torch.Tensor | None = None
    t_prof_t: torch.Tensor | None = None

    if teacher_oof is not None:
        t_oof_use = teacher_oof.copy()
        t_man_use = teacher_manifold.copy() if teacher_manifold is not None else None
        if condition == "Shuffled_Teacher":
            rng = np.random.default_rng(seed + 99991)
            perm_rows = rng.permutation(len(train_idx))
            t_oof_use = t_oof_use[perm_rows]
            if t_man_use is not None:
                t_man_use = t_man_use[perm_rows]
        t_oof_t = torch.from_numpy(t_oof_use.astype(np.float32)).to(device)
        # Standardized teacher pharmacological profile for RKD similarity
        t_prof_t = (t_oof_t - d_mean_t.unsqueeze(0)) / d_std_t.unsqueeze(0)
        if t_man_use is not None:
            t_man_t = torch.from_numpy(t_man_use.astype(np.float32)).to(device)

    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    patience = 28
    no_improve = 0
    n_tr = len(train_idx)
    ones_mask = torch.ones((1, len(bundle.drug_ids)), dtype=torch.bool, device=device)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            b = perm[start : start + batch_size]
            pred, z_s, man_pred = model(x_tr_t[b])

            loss_sup = _balanced_supervised_loss(pred, y_tr_t[b], m_tr_t[b], d_std_t)

            if condition == "Scratch":
                loss = loss_sup
            elif condition in ("Self_KD", "OOF_KD_Resp"):
                assert t_oof_t is not None
                loss_resp = _balanced_supervised_loss(
                    pred, t_oof_t[b], ones_mask.expand_as(pred), d_std_t
                )
                loss = 0.35 * loss_sup + 0.65 * loss_resp
            elif condition in ("OOF_KD_Full", "Shuffled_Teacher"):
                assert t_oof_t is not None and t_prof_t is not None
                loss_resp = _balanced_supervised_loss(
                    pred, t_oof_t[b], ones_mask.expand_as(pred), d_std_t
                )
                loss_rank = _listwise_kl_loss(pred, t_oof_t[b], mask=None, temperature=0.05)
                loss_rkd = _rkd_similarity_loss(z_s, t_prof_t[b])
                loss_man = (
                    F.smooth_l1_loss(man_pred, t_man_t[b])
                    if t_man_t is not None
                    else torch.tensor(0.0, device=device)
                )
                loss = (
                    0.30 * loss_sup
                    + 0.70 * loss_resp
                    + 0.06 * loss_rank
                    + 0.15 * loss_rkd
                    + 0.08 * loss_man
                )
            else:
                raise ValueError(f"Unknown condition: {condition}")

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                v_pred, _, _ = model(x_val_t)
            score = _quick_per_drug_scc(
                v_pred.cpu().numpy(), bundle.y_matrix, bundle.obs_mask, val_idx
            )
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 3
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    with torch.no_grad():
        val_pred = model(x_val_t)[0].cpu().numpy().astype(np.float32)
        test_pred = model(x_test_t)[0].cpu().numpy().astype(np.float32)
    return val_pred, test_pred, model.count_deploy_params()


# ---------------------------------------------------------------------------
# 6. Full 5-Fold Stage 1 Orchestrator
# ---------------------------------------------------------------------------


def _matrix_to_pair_frame(
    bundle: V2DatasetBundle, cell_indices: np.ndarray, pred_matrix: np.ndarray
) -> pd.DataFrame:
    """Convert dense (n_eval_cells, n_drugs) predictions into observed pair DataFrame."""
    cell_set = set(cell_indices.tolist())
    pos_map = {int(c): pos for pos, c in enumerate(cell_indices.tolist())}
    sub = bundle.pairs[bundle.pairs["cell_idx"].isin(cell_set)].copy()
    rows = sub["cell_idx"].map(pos_map).to_numpy(dtype=np.int64)
    cols = sub["drug_idx"].to_numpy(dtype=np.int64)
    sub["y_true"] = sub["y_auc"].astype(np.float64)
    sub["y_pred"] = pred_matrix[rows, cols].astype(np.float64)
    return sub[
        ["cell_line_uid", "compound_uid", "drug_name", "oncotree_lineage", "y_true", "y_pred"]
    ]


def _compact_metrics(eval_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in eval_dict.items() if k not in ("per_drug_detail", "per_cell_detail")}


@dataclass
class Stage1ProbeConfig:
    processed_dir: str = "data/processed"
    split_path: str = "data/splits/p1_lco_s0.json"
    out_dir: str = "experiments/v2/stage1"
    seed: int = 20261214
    n_inner_folds: int = 5
    teacher_mlp_epochs: int = 120
    student_epochs: int = 160
    rna_k_list: tuple[int, ...] = (64, 128, 512)
    manifold_dim: int = 64
    gbdt_backend: str = "auto"
    folds: tuple[int, ...] = (0, 1, 2, 3, 4)


def run_stage1_probe(cfg: Stage1ProbeConfig) -> dict[str, Any]:
    """Execute full 5-fold Stage 1 probe with atomic per-fold persistence."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(cfg.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    fold_cache_dir = out_root / "folds"
    fold_cache_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_v2_bundle(cfg.processed_dir, eligible_only=True)
    folds = load_lco_fold_indices(bundle, cfg.split_path)
    selected_folds = [f for f in folds if f["fold"] in cfg.folds]

    model_names: list[str] = [
        "Baseline_DrugMean",
        "T_Ridge_FullGE",
        "T_GBDT_FullOmics",
        "T_MLP_FullOmics",
        "T_Super_Teacher",
    ]
    tiers = ["S0_DNA_Only"] + [
        (f"S1_RNA_{k}" if k <= 128 else f"S2_RNA_{k}") for k in cfg.rna_k_list
    ]
    conditions = ["Scratch", "Self_KD", "OOF_KD_Resp", "OOF_KD_Full", "Shuffled_Teacher"]
    for tier in tiers:
        for cond in conditions:
            model_names.append(f"{tier}__{cond}")

    pooled_frames: dict[str, list[pd.DataFrame]] = {name: [] for name in model_names}
    per_fold_metrics: dict[str, list[dict[str, Any]]] = {name: [] for name in model_names}
    fold_stack_weights: list[dict[str, float]] = []
    student_param_counts: dict[str, int] = {}
    gbdt_backend_used = cfg.gbdt_backend

    for fold_info in selected_folds:
        f_id = int(fold_info["fold"])
        fold_npz = fold_cache_dir / f"fold{f_id}_preds.npz"
        fold_meta_path = fold_cache_dir / f"fold{f_id}_meta.json"
        tr_idx = fold_info["train"]
        va_idx = fold_info["val"]
        te_idx = fold_info["test"]

        if fold_npz.is_file() and fold_meta_path.is_file():
            print(f"[Stage1] Loading cached fold {f_id} from {fold_npz}")
            cached_arrs = np.load(fold_npz)
            cached_meta = json.loads(fold_meta_path.read_text(encoding="utf-8"))
            fold_test_preds = {
                name: cached_arrs[name] for name in model_names if name in cached_arrs.files
            }
            fold_stack_weights.append(cached_meta["stack_weights"])
            student_param_counts.update(cached_meta["student_param_counts"])
            gbdt_backend_used = cached_meta.get("gbdt_backend", gbdt_backend_used)
        else:
            f_start = time.time()
            print(
                f"[Stage1] Running fold {f_id}: "
                f"train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)} on {device}"
            )
            fold_feats = build_fold_features(bundle, tr_idx, rna_k_list=cfg.rna_k_list)
            fold_test_preds = {}

            # Naive per-drug mean baseline
            drug_means, _ = _drug_stats(bundle.y_matrix, bundle.obs_mask, tr_idx)
            fold_test_preds["Baseline_DrugMean"] = np.broadcast_to(
                drug_means[None, :], (len(te_idx), len(bundle.drug_ids))
            ).astype(np.float32)

            # Super-Teacher via Inner 5-Fold OOF
            teacher_out = build_oof_super_teacher(
                bundle,
                fold_feats,
                tr_idx,
                va_idx,
                te_idx,
                device=device,
                seed=cfg.seed + f_id * 17,
                n_inner_folds=cfg.n_inner_folds,
                mlp_epochs=cfg.teacher_mlp_epochs,
                gbdt_backend=cfg.gbdt_backend,
            )
            gbdt_backend_used = teacher_out["gbdt_backend"]
            fold_stack_weights.append(teacher_out["stack_weights"])
            for t_name in (
                "T_Ridge_FullGE",
                "T_GBDT_FullOmics",
                "T_MLP_FullOmics",
                "T_Super_Teacher",
            ):
                fold_test_preds[t_name] = teacher_out["test"][t_name]

            t_oof_super = teacher_out["oof"]["T_Super_Teacher"]
            t_manifold_tr = fold_feats["ge_pca"][tr_idx, : cfg.manifold_dim]

            # Student tiers × 5 conditions
            for tier_idx, tier in enumerate(tiers):
                x_s = fold_feats["student_tiers"][tier]
                self_oof = build_same_input_self_oof(
                    x_s, bundle, tr_idx, n_inner_folds=cfg.n_inner_folds
                )
                for cond_idx, cond in enumerate(conditions):
                    oof_target = self_oof if cond == "Self_KD" else t_oof_super
                    man_target = (
                        t_manifold_tr if cond in ("OOF_KD_Full", "Shuffled_Teacher") else None
                    )
                    _, te_pred, n_params = train_student_condition(
                        x_s,
                        bundle,
                        tr_idx,
                        va_idx,
                        te_idx,
                        condition=cond,
                        teacher_oof=(None if cond == "Scratch" else oof_target),
                        teacher_manifold=man_target,
                        device=device,
                        seed=cfg.seed + f_id * 1000 + tier_idx * 31 + cond_idx,
                        epochs=cfg.student_epochs,
                    )
                    key = f"{tier}__{cond}"
                    fold_test_preds[key] = te_pred
                    student_param_counts[tier] = n_params

            np.savez_compressed(fold_npz, **fold_test_preds)
            fold_meta_path.write_text(
                json.dumps(
                    {
                        "fold": f_id,
                        "n_train": int(len(tr_idx)),
                        "n_val": int(len(va_idx)),
                        "n_test": int(len(te_idx)),
                        "gbdt_backend": gbdt_backend_used,
                        "stack_weights": teacher_out["stack_weights"],
                        "student_param_counts": student_param_counts,
                        "elapsed_s": round(time.time() - f_start, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[Stage1] Fold {f_id} finished in {time.time() - f_start:.1f}s")

        # Evaluate each model on this fold's test split
        for name in model_names:
            pair_df = _matrix_to_pair_frame(bundle, te_idx, fold_test_preds[name])
            pair_df["fold"] = f_id
            pooled_frames[name].append(pair_df)
            ev = evaluate_predictions(pair_df)
            per_fold_metrics[name].append(_compact_metrics(ev))

    # Aggregate 5-fold mean ± SD and pooled full-OOF test evaluation
    summary_models: dict[str, Any] = {}
    pooled_evals: dict[str, dict[str, Any]] = {}
    for name in model_names:
        pooled_df = pd.concat(pooled_frames[name], ignore_index=True)
        ev_pooled = evaluate_predictions(pooled_df)
        pooled_evals[name] = ev_pooled
        fold_rows = per_fold_metrics[name]
        agg: dict[str, Any] = {
            "pooled": _compact_metrics(ev_pooled),
            "fold_mean": {},
            "fold_sd": {},
        }
        for metric_k in (
            "per_drug_scc",
            "per_drug_pcc",
            "per_cell_ndcg5",
            "per_cell_ndcg10",
            "per_cell_hit5",
            "per_cell_scc",
            "global_rmse",
            "global_r2",
            "n_constant_pred_drugs",
        ):
            vals = [float(r[metric_k]) for r in fold_rows]
            agg["fold_mean"][metric_k] = float(np.mean(vals))
            agg["fold_sd"][metric_k] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_models[name] = agg

    # Compute key G0 paired comparisons on pooled non-overlapping test predictions
    teacher_eval = pooled_evals["T_Super_Teacher"]
    teacher_scc = teacher_eval["per_drug_scc"]
    teacher_ndcg5 = teacher_eval["per_cell_ndcg5"]

    comparisons: dict[str, Any] = {}
    for tier in tiers:
        ev_scratch = pooled_evals[f"{tier}__Scratch"]
        ev_self = pooled_evals[f"{tier}__Self_KD"]
        ev_resp = pooled_evals[f"{tier}__OOF_KD_Resp"]
        ev_full = pooled_evals[f"{tier}__OOF_KD_Full"]
        ev_shuf = pooled_evals[f"{tier}__Shuffled_Teacher"]

        comparisons[tier] = {
            "deploy_params": student_param_counts.get(tier, 0),
            "teacher_gap_vs_scratch_scc": paired_comparison(
                teacher_eval, ev_scratch, level="drug", metric="scc"
            ),
            "kd_full_vs_scratch_scc": paired_comparison(
                ev_full, ev_scratch, level="drug", metric="scc"
            ),
            "kd_full_vs_scratch_ndcg5": paired_comparison(
                ev_full, ev_scratch, level="cell", metric="ndcg5"
            ),
            "kd_resp_vs_scratch_scc": paired_comparison(
                ev_resp, ev_scratch, level="drug", metric="scc"
            ),
            "kd_full_vs_self_kd_scc": paired_comparison(
                ev_full, ev_self, level="drug", metric="scc"
            ),
            "kd_full_vs_shuffled_scc": paired_comparison(
                ev_full, ev_shuf, level="drug", metric="scc"
            ),
            "retention_scratch_scc_pct": float(100.0 * ev_scratch["per_drug_scc"] / teacher_scc)
            if teacher_scc > 0
            else float("nan"),
            "retention_kd_full_scc_pct": float(100.0 * ev_full["per_drug_scc"] / teacher_scc)
            if teacher_scc > 0
            else float("nan"),
            "retention_kd_full_ndcg5_pct": float(100.0 * ev_full["per_cell_ndcg5"] / teacher_ndcg5)
            if teacher_ndcg5 > 0
            else float("nan"),
        }

    # Gate G0 automated check
    gap_s0 = comparisons["S0_DNA_Only"]["teacher_gap_vs_scratch_scc"]["delta_mean"]
    gap_s1_64 = comparisons["S1_RNA_64"]["teacher_gap_vs_scratch_scc"]["delta_mean"]
    gain_s0 = comparisons["S0_DNA_Only"]["kd_full_vs_scratch_scc"]["delta_mean"]
    gain_s1_64 = comparisons["S1_RNA_64"]["kd_full_vs_scratch_scc"]["delta_mean"]
    gain_s1_128 = comparisons["S1_RNA_128"]["kd_full_vs_scratch_scc"]["delta_mean"]
    shuf_s1_64 = comparisons["S1_RNA_64"]["kd_full_vs_shuffled_scc"]["delta_mean"]
    shuf_s1_128 = comparisons["S1_RNA_128"]["kd_full_vs_shuffled_scc"]["delta_mean"]

    g0_teacher_gap_ok = bool(gap_s0 > 0.05 and gap_s1_64 > 0.02)
    g0_kd_gain_ok = bool(max(gain_s0, gain_s1_64, gain_s1_128) > 0.005)
    g0_neg_ctrl_ok = bool(max(shuf_s1_64, shuf_s1_128) > 0.005)

    result = {
        "config": asdict(cfg),
        "runtime": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gbdt_backend": gbdt_backend_used,
            "total_elapsed_s": round(time.time() - t0, 2),
        },
        "dataset_summary": {
            "n_cells": len(bundle.cell_ids),
            "n_drugs": len(bundle.drug_ids),
            "n_pairs": int(len(bundle.pairs)),
            "n_panel_genes": len(bundle.panel_genes),
            "n_lineages": len(bundle.lineage_names),
            "folds_run": [int(f["fold"]) for f in selected_folds],
        },
        "stack_weights_per_fold": fold_stack_weights,
        "models": summary_models,
        "comparisons": comparisons,
        "gate_g0": {
            "teacher_gap_confirmed": g0_teacher_gap_ok,
            "kd_positive_net_gain": g0_kd_gain_ok,
            "beats_shuffled_negative_control": g0_neg_ctrl_ok,
            "passed": bool(g0_teacher_gap_ok and g0_kd_gain_ok and g0_neg_ctrl_ok),
        },
    }

    summary_path = out_root / "stage1_summary.json"
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage1] Saved summary to {summary_path} (G0 passed={result['gate_g0']['passed']})")
    return result
