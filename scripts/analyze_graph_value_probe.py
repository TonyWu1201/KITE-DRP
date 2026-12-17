#!/usr/bin/env python
"""Tier-0：判断“是否值得改图结构”。

两个探针，全部只用训练折拟合、验证折评估：

1. 低秩双线性 adapter（P1 latent）：
   ``r = y - p1 ≈ b + w_d·z_drug + w_c·z_cell + Σ_r (u_r·z_drug)(v_r·z_cell)``
   对 LDO 未见药物也能泛化，因为 z_drug 由药物特征编码得到。
   同时跑 full residual 和 within-drug centered residual。

2. 图特征 probe：
   用根节点 / 根-邻居特征 + 图元数据，ridge / HGB 预测 residual；
   对比 root、root+neighbor、metadata、all 四种特征集。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.analyze_dgraph_attribution import (  # noqa: E402
    _build_dynamic_bundle,
    _load_config,
    _prepare_shared,
)

from kite_drp.common.paths import REPO_ROOT  # noqa: E402
from kite_drp.eval.metrics import per_drug_metrics, regression_metrics  # noqa: E402
from kite_drp.train.data import make_loader  # noqa: E402
from kite_drp.train.engine import move_batch, resolve_device  # noqa: E402
from kite_drp.train.teacher_train import _build_model  # noqa: E402

# ---------------------------------------------------------------------------
# P1 推理
# ---------------------------------------------------------------------------


@torch.no_grad()
def _predict_latents(
    model: nn.Module,
    loader,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    chunks: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
            "row_index",
            "cell_idx",
            "drug_idx",
            "y_true",
            "y_pred",
            "z_drug",
            "z_cell",
            "label_mask",
        )
    }
    model.eval()
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        n = int(batch.y.size(0))
        chunks["row_index"].append(batch.row_index.cpu().numpy())
        chunks["cell_idx"].append(batch.cell_idx.cpu().numpy())
        chunks["drug_idx"].append(batch.drug_idx.cpu().numpy())
        chunks["y_true"].append(batch.y.float().cpu().numpy())
        chunks["y_pred"].append(output.y_hat.float().cpu().numpy())
        chunks["z_drug"].append(output.z_drug.float().cpu().numpy().astype(np.float32))
        chunks["z_cell"].append(output.z_cell.float().cpu().numpy().astype(np.float32))
        chunks["label_mask"].append(
            batch.label_mask.cpu().numpy().astype(bool)
            if batch.label_mask is not None
            else np.ones(n, dtype=bool)
        )
    return {key: np.concatenate(value, axis=0) for key, value in chunks.items()}


def _frame_from_predictions(pred: dict[str, np.ndarray], base) -> pd.DataFrame:
    mask = pred["label_mask"].astype(bool)
    row_index = pred["row_index"][mask]
    frame = pd.DataFrame(
        {
            "row_index": row_index,
            "cell_idx": pred["cell_idx"][mask],
            "drug_idx": pred["drug_idx"][mask],
            "y_true": pred["y_true"][mask],
            "y_pred": pred["y_pred"][mask],
            "compound_uid": base.pairs.iloc[row_index]["compound_uid"].to_numpy(),
            "cell_line_uid": base.pairs.iloc[row_index]["cell_line_uid"].to_numpy(),
        }
    )
    frame["residual"] = frame["y_true"] - frame["y_pred"]
    frame["residual_center"] = frame["residual"] - frame.groupby("drug_idx")["residual"].transform(
        "mean"
    )
    frame["residual_interaction"] = (
        frame["residual"]
        - frame.groupby("drug_idx")["residual"].transform("mean")
        - frame.groupby("cell_idx")["residual"].transform("mean")
        + frame["residual"].mean()
    )
    return frame


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------


def _per_drug_scc(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    payload = pd.DataFrame(
        {
            "compound_uid": frame["compound_uid"].to_numpy(),
            "y_true": np.asarray(y_true, dtype=np.float64),
            "y_pred": np.asarray(y_pred, dtype=np.float64),
        }
    )
    return float(per_drug_metrics(payload)["scc_mean"])


def _paired_delta(frame: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    base = pd.DataFrame(per_drug_metrics(frame.assign(y_pred=frame["y_pred"].to_numpy()))["drugs"])[
        ["compound_uid", "scc"]
    ]
    cand = pd.DataFrame(per_drug_metrics(frame.assign(y_pred=pred))["drugs"])[
        ["compound_uid", "scc"]
    ]
    merged = base.merge(cand, on="compound_uid", suffixes=("_base", "_cand"))
    merged = merged[
        np.isfinite(merged["scc_base"].to_numpy(dtype=np.float64))
        & np.isfinite(merged["scc_cand"].to_numpy(dtype=np.float64))
    ]
    delta = (merged["scc_cand"] - merged["scc_base"]).to_numpy(dtype=np.float64)
    if delta.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p": float("nan"),
            "wilcoxon_p": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_improved": 0,
            "n_worse": 0,
            "n_tied": 0,
            "n": 0,
        }
    p_value = float("nan")
    wilcoxon_p = float("nan")
    if delta.size >= 2 and np.std(delta) > 0:
        p_value = float(
            stats.ttest_rel(
                merged["scc_cand"].to_numpy(dtype=np.float64),
                merged["scc_base"].to_numpy(dtype=np.float64),
            ).pvalue
        )
        try:
            wilcoxon_p = float(
                stats.wilcoxon(
                    merged["scc_cand"].to_numpy(dtype=np.float64),
                    merged["scc_base"].to_numpy(dtype=np.float64),
                ).pvalue
            )
        except ValueError:
            wilcoxon_p = float("nan")
    rng = np.random.default_rng(0)
    boots = np.empty(2000, dtype=np.float64)
    for index in range(boots.size):
        boots[index] = rng.choice(delta, size=delta.size, replace=True).mean()
    return {
        "mean": float(np.mean(delta)),
        "median": float(np.median(delta)),
        "p": p_value,
        "wilcoxon_p": wilcoxon_p,
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_improved": int((delta > 0).sum()),
        "n_worse": int((delta < 0).sum()),
        "n_tied": int((delta == 0).sum()),
        "n": int(delta.size),
    }


def _two_way_residualize(values: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=np.float64))
    residual = (
        series
        - series.groupby(frame["drug_idx"].to_numpy()).transform("mean")
        - series.groupby(frame["cell_idx"].to_numpy()).transform("mean")
        + series.mean()
    )
    return residual.to_numpy(dtype=np.float64)


def _evaluate(
    frame: pd.DataFrame,
    pred: np.ndarray,
    *,
    target: np.ndarray | None = None,
    interaction_target: np.ndarray | None = None,
) -> dict[str, Any]:
    y = frame["y_true"].to_numpy(dtype=np.float64)
    p1 = frame["y_pred"].to_numpy(dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    y_hat = p1 + pred
    pred_interaction = _two_way_residualize(pred, frame)
    y_hat_interaction = p1 + pred_interaction
    result: dict[str, Any] = {
        "r2": float(regression_metrics(y, y_hat)["r2"]),
        "scc": float(regression_metrics(y, y_hat)["scc"]),
        "per_drug_scc": _per_drug_scc(frame, y, y_hat),
        "delta_scc": _paired_delta(frame, y_hat),
        "interaction_per_drug_scc": _per_drug_scc(frame, y, y_hat_interaction),
        "interaction_delta_scc": _paired_delta(frame, y_hat_interaction),
    }
    if target is not None:
        target = np.asarray(target, dtype=np.float64)
        result["residual_r2"] = float(regression_metrics(target, pred)["r2"])
        result["residual_scc"] = float(regression_metrics(target, pred)["scc"])
        result["residual_per_drug_scc"] = _per_drug_scc(frame, target, pred)
    if interaction_target is not None:
        interaction_target = np.asarray(interaction_target, dtype=np.float64)
        result["interaction_residual_r2"] = float(
            regression_metrics(interaction_target, pred_interaction)["r2"]
        )
        result["interaction_residual_scc"] = float(
            regression_metrics(interaction_target, pred_interaction)["scc"]
        )
        result["interaction_residual_per_drug_scc"] = _per_drug_scc(
            frame, interaction_target, pred_interaction
        )
    return result


def _target_values(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name == "full":
        return frame["residual"].to_numpy(dtype=np.float64)
    if name == "centered":
        return frame["residual_center"].to_numpy(dtype=np.float64)
    if name == "interaction":
        return frame["residual_interaction"].to_numpy(dtype=np.float64)
    raise KeyError(name)


# ---------------------------------------------------------------------------
# 低秩双线性 adapter
# ---------------------------------------------------------------------------


class _BilinearAdapter(nn.Module):
    def __init__(self, d_model: int, rank: int, *, use_biases: bool = True) -> None:
        super().__init__()
        self.rank = int(rank)
        self.use_biases = bool(use_biases)
        self.bias = nn.Parameter(torch.zeros(1))
        if self.use_biases:
            self.d_bias = nn.Linear(d_model, 1)
            self.c_bias = nn.Linear(d_model, 1)
            nn.init.zeros_(self.d_bias.weight)
            nn.init.zeros_(self.d_bias.bias)
            nn.init.zeros_(self.c_bias.weight)
            nn.init.zeros_(self.c_bias.bias)
        else:
            self.d_bias = None
            self.c_bias = None
        if self.rank > 0:
            self.u = nn.Linear(d_model, self.rank, bias=False)
            self.v = nn.Linear(d_model, self.rank, bias=False)
            nn.init.normal_(self.u.weight, std=0.01)
            nn.init.normal_(self.v.weight, std=0.01)
        else:
            self.u = None
            self.v = None

    def forward(self, z_drug: torch.Tensor, z_cell: torch.Tensor) -> torch.Tensor:
        out = self.bias
        if self.use_biases and self.d_bias is not None and self.c_bias is not None:
            out = out + self.d_bias(z_drug).squeeze(-1) + self.c_bias(z_cell).squeeze(-1)
        if self.u is not None and self.v is not None:
            out = out + (self.u(z_drug) * self.v(z_cell)).sum(dim=-1)
        return out


def _fit_bilinear(
    z_drug_train: np.ndarray,
    z_cell_train: np.ndarray,
    target_train: np.ndarray,
    drug_train: np.ndarray,
    z_drug_val: np.ndarray,
    z_cell_val: np.ndarray,
    *,
    rank: int,
    use_biases: bool,
    device: torch.device,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = int(len(target_train))
    rng = np.random.default_rng(seed)
    unique_drugs = np.unique(drug_train)
    if unique_drugs.size >= 10:
        n_hold_drugs = max(1, int(0.1 * unique_drugs.size))
        hold_drugs = rng.choice(unique_drugs, size=n_hold_drugs, replace=False)
        hold_mask = np.isin(drug_train, hold_drugs)
        hold = np.flatnonzero(hold_mask)
        train = np.flatnonzero(~hold_mask)
    else:
        order = rng.permutation(n)
        n_hold = max(1, int(0.1 * n))
        hold = order[:n_hold]
        train = order[n_hold:]
        hold_drugs = np.array([], dtype=np.int64)
    if train.size == 0:
        raise ValueError("bilinear adapter 没有训练样本")

    zd = torch.from_numpy(z_drug_train).to(device)
    zc = torch.from_numpy(z_cell_train).to(device)
    r = torch.from_numpy(target_train.astype(np.float32)).to(device)
    zd_va = torch.from_numpy(z_drug_val).to(device)
    zc_va = torch.from_numpy(z_cell_val).to(device)

    model = _BilinearAdapter(int(zd.size(1)), rank, use_biases=use_biases).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(max_epochs):
        model.train()
        shuffled = rng.permutation(len(train))
        total = 0.0
        count = 0
        for start in range(0, len(shuffled), batch_size):
            index = train[shuffled[start : start + batch_size]]
            idx = torch.from_numpy(index).to(device)
            pred = model(zd[idx], zc[idx])
            loss = F.mse_loss(pred, r[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        model.eval()
        with torch.no_grad():
            hold_idx = torch.from_numpy(hold).to(device)
            hold_loss = float(F.mse_loss(model(zd[hold_idx], zc[hold_idx]), r[hold_idx]))
        history.append({"epoch": epoch, "train_mse": total / max(count, 1), "hold_mse": hold_loss})
        if hold_loss < best_loss - 1e-7:
            best_loss = hold_loss
            best_epoch = epoch
            stale = 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(zd_va, zc_va).float().cpu().numpy()
    return pred, {
        "rank": int(rank),
        "use_biases": bool(use_biases),
        "best_epoch": int(best_epoch),
        "best_hold_mse": float(best_loss),
        "epochs_run": len(history),
        "n_hold_drugs": int(len(hold_drugs)),
    }


# ---------------------------------------------------------------------------
# 图特征
# ---------------------------------------------------------------------------

_ROOT_COLS = [
    "root_ge_mean",
    "root_mu_mean",
    "root_cnv_mean",
    "root_ge_std",
    "root_mu_std",
    "root_cnv_std",
    "root_ge_max",
    "root_mu_max",
    "root_cnv_max",
    "n_roots",
    "root_nonzero_frac",
]
_NBR_COLS = [
    "nbr_ge_mean",
    "nbr_mu_mean",
    "nbr_cnv_mean",
    "nbr_ge_std",
    "nbr_mu_std",
    "nbr_cnv_std",
    "wnbr_ge_mean",
    "wnbr_mu_mean",
    "wnbr_cnv_mean",
    "root_x_nbr_ge",
    "root_x_nbr_mu",
    "root_x_nbr_cnv",
    "root_minus_nbr_ge",
    "root_minus_nbr_mu",
    "root_minus_nbr_cnv",
    "n_edges",
    "n_weighted",
    "frac_weighted",
    "hop_mean",
    "edge_weight_mean",
    "edge_weight_max",
]
_META_COLS = [
    "n_nodes",
    "n_roots",
    "n_edges",
    "n_weighted",
    "frac_weighted",
    "hop_mean",
    "edge_weight_mean",
    "edge_weight_max",
    "coverage",
    "tier_ot",
    "tier_gdsc",
    "trimmed",
]
_ALL_COLS = list(dict.fromkeys(_ROOT_COLS + _NBR_COLS + _META_COLS))
_FEATURE_SETS = {
    "root": _ROOT_COLS,
    "root_neighbor": list(dict.fromkeys(_ROOT_COLS + _NBR_COLS)),
    "metadata": _META_COLS,
    "all": _ALL_COLS,
}


def _graph_features(
    frame: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    features: Any,
) -> tuple[np.ndarray, list[str]]:
    n = len(frame)
    columns = {name: index for index, name in enumerate(_ALL_COLS)}
    x = np.zeros((n, len(columns)), dtype=np.float32)

    node_ptr = np.asarray(arrays["node_ptr"], dtype=np.int64)
    node_gene = np.asarray(arrays["node_gene"], dtype=np.int64)
    node_root = np.asarray(arrays["node_root"], dtype=bool)
    node_weight = np.asarray(arrays["node_weight"], dtype=np.float32)
    node_hop = np.asarray(arrays["node_hop"], dtype=np.float32)
    edge_ptr = np.asarray(arrays["edge_ptr"], dtype=np.int64)
    edge_weight = np.asarray(arrays["edge_weight"], dtype=np.float32)
    coverage = np.asarray(arrays["coverage"], dtype=bool)
    tier = np.asarray(arrays["tier"])
    trimmed = np.asarray(arrays["trimmed"], dtype=bool)

    cell_values = frame["cell_idx"].to_numpy(dtype=np.int64)

    for drug, rows_index in frame.groupby("drug_idx", sort=False).groups.items():
        rows = np.asarray(rows_index, dtype=np.int64)
        start, end = int(node_ptr[int(drug)]), int(node_ptr[int(drug) + 1])
        n_nodes = end - start
        x[rows, columns["n_nodes"]] = float(n_nodes)
        x[rows, columns["coverage"]] = float(coverage[int(drug)])
        x[rows, columns["tier_ot"]] = float(str(tier[int(drug)]) == "ot")
        x[rows, columns["tier_gdsc"]] = float(str(tier[int(drug)]) == "gdsc_only")
        x[rows, columns["trimmed"]] = float(trimmed[int(drug)])

        edge_start, edge_end = (
            int(edge_ptr[int(drug)]),
            int(edge_ptr[int(drug) + 1]),
        )
        edge_values = edge_weight[edge_start:edge_end]
        x[rows, columns["n_edges"]] = float(edge_values.size)
        if edge_values.size:
            x[rows, columns["edge_weight_mean"]] = float(edge_values.mean())
            x[rows, columns["edge_weight_max"]] = float(edge_values.max())

        if n_nodes <= 0:
            continue
        genes = node_gene[start:end]
        root_mask = node_root[start:end]
        weights = node_weight[start:end]
        hops = node_hop[start:end]
        cells = cell_values[rows]

        x[rows, columns["n_roots"]] = float(root_mask.sum())
        x[rows, columns["hop_mean"]] = float(hops.mean())
        if root_mask.any():
            ge = features.gene_ge[np.ix_(cells, genes)]
            mu = features.gene_mu[np.ix_(cells, genes)]
            cnv = features.gene_cnv[np.ix_(cells, genes)]
            root_ge = ge[:, root_mask]
            root_mu = mu[:, root_mask]
            root_cnv = cnv[:, root_mask]
            x[rows, columns["root_ge_mean"]] = root_ge.mean(axis=1)
            x[rows, columns["root_mu_mean"]] = root_mu.mean(axis=1)
            x[rows, columns["root_cnv_mean"]] = root_cnv.mean(axis=1)
            x[rows, columns["root_ge_std"]] = root_ge.std(axis=1)
            x[rows, columns["root_mu_std"]] = root_mu.std(axis=1)
            x[rows, columns["root_cnv_std"]] = root_cnv.std(axis=1)
            x[rows, columns["root_ge_max"]] = root_ge.max(axis=1)
            x[rows, columns["root_mu_max"]] = root_mu.max(axis=1)
            x[rows, columns["root_cnv_max"]] = root_cnv.max(axis=1)
            x[rows, columns["root_nonzero_frac"]] = (
                (root_ge != 0) | (root_mu != 0) | (root_cnv != 0)
            ).mean(axis=1)
        else:
            ge = features.gene_ge[np.ix_(cells, genes)]
            mu = features.gene_mu[np.ix_(cells, genes)]
            cnv = features.gene_cnv[np.ix_(cells, genes)]

        nonroot = ~root_mask
        if nonroot.any():
            nbr_ge = ge[:, nonroot]
            nbr_mu = mu[:, nonroot]
            nbr_cnv = cnv[:, nonroot]
            x[rows, columns["nbr_ge_mean"]] = nbr_ge.mean(axis=1)
            x[rows, columns["nbr_mu_mean"]] = nbr_mu.mean(axis=1)
            x[rows, columns["nbr_cnv_mean"]] = nbr_cnv.mean(axis=1)
            x[rows, columns["nbr_ge_std"]] = nbr_ge.std(axis=1)
            x[rows, columns["nbr_mu_std"]] = nbr_mu.std(axis=1)
            x[rows, columns["nbr_cnv_std"]] = nbr_cnv.std(axis=1)

            weighted = nonroot & (weights > 0)
            x[rows, columns["n_weighted"]] = float(weighted.sum())
            x[rows, columns["frac_weighted"]] = float(weighted.mean())
            if weighted.any():
                w = weights[weighted]
                wsum = np.maximum(w.sum(), 1e-6)
                x[rows, columns["wnbr_ge_mean"]] = (ge[:, weighted] * w[None, :]).sum(axis=1) / wsum
                x[rows, columns["wnbr_mu_mean"]] = (mu[:, weighted] * w[None, :]).sum(axis=1) / wsum
                x[rows, columns["wnbr_cnv_mean"]] = (cnv[:, weighted] * w[None, :]).sum(
                    axis=1
                ) / wsum
            if root_mask.any():
                root_ge_mean = x[rows, columns["root_ge_mean"]]
                root_mu_mean = x[rows, columns["root_mu_mean"]]
                root_cnv_mean = x[rows, columns["root_cnv_mean"]]
                nbr_ge_mean = x[rows, columns["nbr_ge_mean"]]
                nbr_mu_mean = x[rows, columns["nbr_mu_mean"]]
                nbr_cnv_mean = x[rows, columns["nbr_cnv_mean"]]
                x[rows, columns["root_x_nbr_ge"]] = root_ge_mean * nbr_ge_mean
                x[rows, columns["root_x_nbr_mu"]] = root_mu_mean * nbr_mu_mean
                x[rows, columns["root_x_nbr_cnv"]] = root_cnv_mean * nbr_cnv_mean
                x[rows, columns["root_minus_nbr_ge"]] = np.abs(root_ge_mean - nbr_ge_mean)
                x[rows, columns["root_minus_nbr_mu"]] = np.abs(root_mu_mean - nbr_mu_mean)
                x[rows, columns["root_minus_nbr_cnv"]] = np.abs(root_cnv_mean - nbr_cnv_mean)

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, _ALL_COLS


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------


def _probe_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    *,
    groups: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    alphas = np.logspace(-2, 6, 9)
    n_groups = int(np.unique(groups).size)
    n_splits = min(5, n_groups)
    if n_splits < 2:
        n_splits = 2
    cv = GroupKFold(n_splits=n_splits)
    best_alpha = float(alphas[0])
    best_mse = float("inf")
    for alpha in alphas:
        fold_mse: list[float] = []
        for train_index, valid_index in cv.split(x_train, y_train, groups):
            model = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
            model.fit(x_train[train_index], y_train[train_index])
            pred = model.predict(x_train[valid_index])
            fold_mse.append(float(np.mean((y_train[valid_index] - pred) ** 2)))
        mse = float(np.mean(fold_mse))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
    model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    model.fit(x_train, y_train)
    return model.predict(x_val), {
        "alpha": float(best_alpha),
        "cv_mse": float(best_mse),
        "n_features": int(x_train.shape[1]),
        "n_cv_splits": int(n_splits),
    }


def _probe_hgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    *,
    seed: int,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = HistGradientBoostingRegressor(
        max_iter=int(max_iter),
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=int(seed),
    )
    model.fit(x_train, y_train)
    return model.predict(x_val), {
        "n_iter": int(model.n_iter_),
        "n_features": int(x_train.shape[1]),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _best_interaction(items: Any) -> dict[str, Any]:
    candidates = [item for item in items if "interaction_delta_scc" in item]
    valid = [
        item
        for item in candidates
        if np.isfinite(item["interaction_delta_scc"].get("mean", float("nan")))
    ]
    if not valid:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p": float("nan"),
            "n_improved": 0,
            "n_worse": 0,
        }
    best = max(valid, key=lambda item: item["interaction_delta_scc"]["mean"])
    delta = best["interaction_delta_scc"]
    return {
        "mean": float(delta["mean"]),
        "median": float(delta["median"]),
        "p": float(delta["p"]),
        "n_improved": int(delta["n_improved"]),
        "n_worse": int(delta["n_worse"]),
    }


def _decide(result: dict[str, Any]) -> dict[str, Any]:
    families = {
        "lowrank": _best_interaction(result["lowrank"]["centered_nobias"].values()),
        "ridge": _best_interaction(
            list(result["graph_probe"]["ridge"]["centered"].values())
            + list(result["graph_probe"]["ridge"].get("interaction", {}).values())
        ),
    }
    hgb = result["graph_probe"].get("hgb", {})
    if hgb:
        families["hgb"] = _best_interaction(
            list(hgb.get("centered", {}).values()) + list(hgb.get("interaction", {}).values())
        )

    def strong(item: dict[str, Any]) -> bool:
        return (
            item["mean"] >= 0.003
            and np.isfinite(item["p"])
            and item["p"] <= 0.05
            and item["n_improved"] > item["n_worse"]
        )

    strong_families = [name for name, item in families.items() if strong(item)]
    weak_families = [name for name, item in families.items() if item["mean"] >= 0.001]
    if strong_families:
        decision = "worth_changing_graph"
    elif weak_families:
        decision = "weak_signal_only"
    else:
        decision = "stop_graph_work"
    values = [item["mean"] for item in families.values() if np.isfinite(item["mean"])]
    return {
        "best_by_family": families,
        "strong_families": strong_families,
        "weak_families": weak_families,
        "decision_value": float(max(values)) if values else float("nan"),
        "rule": (
            "worth if interaction ΔSCC >=+0.003 且 p<=0.05 且 improved>worse；"
            "weak if 任一 family >=+0.001；否则 stop"
        ),
        "note": (
            "interaction ΔSCC 使用验证折 drug×cell 双向中心化，是机制诊断，不是部署指标；"
            "HGB early stopping 为随机 pair holdout，非按药物留出，需谨慎。"
        ),
        "decision": decision,
    }


def _write_markdown(
    result: dict[str, Any],
    args: argparse.Namespace,
    *,
    run_dir: Path,
    n_train: int,
    n_val: int,
) -> None:
    decision = result["decision"]
    best = decision["best_by_family"]
    lines = [
        "# Tier-0：是否值得改图结构",
        "",
        f"- P1 run：`{run_dir.name}`，fold {args.fold}",
        f"- train / val：{n_train} / {n_val}",
        f"- P1：per-drug SCC {result['p1']['per_drug_scc']:.5f}，R² {result['p1']['r2']:.4f}",
        "",
        "## 低秩双线性 adapter",
        "",
        "| target / rank | per-drug SCC | Δ vs P1 | interaction ΔSCC | p | 改善/恶化 | "
        "interaction residual per-drug SCC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target_name in ("centered", "centered_nobias"):
        for name, item in result["lowrank"][target_name].items():
            delta = item["delta_scc"]
            inter = item["interaction_delta_scc"]
            residual_scc = item.get("interaction_residual_per_drug_scc", float("nan"))
            lines.append(
                f"| {target_name}/{name} | {item['per_drug_scc']:.5f} | "
                f"{delta['mean']:+.5f} | {inter['mean']:+.5f} | {inter['p']:.3f} | "
                f"{inter['n_improved']}/{inter['n_worse']} | {residual_scc:.5f} |"
            )
    lines += [
        "",
        "## 图特征 ridge probe",
        "",
        "| target / 特征集 | per-drug SCC | Δ vs P1 | interaction ΔSCC | p | 改善/恶化 | "
        "interaction residual per-drug SCC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target_name in ("centered", "interaction"):
        for name, item in result["graph_probe"]["ridge"].get(target_name, {}).items():
            delta = item["delta_scc"]
            inter = item["interaction_delta_scc"]
            residual_scc = item.get("interaction_residual_per_drug_scc", float("nan"))
            lines.append(
                f"| {target_name}/{name} | {item['per_drug_scc']:.5f} | "
                f"{delta['mean']:+.5f} | {inter['mean']:+.5f} | {inter['p']:.3f} | "
                f"{inter['n_improved']}/{inter['n_worse']} | {residual_scc:.5f} |"
            )
    if "hgb" in result["graph_probe"]:
        lines += [
            "",
            "## 图特征 HGB probe",
            "",
            "| target / 特征集 | per-drug SCC | Δ vs P1 | interaction ΔSCC | p | 改善/恶化 | "
            "interaction residual per-drug SCC |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for target_name in ("centered", "interaction"):
            for name, item in result["graph_probe"]["hgb"].get(target_name, {}).items():
                delta = item["delta_scc"]
                inter = item["interaction_delta_scc"]
                residual_scc = item.get("interaction_residual_per_drug_scc", float("nan"))
                lines.append(
                    f"| {target_name}/{name} | {item['per_drug_scc']:.5f} | "
                    f"{delta['mean']:+.5f} | {inter['mean']:+.5f} | {inter['p']:.3f} | "
                    f"{inter['n_improved']}/{inter['n_worse']} | {residual_scc:.5f} |"
                )
    lines += [
        "",
        "## 判定",
        "",
        "| family | best interaction ΔSCC | median | p | 改善/恶化 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("lowrank", "ridge", "hgb"):
        if name not in best:
            continue
        item = best[name]
        lines.append(
            f"| {name} | {item['mean']:+.5f} | {item['median']:+.5f} | "
            f"{item['p']:.3f} | {item['n_improved']}/{item['n_worse']} |"
        )
    lines += [
        "",
        f"- strong families：{decision['strong_families'] or '无'}",
        f"- weak families：{decision['weak_families'] or '无'}",
        f"- decision value：{decision['decision_value']:+.5f}",
        f"- decision：**{decision['decision']}**",
        f"- rule：{decision['rule']}",
        f"- note：{decision['note']}",
    ]
    md_out = Path(args.md_out)
    if not md_out.is_absolute():
        md_out = REPO_ROOT / md_out
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-0 graph value probes")
    parser.add_argument("--run", default="experiments/dgraph_attribution/runs/p1_s0")
    parser.add_argument("--graph-run", default="experiments/dgraph_attribution/runs/dg_dynamic_s0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ranks", default="4,8,16")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hgb-max-iter", type=int, default=150)
    parser.add_argument("--skip-hgb", action="store_true")
    parser.add_argument(
        "--smoke-per-drug",
        type=int,
        default=0,
        help="仅调试：每个药物最多保留多少 pair；0 表示不限制",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="experiments/dgraph_attribution/tier0_graph_value.json")
    parser.add_argument("--md-out", default="experiments/dgraph_attribution/tier0_graph_value.md")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="只读取 --out JSON，按新判据重写 decision 和 markdown，不重新训练",
    )
    args = parser.parse_args()

    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    graph_run_dir = Path(args.graph_run)
    if not graph_run_dir.is_absolute():
        graph_run_dir = REPO_ROOT / graph_run_dir

    if args.summary_only:
        out = Path(args.out)
        if not out.is_absolute():
            out = REPO_ROOT / out
        result = json.loads(out.read_text(encoding="utf-8"))
        result["decision"] = _decide(result)
        out.write_text(
            json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_markdown(
            result,
            args,
            run_dir=run_dir,
            n_train=int(result["n_train"]),
            n_val=int(result["n_val"]),
        )
        print(json.dumps(_jsonable(result["decision"]), ensure_ascii=False, indent=2))
        return

    config = _load_config(run_dir)
    graph_config = _load_config(graph_run_dir)
    split = config["split"]
    split_id = f"{split['protocol']}_s{int(split['seed'])}"
    shared = _prepare_shared(config, split_id=split_id, fold=args.fold)
    device = resolve_device(args.device)
    model = _build_model(
        config,
        pathway_dim=int(shared.features.ge.shape[1]),
        morgan_dim=int(shared.drugs.morgan.shape[1]),
        n_target_genes=shared.drugs.target_dim,
    ).to(device)
    checkpoint = torch.load(
        run_dir / f"fold{args.fold}" / "best.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    model.eval()

    common = {
        "base": shared.base,
        "tensors": shared.tensors,
        "drugs": shared.drugs,
        "use_gin": bool(config["teacher"].get("use_gin", False)),
    }
    batch_size = int(config["train"].get("batch_size", 512))
    train_loader = make_loader(split="train", batch_size=batch_size, shuffle=False, **common)
    val_loader = make_loader(split="val", batch_size=batch_size, shuffle=False, **common)

    print("[tier0] P1 inference: train", flush=True)
    train_pred = _predict_latents(model, train_loader, device=device)
    print("[tier0] P1 inference: val", flush=True)
    val_pred = _predict_latents(model, val_loader, device=device)
    train = _frame_from_predictions(train_pred, shared.base)
    val = _frame_from_predictions(val_pred, shared.base)
    train_mask = train_pred["label_mask"].astype(bool)
    val_mask = val_pred["label_mask"].astype(bool)
    z_drug_train = train_pred["z_drug"][train_mask]
    z_cell_train = train_pred["z_cell"][train_mask]
    z_drug_val = val_pred["z_drug"][val_mask]
    z_cell_val = val_pred["z_cell"][val_mask]

    if args.smoke_per_drug > 0:

        def _subset(frame: pd.DataFrame, zd: np.ndarray, zc: np.ndarray):
            index = (
                frame.groupby("drug_idx", sort=False)
                .head(int(args.smoke_per_drug))
                .index.to_numpy()
            )
            return frame.loc[index].reset_index(drop=True), zd[index], zc[index]

        train, z_drug_train, z_cell_train = _subset(train, z_drug_train, z_cell_train)
        val, z_drug_val, z_cell_val = _subset(val, z_drug_val, z_cell_val)

    result: dict[str, Any] = {
        "run": run_dir.name,
        "graph_run": graph_run_dir.name,
        "fold": int(args.fold),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "p1": _evaluate(
            val,
            np.zeros(len(val)),
            target=val["residual"].to_numpy(),
            interaction_target=val["residual_interaction"].to_numpy(),
        ),
    }

    # ---- 低秩双线性 adapter ----
    ranks = [int(item) for item in args.ranks.split(",") if item.strip()]
    result["lowrank"] = {"full": {}, "centered": {}, "centered_nobias": {}}
    for target_name, use_biases in (
        ("full", True),
        ("centered", True),
        ("centered_nobias", False),
    ):
        target_train = _target_values(train, "full" if target_name == "full" else "centered")
        target_val = _target_values(val, "full" if target_name == "full" else "centered")
        requested_ranks = [0, *ranks] if use_biases else list(ranks)
        for rank in requested_ranks:
            print(
                f"[tier0] bilinear target={target_name} rank={rank} biases={use_biases}",
                flush=True,
            )
            pred, fit_info = _fit_bilinear(
                z_drug_train,
                z_cell_train,
                target_train,
                train["drug_idx"].to_numpy(),
                z_drug_val,
                z_cell_val,
                rank=rank,
                use_biases=use_biases,
                device=device,
                max_epochs=args.max_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                seed=args.seed
                + rank
                + (1000 if target_name != "full" else 0)
                + (2000 if not use_biases else 0),
            )
            result["lowrank"][target_name][f"rank{rank}"] = {
                "fit": fit_info,
                **_evaluate(
                    val,
                    pred,
                    target=target_val,
                    interaction_target=_target_values(val, "interaction"),
                ),
            }

    # ---- 图特征 probe ----
    print("[tier0] building dynamic graph bundle", flush=True)
    dynamic_bundle, _ = _build_dynamic_bundle(graph_config, shared)
    print("[tier0] computing graph features", flush=True)
    x_train, feature_names = _graph_features(train, dynamic_bundle.arrays, shared.features)
    x_val, _ = _graph_features(val, dynamic_bundle.arrays, shared.features)

    result["graph_probe"] = {
        "ridge": {"full": {}, "centered": {}, "interaction": {}},
    }
    if not args.skip_hgb:
        result["graph_probe"]["hgb"] = {"centered": {}, "interaction": {}}
    ridge_targets = [
        ("full", _FEATURE_SETS.keys()),
        ("centered", _FEATURE_SETS.keys()),
        ("interaction", ("root_neighbor", "all")),
    ]
    for target_name, feature_sets in ridge_targets:
        target_train = _target_values(train, target_name)
        target_val = _target_values(val, target_name)
        for feature_set in feature_sets:
            columns = _FEATURE_SETS[feature_set]
            idx = [feature_names.index(name) for name in columns]
            print(
                f"[tier0] ridge target={target_name} features={feature_set}",
                flush=True,
            )
            pred, fit_info = _probe_ridge(
                x_train[:, idx],
                target_train,
                x_val[:, idx],
                groups=train["drug_idx"].to_numpy(),
            )
            result["graph_probe"]["ridge"][target_name][feature_set] = {
                "fit": fit_info,
                **_evaluate(
                    val,
                    pred,
                    target=target_val,
                    interaction_target=_target_values(val, "interaction"),
                ),
            }

    if not args.skip_hgb:
        for target_name in ("centered", "interaction"):
            target_train = _target_values(train, target_name)
            target_val = _target_values(val, target_name)
            for feature_set in ("root_neighbor", "all"):
                idx = [feature_names.index(name) for name in _FEATURE_SETS[feature_set]]
                print(
                    f"[tier0] hgb target={target_name} features={feature_set}",
                    flush=True,
                )
                pred, fit_info = _probe_hgb(
                    x_train[:, idx],
                    target_train,
                    x_val[:, idx],
                    seed=args.seed,
                    max_iter=args.hgb_max_iter,
                )
                result["graph_probe"]["hgb"][target_name][feature_set] = {
                    "fit": fit_info,
                    **_evaluate(
                        val,
                        pred,
                        target=target_val,
                        interaction_target=_target_values(val, "interaction"),
                    ),
                }

    # ---- 判定 ----
    result["decision"] = _decide(result)

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2), flush=True)
    _write_markdown(result, args, run_dir=run_dir, n_train=len(train), n_val=len(val))


if __name__ == "__main__":
    main()
