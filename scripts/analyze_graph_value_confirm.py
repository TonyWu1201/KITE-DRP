#!/usr/bin/env python
"""P0 + P1：验证 Tier-0 的 HGB 弱信号是否真实、是否来自图内容。

P0：3 折 LDO，HGB/MLP 使用“按药物留出”的 early stopping，评估
    root / root_neighbor / metadata / all 四个特征集。
P1：fold0 上做内容消融（真实图 vs 随机图/DTI/genes），并做
    root/neighbor/metadata 的 group permutation importance。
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
from sklearn.ensemble import HistGradientBoostingRegressor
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
from scripts.analyze_graph_value_probe import (  # noqa: E402
    _FEATURE_SETS,
    _NBR_COLS,
    _ROOT_COLS,
    _evaluate,
    _frame_from_predictions,
    _graph_features,
    _predict_latents,
    _target_values,
)

from kite_drp.common.paths import REPO_ROOT  # noqa: E402
from kite_drp.train.data import make_loader  # noqa: E402
from kite_drp.train.engine import resolve_device  # noqa: E402
from kite_drp.train.teacher_train import _build_model  # noqa: E402


def _drug_holdout(
    groups: np.ndarray,
    *,
    seed: int,
    fraction: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    n_hold = max(1, int(round(fraction * unique.size)))
    hold_drugs = rng.choice(unique, size=min(n_hold, unique.size), replace=False)
    hold_mask = np.isin(groups, hold_drugs)
    return np.flatnonzero(~hold_mask), np.flatnonzero(hold_mask), hold_drugs


def _predict_hgb_at(
    model: HistGradientBoostingRegressor,
    x: np.ndarray,
    iteration: int,
) -> np.ndarray:
    for index, pred in enumerate(model.staged_predict(x), start=1):
        if index == int(iteration):
            return pred
    return model.predict(x)


def _fit_hgb_drug_holdout(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    x_val: np.ndarray,
    *,
    seed: int,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any], HistGradientBoostingRegressor, int]:
    train_idx, hold_idx, hold_drugs = _drug_holdout(groups, seed=seed)
    model = HistGradientBoostingRegressor(
        max_iter=int(max_iter),
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=int(seed),
    )
    model.fit(x_train[train_idx], y_train[train_idx])
    best_iter = 1
    best_mse = float("inf")
    for index, pred in enumerate(model.staged_predict(x_train[hold_idx]), start=1):
        mse = float(np.mean((y_train[hold_idx] - pred) ** 2))
        if mse < best_mse - 1e-12:
            best_mse = mse
            best_iter = index
    val_pred = _predict_hgb_at(model, x_val, best_iter)
    return (
        val_pred,
        {
            "best_iter": int(best_iter),
            "hold_mse": float(best_mse),
            "n_hold_drugs": int(hold_drugs.size),
            "n_train_drugs": int(np.unique(groups).size - hold_drugs.size),
            "n_features": int(x_train.shape[1]),
        },
        model,
        int(best_iter),
    )


class _MLP(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _fit_mlp_drug_holdout(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    x_val: np.ndarray,
    *,
    seed: int,
    device: torch.device,
    max_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    train_idx, hold_idx, hold_drugs = _drug_holdout(groups, seed=seed)
    scaler = StandardScaler()
    xt = scaler.fit_transform(x_train[train_idx]).astype(np.float32)
    xh = scaler.transform(x_train[hold_idx]).astype(np.float32)
    xv = scaler.transform(x_val).astype(np.float32)
    yt = y_train[train_idx].astype(np.float32)
    yh = y_train[hold_idx].astype(np.float32)

    xt_t = torch.from_numpy(xt).to(device)
    yt_t = torch.from_numpy(yt).to(device)
    xh_t = torch.from_numpy(xh).to(device)
    yh_t = torch.from_numpy(yh).to(device)
    xv_t = torch.from_numpy(xv).to(device)

    model = _MLP(xt.shape[1]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    stale = 0

    for epoch in range(max_epochs):
        model.train()
        order = rng.permutation(len(xt))
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            idx = torch.from_numpy(index).to(device)
            pred = model(xt_t[idx])
            loss = F.mse_loss(pred, yt_t[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            hold_loss = float(F.mse_loss(model(xh_t), yh_t))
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
        pred = model(xv_t).cpu().numpy()
    return pred, {
        "best_epoch": int(best_epoch),
        "hold_mse": float(best_loss),
        "n_hold_drugs": int(hold_drugs.size),
        "n_train_drugs": int(np.unique(groups).size - hold_drugs.size),
        "n_features": int(xt.shape[1]),
    }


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


def _load_p1_fold(
    config: dict[str, Any],
    *,
    p1_root: Path,
    fold: int,
    device: torch.device,
) -> tuple[Any, ...]:
    split = config["split"]
    split_id = f"{split['protocol']}_s{int(split['seed'])}"
    shared = _prepare_shared(config, split_id=split_id, fold=fold)
    model = _build_model(
        config,
        pathway_dim=int(shared.features.ge.shape[1]),
        morgan_dim=int(shared.drugs.morgan.shape[1]),
        n_target_genes=shared.drugs.target_dim,
    ).to(device)
    checkpoint = torch.load(
        p1_root / f"fold{fold}" / "best.pt", map_location=device, weights_only=False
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
    train_pred = _predict_latents(model, train_loader, device=device)
    val_pred = _predict_latents(model, val_loader, device=device)
    train = _frame_from_predictions(train_pred, shared.base)
    val = _frame_from_predictions(val_pred, shared.base)
    return shared, train, val


def _fit_and_evaluate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    x_val: np.ndarray,
    val: pd.DataFrame,
    target_val: np.ndarray,
    interaction_val: np.ndarray,
    *,
    seed: int,
    max_iter: int,
    device: torch.device,
    mlp_epochs: int,
    with_mlp: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    hgb_pred, hgb_info, _, _ = _fit_hgb_drug_holdout(
        x_train,
        y_train,
        groups,
        x_val,
        seed=seed,
        max_iter=max_iter,
    )
    out["hgb"] = {
        "fit": hgb_info,
        **_evaluate(
            val,
            hgb_pred,
            target=target_val,
            interaction_target=interaction_val,
        ),
    }
    if with_mlp:
        mlp_pred, mlp_info = _fit_mlp_drug_holdout(
            x_train,
            y_train,
            groups,
            x_val,
            seed=seed,
            device=device,
            max_epochs=mlp_epochs,
            batch_size=4096,
            lr=1e-3,
            weight_decay=1e-3,
            patience=10,
        )
        out["mlp"] = {
            "fit": mlp_info,
            **_evaluate(
                val,
                mlp_pred,
                target=target_val,
                interaction_target=interaction_val,
            ),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="P0+P1 graph value confirmation")
    parser.add_argument("--p1-root", default="experiments/p1_ldo_quick/runs/p1_s0")
    parser.add_argument("--graph-run", default="experiments/dgraph_attribution/runs/dg_dynamic_s0")
    parser.add_argument("--folds", default="0,1,2")
    parser.add_argument("--graph-folds", default="0")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--mlp-epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoke-per-drug",
        type=int,
        default=0,
        help="仅调试：每个药物最多保留多少 pair；0 表示不限制",
    )
    parser.add_argument("--out", default="experiments/dgraph_attribution/p0_p1_graph_confirm.json")
    parser.add_argument("--md-out", default="experiments/dgraph_attribution/p0_p1_graph_confirm.md")
    args = parser.parse_args()

    p1_root = Path(args.p1_root)
    if not p1_root.is_absolute():
        p1_root = REPO_ROOT / p1_root
    graph_run = Path(args.graph_run)
    if not graph_run.is_absolute():
        graph_run = REPO_ROOT / graph_run
    config = _load_config(p1_root)
    graph_config = _load_config(graph_run)
    device = resolve_device(args.device)
    folds = [int(item) for item in args.folds.split(",") if item.strip()]
    graph_folds = {int(item) for item in args.graph_folds.split(",") if item.strip()}

    # 真实动态图 cache 与 fold 无关；用 fold0 的 shared 构建一次。
    split = config["split"]
    split_id = f"{split['protocol']}_s{int(split['seed'])}"
    shared0 = _prepare_shared(config, split_id=split_id, fold=folds[0])
    print("[p0p1] building real dynamic graph bundle", flush=True)
    real_bundle, _ = _build_dynamic_bundle(graph_config, shared0)

    control_configs = {
        "random_graph": _load_config(
            REPO_ROOT / "experiments/dgraph_attribution/runs/dg_random_graph_s0"
        ),
        "random_dti": _load_config(
            REPO_ROOT / "experiments/dgraph_attribution/runs/dg_random_dti_s0"
        ),
        "random_genes": _load_config(
            REPO_ROOT / "experiments/dgraph_attribution/runs/dg_random_genes_s0"
        ),
    }

    result: dict[str, Any] = {
        "p1_root": str(p1_root),
        "folds": folds,
        "graph_folds": sorted(graph_folds),
        "p0": {},
        "p1_content": {},
        "permutation": {},
    }

    for fold in folds:
        print(f"[p0p1] fold {fold}: P1 inference", flush=True)
        shared, train, val = _load_p1_fold(config, p1_root=p1_root, fold=fold, device=device)
        if args.smoke_per_drug > 0:
            train = (
                train.groupby("drug_idx", sort=False)
                .head(int(args.smoke_per_drug))
                .reset_index(drop=True)
            )
            val = (
                val.groupby("drug_idx", sort=False)
                .head(int(args.smoke_per_drug))
                .reset_index(drop=True)
            )
        x_train, feature_names = _graph_features(train, real_bundle.arrays, shared.features)
        x_val, _ = _graph_features(val, real_bundle.arrays, shared.features)
        groups = train["drug_idx"].to_numpy()
        target_train = _target_values(train, "centered")
        target_val = _target_values(val, "centered")
        interaction_val = _target_values(val, "interaction")

        result["p0"][str(fold)] = {}
        for feature_set, columns in _FEATURE_SETS.items():
            idx = [feature_names.index(name) for name in columns]
            print(f"[p0p1] fold {fold}: P0 {feature_set}", flush=True)
            result["p0"][str(fold)][feature_set] = _fit_and_evaluate(
                x_train[:, idx],
                target_train,
                groups,
                x_val[:, idx],
                val,
                target_val,
                interaction_val,
                seed=args.seed + fold,
                max_iter=args.max_iter,
                device=device,
                mlp_epochs=args.mlp_epochs,
                with_mlp=feature_set in {"root_neighbor", "all"},
            )

        if fold in graph_folds:
            # P1：真实图 vs 随机图/DTI/genes；只跑 root_neighbor + HGB。
            result["p1_content"][str(fold)] = {}
            neighbor_idx = [feature_names.index(name) for name in _FEATURE_SETS["root_neighbor"]]
            for name, cfg in [
                ("real", graph_config),
                ("random_graph", control_configs["random_graph"]),
                ("random_dti", control_configs["random_dti"]),
                ("random_genes", control_configs["random_genes"]),
            ]:
                print(f"[p0p1] fold {fold}: P1 content {name}", flush=True)
                bundle = real_bundle if name == "real" else _build_dynamic_bundle(cfg, shared)[0]
                xt, names = _graph_features(train, bundle.arrays, shared.features)
                xv, _ = _graph_features(val, bundle.arrays, shared.features)
                idx = [names.index(col) for col in _FEATURE_SETS["root_neighbor"]]
                result["p1_content"][str(fold)][name] = _fit_and_evaluate(
                    xt[:, idx],
                    target_train,
                    groups,
                    xv[:, idx],
                    val,
                    target_val,
                    interaction_val,
                    seed=args.seed + fold,
                    max_iter=args.max_iter,
                    device=device,
                    mlp_epochs=args.mlp_epochs,
                    with_mlp=False,
                )

            # group permutation importance：在真实 root_neighbor HGB 上做。
            print(f"[p0p1] fold {fold}: permutation importance", flush=True)
            neighbor_names = [names[index] for index in neighbor_idx]
            hgb_pred, _, model, best_iter = _fit_hgb_drug_holdout(
                x_train[:, neighbor_idx],
                target_train,
                groups,
                x_val[:, neighbor_idx],
                seed=args.seed + fold,
                max_iter=args.max_iter,
            )
            base_eval = _evaluate(
                val,
                hgb_pred,
                target=target_val,
                interaction_target=interaction_val,
            )
            permutation: dict[str, Any] = {
                "baseline": base_eval["interaction_delta_scc"],
                "groups": {},
            }
            group_columns = {
                "root": [col for col in _ROOT_COLS if col in neighbor_names],
                "neighbor": [
                    col
                    for col in _NBR_COLS
                    if col in neighbor_names and col.startswith(("nbr_", "wnbr_"))
                ],
                "cross": [
                    col
                    for col in _NBR_COLS
                    if col in neighbor_names and col.startswith(("root_x_nbr", "root_minus_nbr"))
                ],
                "edge": [
                    col
                    for col in _NBR_COLS
                    if col in neighbor_names
                    and col
                    in {
                        "n_edges",
                        "n_weighted",
                        "frac_weighted",
                        "hop_mean",
                        "edge_weight_mean",
                        "edge_weight_max",
                    }
                ],
            }
            rng = np.random.default_rng(args.seed + fold)
            for group, cols in group_columns.items():
                positions = [neighbor_names.index(col) for col in cols]
                if not positions:
                    continue
                deltas = []
                for _ in range(3):
                    shuffled = x_val[:, neighbor_idx].copy()
                    perm = rng.permutation(shuffled.shape[0])
                    shuffled[:, positions] = shuffled[perm][:, positions]
                    pred = _predict_hgb_at(model, shuffled, best_iter)
                    evaluation = _evaluate(
                        val,
                        pred,
                        target=target_val,
                        interaction_target=interaction_val,
                    )
                    deltas.append(evaluation["interaction_delta_scc"]["mean"])
                permutation["groups"][group] = {
                    "mean_interaction_delta_scc": float(np.mean(deltas)),
                    "drop_vs_baseline": float(
                        base_eval["interaction_delta_scc"]["mean"] - np.mean(deltas)
                    ),
                    "n_columns": len(positions),
                }
            result["permutation"][str(fold)] = permutation

    # ---- 汇总 ----
    def _fold_mean(
        section: dict[str, Any], path: list[str], fold_list: list[int]
    ) -> dict[str, Any]:
        values = []
        for fold in fold_list:
            cursor: Any = section[str(fold)]
            for key in path:
                cursor = cursor[key]
            values.append(float(cursor["interaction_delta_scc"]["mean"]))
        return {
            "mean": float(np.mean(values)),
            "values": values,
            "n_positive": int(sum(value > 0 for value in values)),
        }

    graph_fold_list = sorted(graph_folds)
    summary = {
        "p0": {},
        "p1_content": {},
    }
    for model in ("hgb", "mlp"):
        for feature_set in ("root", "root_neighbor", "metadata", "all"):
            path = [feature_set, model]
            # 只有存在该模型时才汇总
            try:
                summary["p0"][f"{feature_set}/{model}"] = _fold_mean(result["p0"], path, folds)
            except KeyError:
                continue
    for graph_name in ("real", "random_graph", "random_dti", "random_genes"):
        summary["p1_content"][graph_name] = _fold_mean(
            result["p1_content"], [graph_name, "hgb"], graph_fold_list
        )
    result["summary"] = summary

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(_jsonable(result["summary"]), ensure_ascii=False, indent=2), flush=True)

    # markdown
    lines = [
        "# P0+P1：图弱信号确认",
        "",
        f"- P1 run：`{p1_root.name}`",
        f"- folds：{folds}",
        f"- P1 checkpoint：`{p1_root}`",
        "",
        "## P0：按药物留出 early stopping 的 3 折结果",
        "",
        "| feature/model | interaction ΔSCC 折均值 | 各折 | 正折数 |",
        "|---|---:|---|---:|",
    ]
    for key, item in summary["p0"].items():
        values = ", ".join(f"{value:+.5f}" for value in item["values"])
        lines.append(
            f"| {key} | {item['mean']:+.5f} | {values} | {item['n_positive']}/{len(folds)} |"
        )
    lines += [
        "",
        "## P1：内容消融（root_neighbor + HGB，fold0）",
        "",
        "| graph | interaction ΔSCC | 各折 | 正折数 |",
        "|---|---:|---|---:|",
    ]
    for key, item in summary["p1_content"].items():
        values = ", ".join(f"{value:+.5f}" for value in item["values"])
        lines.append(
            f"| {key} | {item['mean']:+.5f} | {values} | {item['n_positive']}/{len(folds)} |"
        )
    lines += [
        "",
        "## Permutation importance（fold0，真实 root_neighbor）",
        "",
        "| group | permuted interaction ΔSCC | drop vs baseline |",
        "|---|---:|---:|",
    ]
    for fold in graph_folds:
        perm = result["permutation"].get(str(fold), {})
        for group, item in perm.get("groups", {}).items():
            lines.append(
                f"| {group} | {item['mean_interaction_delta_scc']:+.5f} | "
                f"{item['drop_vs_baseline']:+.5f} |"
            )
    md_out = Path(args.md_out)
    if not md_out.is_absolute():
        md_out = REPO_ROOT / md_out
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
