#!/usr/bin/env python
"""P1 的简单校准基线：逐细胞 / 逐药物偏置，对照 T3-DG 的“图修正”。

在训练折上拟合 P1 残差的 cell/drug 均值，在验证折上评估。用于判断 T3-DG
的全局 R² 增益是否只是细胞/药物级校准，而不需要图。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.analyze_dgraph_attribution import _load_config, _prepare_shared  # noqa: E402

from kite_drp.common.paths import REPO_ROOT  # noqa: E402
from kite_drp.eval.metrics import per_drug_metrics, regression_metrics  # noqa: E402
from kite_drp.train.data import make_loader  # noqa: E402
from kite_drp.train.engine import move_batch, resolve_device  # noqa: E402
from kite_drp.train.teacher_train import _build_model  # noqa: E402


@torch.no_grad()
def _predict(
    model: torch.nn.Module,
    loader,
    *,
    device: torch.device,
) -> pd.DataFrame:
    rows = []
    model.eval()
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        rows.append(
            pd.DataFrame(
                {
                    "row_index": batch.row_index.cpu().numpy(),
                    "cell_idx": batch.cell_idx.cpu().numpy(),
                    "drug_idx": batch.drug_idx.cpu().numpy(),
                    "y_true": batch.y.cpu().numpy(),
                    "y_pred": output.y_hat.float().cpu().numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _metrics(frame: pd.DataFrame, column: str) -> dict[str, float]:
    pred = frame[column].to_numpy()
    y = frame["y_true"].to_numpy()
    return {
        "r2": regression_metrics(y, pred)["r2"],
        "scc": regression_metrics(y, pred)["scc"],
        "per_drug_scc": per_drug_metrics(frame.assign(y_pred=pred))["scc_mean"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 cell/drug bias calibration baseline")
    parser.add_argument("--run", default="experiments/dgraph_attribution/runs/p1_s0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out", default="experiments/dgraph_attribution/cell_bias_baseline.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    config = _load_config(run_dir)
    split = config["split"]
    split_id = f"{split['protocol']}_s{int(split['seed'])}"
    shared = _prepare_shared(config, split_id=split_id, fold=args.fold)
    model = _build_model(
        config,
        pathway_dim=int(shared.features.ge.shape[1]),
        morgan_dim=int(shared.drugs.morgan.shape[1]),
        n_target_genes=shared.drugs.target_dim,
    )
    device = resolve_device(args.device)
    model = model.to(device)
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
    train_loader = make_loader(
        split="train",
        batch_size=int(config["train"].get("batch_size", 512)),
        shuffle=False,
        **common,
    )
    val_loader = make_loader(
        split="val",
        batch_size=int(config["train"].get("batch_size", 512)),
        shuffle=False,
        **common,
    )
    train = _predict(model, train_loader, device=device)
    val = _predict(model, val_loader, device=device)
    for frame in (train, val):
        rows = frame["row_index"].to_numpy()
        frame["compound_uid"] = shared.base.pairs.iloc[rows]["compound_uid"].to_numpy()
        frame["cell_line_uid"] = shared.base.pairs.iloc[rows]["cell_line_uid"].to_numpy()
    train["residual"] = train["y_true"] - train["y_pred"]
    val["residual"] = val["y_true"] - val["y_pred"]
    cell_bias = train.groupby("cell_idx")["residual"].mean()
    drug_bias = train.groupby("drug_idx")["residual"].mean()
    val["cell_bias"] = val["cell_idx"].map(cell_bias).fillna(0.0)
    val["drug_bias"] = val["drug_idx"].map(drug_bias).fillna(0.0)
    val["cell_drug_bias"] = val["cell_bias"] + val["drug_bias"]
    oracle_cell = val.groupby("cell_idx")["residual"].transform("mean")
    oracle_drug = val.groupby("drug_idx")["residual"].transform("mean")
    val["oracle_cell_bias"] = oracle_cell
    val["oracle_drug_bias"] = oracle_drug
    val["oracle_cell_drug_bias"] = oracle_cell + oracle_drug
    result = {
        "run": run_dir.name,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "p1": _metrics(val, "y_pred"),
    }
    for column in (
        "cell_bias",
        "drug_bias",
        "cell_drug_bias",
        "oracle_cell_bias",
        "oracle_drug_bias",
        "oracle_cell_drug_bias",
    ):
        val[f"y_{column}"] = val["y_pred"] + val[column]
        result[column] = _metrics(val, f"y_{column}")
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
