"""Preflight the 36 untrained student graphs. No efficacy or G3 claim follows."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from scripts.v2.run_stage4_ridge_ab import BASE, load_inputs
from threadpoolctl import threadpool_limits

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.distill.assets import INPUT_FILES, ROOT, digest, publish, restore
from kite_drp.v2.distill.protocol import HEADS, production_runs
from kite_drp.v2.distill.trainer import VIEWS, fold_features
from kite_drp.v2.models import deploy, student

OUT = ROOT / ".cache/stage4-deployment"
SEED = 20261219


def configurations(b):
    """Use the frozen candidate heads and training feature widths."""
    for tag, spec in production_runs(s0_fold=False).items():
        if not tag.startswith("main/"):
            continue
        for head in HEADS:
            yield (
                spec.variant,
                student.StudentConfig(
                    rna_dim=spec.k,
                    capacity=spec.capacity,
                    interaction=head,
                    n_drugs=len(b.drug_ids),
                    mut_dim=b.panel_mu.shape[1],
                    cna_dim=b.panel_cna.shape[1],
                    tmb_dim=b.mut_burden.shape[1],
                    lin_dim=b.lineage_onehot.shape[1],
                ),
            )


def run():
    assets, folds = load_inputs()
    b = assets.bundle
    split = next(f for f in folds if f.fold_name == "p1_lco_s0_f0")
    train = split.train_idx
    config = {
        "schema": "stage4_graph_preflight_v1",
        "reference_commit": BASE,
        "seed": SEED,
        "trained": False,
        "calibration": "First 16 outer-training rows only. RNA uses first K columns for shape. "
        "S3 cycles through V0 to V4. No labels, selection or predictive scores.",
        "split": split.fold_name,
        "split_sha256": split.split_sha256,
        "input_hashes": INPUT_FILES,
        "source_hashes": {
            Path(p).name: sha256_file(p)
            for p in (
                __file__,
                student.__file__,
                deploy.__file__,
                ROOT / "src/kite_drp/v2/distill/trainer.py",
            )
        },
        "versions": {
            "torch": str(torch.__version__),
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
    }
    all_results = {}
    for variant, net in configurations(b):
        key = f"{variant}/{net.interaction}"
        path = OUT / (key + ".json")
        signature = digest([config, asdict(net), variant])
        if path.is_file():
            row = restore(path, signature)
        else:
            torch.manual_seed(SEED)
            model = student.StudentNet(net).eval()
            features = fold_features(b, train, np.arange(net.rna_dim, dtype=np.int64))
            indices = train[:16]
            flags = features.available[indices].copy()
            if variant == "S3_AnyModal_Lite":
                flags *= np.asarray(list(VIEWS.values()))[np.arange(len(indices)) % len(VIEWS)]
            metrics = deploy.audit_deployment(
                model, features.x[indices], flags, features.mask[indices], max_samples=16
            )
            if metrics["deploy_params"] != model.count_deploy_params():
                raise ValueError("Exported parameter count mismatch")
            row = publish(
                path, {"contract": signature, "metrics": metrics, "config": asdict(net)}, []
            )
        all_results[key] = row
        m = row["metrics"]
        print(
            key,
            m["deploy_params"],
            m["int8_bytes"],
            m["fp32_max_abs_error"],
            m["budget_passed"],
            flush=True,
        )
    if len(all_results) != 36:
        raise ValueError("Incomplete deployment preflight")
    passed = all(row["metrics"]["budget_passed"] for row in all_results.values())
    publish(
        OUT / "untrained_deployment_audit.json",
        {
            "contract": digest(config),
            "provenance": config,
            "graphs": all_results,
            "all_within_budget": passed,
        },
        [],
    )
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true", required=True)
    p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if not run():
            raise SystemExit(4)


if __name__ == "__main__":
    main()
