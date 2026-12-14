"""Unit tests for KITE-DRP v2.0 Stage 1 (Phase 0) metrics, inputs, and probe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from kite_drp.v2.metrics import evaluate_predictions, ndcg_at_k, paired_comparison
from kite_drp.v2.phase0_probe import (
    EdgeBottleneckStudent,
    build_oof_super_teacher,
    build_same_input_self_oof,
    train_student_condition,
)
from kite_drp.v2.student_inputs import (
    V2DatasetBundle,
    build_fold_features,
    load_lco_fold_indices,
    load_v2_bundle,
)


def test_metrics_never_skips_constant_predictions() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for c in range(20):
        # Drug A: good predictions; Drug B: constant prediction (must be scored 0.0, not skipped!)
        y_a = float(rng.uniform(0.0, 1.0))
        y_b = float(rng.uniform(0.0, 1.0))
        rows.append(
            {
                "cell_line_uid": f"C{c}",
                "compound_uid": "D_good",
                "y_true": y_a,
                "y_pred": y_a + 0.01,
            }
        )
        rows.append(
            {"cell_line_uid": f"C{c}", "compound_uid": "D_const", "y_true": y_b, "y_pred": 0.5}
        )
    df = pd.DataFrame(rows)
    res = evaluate_predictions(df, min_cells_per_drug=10, min_drugs_per_cell=2)
    assert res["n_drugs_eval"] == 2
    assert res["n_constant_pred_drugs"] == 1
    assert res["per_drug_detail"]["D_const"]["scc"] == 0.0
    assert res["per_drug_detail"]["D_good"]["scc"] > 0.99
    assert 0.49 < res["per_drug_scc"] < 0.51


def test_ndcg_and_paired_comparison() -> None:
    y_true = np.array([0.9, 0.7, 0.4, 0.2, 0.1, 0.05])
    assert abs(ndcg_at_k(y_true, y_true, k=5) - 1.0) < 1e-9
    assert ndcg_at_k(y_true, -y_true, k=5) < 0.5

    eval_a = {"per_drug_detail": {f"D{i}": {"scc": 0.4 + 0.01 * i} for i in range(20)}}
    eval_b = {"per_drug_detail": {f"D{i}": {"scc": 0.3 + 0.01 * i} for i in range(20)}}
    comp = paired_comparison(eval_a, eval_b, level="drug", metric="scc", n_bootstrap=200)
    assert abs(comp["delta_mean"] - 0.1) < 1e-6
    assert comp["ci_low"] > 0.05
    assert comp["wilcoxon_p"] < 0.001


def test_real_bundle_and_lco_zero_leakage() -> None:
    bundle = load_v2_bundle("data/processed", eligible_only=True)
    assert len(bundle.cell_ids) == 715
    assert len(bundle.drug_ids) == 286
    assert bundle.panel_mu.shape == (715, 462)
    assert bundle.panel_cna.shape == (715, 462)

    folds = load_lco_fold_indices(bundle, "data/splits/p1_lco_s0.json")
    assert len(folds) == 5
    # Verify test folds partition all 715 eligible cells with zero overlap
    all_test = [int(c) for f in folds for c in f["test"].tolist()]
    assert len(all_test) == len(set(all_test)) == 715

    feats = build_fold_features(bundle, folds[0]["train"], rna_k_list=(64, 128))
    s0_dim = 462 + 462 + 1 + len(bundle.lineage_names)
    assert feats["student_tiers"]["S0_DNA_Only"].shape == (715, s0_dim)
    assert feats["student_tiers"]["S1_RNA_64"].shape == (715, s0_dim + 64)
    assert feats["student_tiers"]["S1_RNA_128"].shape == (715, s0_dim + 128)
    assert len(feats["selected_genes"]["S1_RNA_64"]) == 64


def test_synthetic_oof_teacher_and_student_smoke() -> None:
    rng = np.random.default_rng(7)
    n_cells, n_drugs, n_ge, n_panel = 60, 12, 120, 20
    z_true = rng.normal(size=(n_cells, 4)).astype(np.float32)
    ge = (z_true @ rng.normal(size=(4, n_ge)) + 0.3 * rng.normal(size=(n_cells, n_ge))).astype(
        np.float32
    )
    cnv = rng.normal(size=(n_cells, n_ge)).astype(np.float32)
    panel_mu = (rng.uniform(size=(n_cells, n_panel)) < 0.1).astype(np.float32)
    panel_cna = cnv[:, :n_panel]
    w_drug = rng.normal(scale=0.15, size=(4, n_drugs)).astype(np.float32)
    y_mat = np.clip(
        0.3 + z_true @ w_drug + 0.05 * rng.normal(size=(n_cells, n_drugs)), 0.0, 1.0
    ).astype(np.float32)
    obs_mask = rng.uniform(size=(n_cells, n_drugs)) > 0.1

    rows = []
    for c in range(n_cells):
        for d in range(n_drugs):
            if obs_mask[c, d]:
                rows.append(
                    {
                        "cell_idx": c,
                        "drug_idx": d,
                        "cell_line_uid": f"C{c}",
                        "compound_uid": f"D{d}",
                        "drug_name": f"Drug{d}",
                        "oncotree_lineage": f"Lin{c % 3}",
                        "source_group": f"G{c}",
                        "y_auc": float(y_mat[c, d]),
                        "ln_ic50": 0.0,
                        "extrapolated": False,
                    }
                )

    lineage_oh = np.eye(3, dtype=np.float32)[np.arange(n_cells) % 3]
    bundle = V2DatasetBundle(
        cell_ids=[f"C{c}" for c in range(n_cells)],
        drug_ids=[f"D{d}" for d in range(n_drugs)],
        drug_names={f"D{d}": f"Drug{d}" for d in range(n_drugs)},
        ge=ge,
        cnv=cnv,
        panel_mu=panel_mu,
        panel_cna=panel_cna,
        mut_burden=rng.uniform(size=(n_cells, 1)).astype(np.float32),
        lineage_onehot=lineage_oh,
        lineage_names=["Lin0", "Lin1", "Lin2"],
        cell_lineages=[f"Lin{c % 3}" for c in range(n_cells)],
        cell_source_groups=[f"G{c}" for c in range(n_cells)],
        ge_genes=[f"G{i}" for i in range(n_ge)],
        panel_genes=[f"G{i}" for i in range(n_panel)],
        drug_morgan=(rng.uniform(size=(n_drugs, 32)) < 0.2).astype(np.float32),
        drug_targets=(rng.uniform(size=(n_drugs, n_ge)) < 0.05).astype(np.float32),
        pairs=pd.DataFrame(rows),
        y_matrix=np.where(obs_mask, y_mat, np.nan).astype(np.float32),
        obs_mask=obs_mask,
    )

    tr_idx = np.arange(0, 36, dtype=np.int64)
    va_idx = np.arange(36, 48, dtype=np.int64)
    te_idx = np.arange(48, 60, dtype=np.int64)
    feats = build_fold_features(
        bundle, tr_idx, rna_k_list=(16,), ge_pca_dim=16, cnv_pca_dim=8, teacher_hvg_k=64
    )
    device = torch.device("cpu")
    teacher = build_oof_super_teacher(
        bundle,
        feats,
        tr_idx,
        va_idx,
        te_idx,
        device=device,
        seed=1,
        n_inner_folds=3,
        mlp_epochs=6,
    )
    assert teacher["oof"]["T_Super_Teacher"].shape == (36, n_drugs)
    assert teacher["test"]["T_Super_Teacher"].shape == (12, n_drugs)

    x_s = feats["student_tiers"]["S1_RNA_16"]
    self_oof = build_same_input_self_oof(x_s, bundle, tr_idx, n_inner_folds=3)
    assert self_oof.shape == (36, n_drugs)

    for cond in ("Scratch", "Self_KD", "OOF_KD_Resp", "OOF_KD_Full", "Shuffled_Teacher"):
        vp, tp, n_params = train_student_condition(
            x_s,
            bundle,
            tr_idx,
            va_idx,
            te_idx,
            condition=cond,
            teacher_oof=(None if cond == "Scratch" else teacher["oof"]["T_Super_Teacher"]),
            teacher_manifold=feats["ge_pca"][tr_idx, :16],
            device=device,
            seed=1,
            epochs=6,
        )
        assert vp.shape == (12, n_drugs)
        assert tp.shape == (12, n_drugs)
        assert np.isfinite(tp).all()
        assert n_params > 0
        assert isinstance(EdgeBottleneckStudent(x_s.shape[1], n_drugs).count_deploy_params(), int)
