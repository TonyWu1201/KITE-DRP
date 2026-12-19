"""Comprehensive Stage 2 unit, anti-leakage, contract, and baseline smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from kite_drp.data.fit import fit_stats_for_fold
from kite_drp.data.splits import make_split
from kite_drp.eval.metrics import per_drug_metrics
from kite_drp.v2.baselines import run_single_fold_baselines
from kite_drp.v2.contracts import (
    RunContract,
    assert_disjoint_sets,
    assert_holdout_untouched,
    verify_contract_match,
)
from kite_drp.v2.data.external_screens import compute_common_window_1_minus_auc
from kite_drp.v2.metrics import (
    benjamini_hochberg_fdr,
    evaluate_predictions,
    expected_calibration_error,
    regression_calibration_metrics,
)
from kite_drp.v2.student_inputs import V2DatasetBundle


def test_fit_domain_restriction_excludes_non_pool_cells(tmp_path: Path) -> None:
    cell_lines = pd.DataFrame(
        {
            "cell_line_uid": [f"ACH-{i:06d}" for i in range(12)],
            "source_group": [f"g{i % 6}" for i in range(12)],
            "oncotree_lineage": ["Lung"] * 6 + ["Breast"] * 6,
            "eligible": True,
            "mapped": True,
            "in_main_pool": [True] * 8 + [False] * 4,
        }
    )
    compounds = pd.DataFrame(
        {
            "compound_uid": ["c1", "c2"],
            "target_genes": [["EGFR"], ["TP53"]],
            "scaffold": [None, None],
        }
    )
    labels = pd.DataFrame(
        [
            {
                "cell_line_uid": row.cell_line_uid,
                "compound_uid": c,
                "ln_ic50": float(idx * 100 if not row.in_main_pool else idx),
                "1_minus_auc": float(0.1 + 0.05 * (idx % 5)),
                "eligible_cell_line": True,
                "mapped": True,
                "in_main_pool": bool(row.in_main_pool),
            }
            for idx, row in enumerate(cell_lines.itertuples(index=False))
            for c in ["c1", "c2"]
        ]
    )
    genes = [f"G{i}" for i in range(6)]
    expr = pd.DataFrame(
        np.arange(12 * 6, dtype=np.float32).reshape(12, 6),
        index=cell_lines["cell_line_uid"],
        columns=genes,
    )
    cnv = expr.copy()
    split = make_split("p1_lco", labels=labels, cell_lines=cell_lines, compounds=compounds, seed=0)
    fold = dict(split["folds"][0])

    # Allowed pool = first 8 cells only; perturbing non-pool cells (8..11) MUST NOT change fit stats
    allowed = cell_lines.loc[cell_lines["in_main_pool"], "cell_line_uid"].tolist()
    m1 = fit_stats_for_fold(
        split=split,
        fold=fold,
        labels=labels,
        expression=expr,
        cnv=cnv,
        out_dir=tmp_path / "f1",
        seed=0,
        min_obs_per_compound=1,
        n_hvg=4,
        allowed_cell_ids=allowed,
        restrict_to_main_pool=True,
        label_column="1_minus_auc",
    )
    expr_mod = expr.copy()
    expr_mod.iloc[8:] = 99999.0
    m2 = fit_stats_for_fold(
        split=split,
        fold=fold,
        labels=labels,
        expression=expr_mod,
        cnv=cnv,
        out_dir=tmp_path / "f2",
        seed=0,
        min_obs_per_compound=1,
        n_hvg=4,
        allowed_cell_ids=allowed,
        restrict_to_main_pool=True,
        label_column="1_minus_auc",
    )
    assert m1["fit_scope"]["fingerprint"] == m2["fit_scope"]["fingerprint"]
    assert m1["expr_fingerprint"] == m2["expr_fingerprint"]
    assert m1["n_train_cells"] <= 8


def test_legacy_eval_metrics_scores_constant_pred_zero_and_rejects_nan() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(15):
        y1 = float(rng.uniform(0.0, 1.0))
        y2 = float(rng.uniform(0.0, 1.0))
        rows.append({"compound_uid": "D1", "y_true": y1, "y_pred": y1})
        rows.append({"compound_uid": "D_const", "y_true": y2, "y_pred": 0.42})
    df = pd.DataFrame(rows)
    res = per_drug_metrics(df, min_samples=10)
    assert res["n_drugs"] == 2
    assert res["n_constant_pred_drugs"] == 1
    assert abs(res["scc_mean"] - 0.5) < 1e-6

    df_bad = df.copy()
    df_bad.loc[0, "y_pred"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        per_drug_metrics(df_bad, min_samples=10)


def test_centered_ndcg_eliminates_pan_cytotoxic_drug_shortcut() -> None:
    """Naive DrugMean scores well on raw pan-cytotoxic NDCG@5 but drops after centering."""
    rng = np.random.default_rng(123)
    n_cells, n_drugs = 30, 40
    # 5 pan-cytotoxic drugs have baseline 0.90; 35 drugs have baseline 0.10..0.30
    drug_base = np.concatenate([np.full(5, 0.90), rng.uniform(0.10, 0.30, size=35)])
    personalized = rng.normal(0.0, 0.08, size=(n_cells, n_drugs))
    y_true = np.clip(drug_base[None, :] + personalized, 0.0, 1.0)

    drug_ref_mean = {f"D{d}": float(drug_base[d]) for d in range(n_drugs)}
    rows_naive, rows_good = [], []
    for c in range(n_cells):
        for d in range(n_drugs):
            rows_naive.append(
                {
                    "cell_line_uid": f"C{c}",
                    "compound_uid": f"D{d}",
                    "y_true": float(y_true[c, d]),
                    "y_pred": float(drug_base[d]),  # pure drug mean shortcut!
                }
            )
            rows_good.append(
                {
                    "cell_line_uid": f"C{c}",
                    "compound_uid": f"D{d}",
                    "y_true": float(y_true[c, d]),
                    "y_pred": float(y_true[c, d] + rng.normal(0.0, 0.01)),
                }
            )
    ev_naive = evaluate_predictions(pd.DataFrame(rows_naive), drug_ref_mean=drug_ref_mean)
    ev_good = evaluate_predictions(pd.DataFrame(rows_good), drug_ref_mean=drug_ref_mean)

    # Raw NDCG@5 is compressed near 1.0 even for Naive_DrugMean
    assert ev_naive["per_cell_ndcg5"] > 0.92
    # Centered-NDCG@5 & Personalized Hit@5 expose the huge gap!
    assert ev_good["centered_ndcg5"] - ev_naive["centered_ndcg5"] > 0.30
    assert ev_naive["personalized_hit5"] < 0.20
    assert ev_good["personalized_hit5"] > 0.80


def test_calibration_fdr_and_contracts() -> None:
    y_bin = np.array([0, 0, 1, 1, 0, 1, 1, 0], dtype=float)
    probs = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.85, 0.15], dtype=float)
    ece = expected_calibration_error(y_bin, probs)
    assert 0.0 <= ece < 0.25

    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.05, 0.5, size=500)
    y_true = rng.normal(0.0, sigma)
    cal = regression_calibration_metrics(y_true, np.zeros_like(y_true), sigma)
    assert 0.85 <= cal["picp_90"] <= 0.95
    assert cal["err_unc_spearman"] > 0.3

    q = benjamini_hochberg_fdr([0.001, 0.01, 0.5, 0.9])
    assert q[0] < 0.01 and q[3] <= 1.0 and np.all(np.diff(q) >= -1e-12)

    c1 = RunContract("p1_lco", 0, 0, "1_minus_auc", "a", "b", "c", "d", "e")
    verify_contract_match(c1, c1.to_dict())
    bad = c1.to_dict()
    bad["label_column"] = "ln_ic50"
    with pytest.raises(ValueError, match="provenance contract mismatch"):
        verify_contract_match(c1, bad)

    with pytest.raises(ValueError, match="Leakage violation"):
        assert_disjoint_sets("train", ["A", "B"], "ext", ["B", "C"])


def test_common_window_1_minus_auc_monotonicity_and_bounds() -> None:
    concs = np.array([0.001, 0.01, 0.1, 1.0, 10.0])
    sensitive_viab = np.array([0.9, 0.5, 0.1, 0.02, 0.01])
    resistant_viab = np.array([1.0, 1.0, 0.95, 0.9, 0.85])
    s_val, n_pts, span = compute_common_window_1_minus_auc(concs, sensitive_viab, 0.005, 5.0)
    r_val, _, _ = compute_common_window_1_minus_auc(concs, resistant_viab, 0.005, 5.0)
    assert 0.0 <= r_val < s_val <= 1.0
    assert n_pts >= 3 and span > 2.5

    # Non-overlapping windows must return NaN
    nan_val, _, _ = compute_common_window_1_minus_auc(concs, sensitive_viab, 100.0, 1000.0)
    assert np.isnan(nan_val)


def test_real_external_holdout_lock_is_strictly_disjoint() -> None:
    lock_p = Path("data/processed/v2/external_holdout_lock.json")
    master_p = Path("data/processed/v2/gdsc2_master.parquet")
    if not lock_p.is_file() or not master_p.is_file():
        pytest.skip("WP2 outputs not yet built")
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    master = pd.read_parquet(master_p, columns=["cell_line_uid", "canonical_source_group"])
    assert master["cell_line_uid"].nunique() == 715
    assert_holdout_untouched(
        master["cell_line_uid"].unique(),
        master["canonical_source_group"].unique(),
        lock,
    )
    assert lock["n_holdout_cells_union"] >= 200


def test_stage2_baseline_suite_synthetic_smoke() -> None:
    rng = np.random.default_rng(17)
    n_cells, n_drugs, n_ge, n_panel = 50, 14, 150, 24
    z = rng.normal(size=(n_cells, 4)).astype(np.float32)
    ge = (z @ rng.normal(size=(4, n_ge)) + 0.3 * rng.normal(size=(n_cells, n_ge))).astype(
        np.float32
    )
    cnv = rng.normal(size=(n_cells, n_ge)).astype(np.float32)
    panel_mu = (rng.uniform(size=(n_cells, n_panel)) < 0.15).astype(np.float32)
    w_d = rng.normal(scale=0.15, size=(4, n_drugs)).astype(np.float32)
    y_mat = np.clip(0.4 + z @ w_d + 0.04 * rng.normal(size=(n_cells, n_drugs)), 0.0, 1.0).astype(
        np.float32
    )
    obs = rng.uniform(size=(n_cells, n_drugs)) > 0.08
    bundle = V2DatasetBundle(
        cell_ids=[f"C{i}" for i in range(n_cells)],
        drug_ids=[f"D{j}" for j in range(n_drugs)],
        drug_names={f"D{j}": f"Drug{j}" for j in range(n_drugs)},
        ge=ge,
        cnv=cnv,
        panel_mu=panel_mu,
        panel_cna=cnv[:, :n_panel],
        mut_burden=rng.uniform(size=(n_cells, 1)).astype(np.float32),
        lineage_onehot=np.eye(3, dtype=np.float32)[np.arange(n_cells) % 3],
        lineage_names=["L0", "L1", "L2"],
        cell_lineages=[f"L{i % 3}" for i in range(n_cells)],
        cell_source_groups=[f"G{i}" for i in range(n_cells)],
        ge_genes=[f"G{i}" for i in range(n_ge)],
        panel_genes=[f"G{i}" for i in range(n_panel)],
        drug_morgan=(rng.uniform(size=(n_drugs, 32)) < 0.25).astype(np.float32),
        drug_targets=(rng.uniform(size=(n_drugs, n_ge)) < 0.05).astype(np.float32),
        pairs=pd.DataFrame(),
        y_matrix=np.where(obs, y_mat, np.nan).astype(np.float32),
        obs_mask=obs,
    )
    hw = np.zeros((6, n_ge), dtype=np.float32)
    for k in range(6):
        hw[k, k * 10 : (k + 1) * 10] = 0.1
    res = run_single_fold_baselines(
        bundle,
        np.arange(0, 30, dtype=np.int64),
        np.arange(30, 40, dtype=np.int64),
        np.arange(40, 50, dtype=np.int64),
        protocol="p1_lco",
        seed=0,
        fold_id=0,
        device=torch.device("cpu"),
        hallmark_weights=hw,
        l1000_gene_idx=np.arange(20, dtype=np.int64),
        gbdt_estimators=20,
        nn_epochs=4,
    )
    assert "Ridge_FullGE" in res["metrics"]
    assert "XGBoost_FullOmics" in res["metrics"]
    assert "Legacy_B0_Bilinear" in res["metrics"]
    assert "Legacy_T0_Multimodal" in res["metrics"]
    assert "S2_L1000_978__MLP_Scratch" in res["metrics"]
    assert np.isfinite(res["metrics"]["Ridge_FullGE"]["centered_ndcg5"])
