"""Stage 4 table, grouped inference and gate contracts using synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kite_drp.v2.distill import analysis
from kite_drp.v2.distill.analysis import FOLDS, LCO, LTO, SCC, Z5, analyze


def _row(fold: str, label: str, *, score: float = 1.0, n: int = 28) -> dict:
    protocol, number = fold[:6], int(fold[-1])
    truth = np.arange(n * 4, dtype=float).reshape(n, 4) / (4 * n)
    truth[0, 1] = np.nan
    pred = np.nan_to_num(truth) * score
    return {
        "protocol": protocol,
        "fold": fold,
        "label": label,
        "tissue": None if protocol == LCO else f"tissue_{number}",
        "groups": np.arange(n) + n * number,
        "pred": pred,
        "y": truth,
        "metrics": {
            SCC: score,
            Z5: 0.6,
            "centered_ref_source": "train_fold",
            "global_rmse": 0.1,
            "n_constant_pred_drugs": 0,
            "per_drug_pcc": score,
            "picp_90": 0.90,
            "within_drug_err_unc_spearman": 0.15,
            "mean_sigma_raw": 0.2,
            "mean_sigma_cal": 0.21,
            "deploy_params": 420_000,
            "int8_mb": 0.64,
            "est_int8_mb": 0.60,
            "budget_passed": True,
        },
    }


def test_missing_evidence_is_not_a_pass_and_tables_are_strict_json() -> None:
    empty = analyze([])
    assert empty[2]["status"] == "NOT_EVALUATED"
    assert not empty[2]["eligible_for_stage5"]
    f = FOLDS[LCO][0]
    one = _row(f, "main/S0_Lite")
    one["metrics"]["global_rmse"] = np.nan
    anchor = _row(f, "anchor/super")
    anchor["metrics"][Z5] = 0.8
    tables, paired, gate = analyze([one, anchor])
    json.dumps([tables, paired, gate], allow_nan=False)
    partial = tables[LCO]["main/S0_Lite"]
    assert not partial["complete"] and partial["n"] == 1
    assert partial["mean"]["global_rmse"] is None and partial["sd"][SCC] is None
    assert partial["retention"]["z_ndcg5_super"] == pytest.approx(0.75)
    assert partial["retention"]["fullge"] is None
    assert partial["historical_retention"]["super"] is None
    assert paired[LCO]["control/scratch/S0_Lite"]["status"] == "Blocked"
    assert gate["status"] == gate["G3-2"]["status"] == "NOT_EVALUATED"


def test_unpaired_predictions_duplicate_rows_and_test_group_leaks_are_rejected() -> None:
    fold = FOLDS[LCO][0]
    a = _row(fold, "main/S1_128_Lite")
    b = _row(fold, "control/scratch/S1_128_Lite")
    with pytest.raises(ValueError, match="Duplicate"):
        analyze([a, a])
    with pytest.raises(ValueError, match="Unpaired"):
        analyze([a, {**b, "groups": b["groups"][::-1]}])
    with pytest.raises(ValueError, match="Unpaired"):
        analyze([a, {**b, "y": b["y"] + 0.01}])
    with pytest.raises(ValueError, match="Misaligned"):
        analyze([a, {**b, "pred": b["pred"].T}])
    with pytest.raises(ValueError, match="Non-finite"):
        analyze([a, {**b, "pred": b["pred"] * np.nan}])
    tables, _, gate = analyze([a, {**b, "fold": FOLDS[LCO][1]}])
    assert tables["group_violations"] and gate["status"] == "NOT_EVALUATED"


def test_full_lco_paired_draws_random_panel_averaging_and_cache_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = []
    for fold in FOLDS[LCO]:
        records.extend(
            [
                _row(fold, "main/S0_Lite"),
                _row(fold, "control/scratch/S0_Lite", score=-1),
                _row(fold, "panel/attr/64"),
                _row(fold, "panel/random/64/0"),
                _row(fold, "panel/random/64/1", score=-1),
                _row(fold, "panel/random/64/2", score=0),
            ]
        )
        # An invalid prediction ensemble would score 1 rather than the true panel mean of 0.
        records[-2]["pred"] *= 0.25
    tables, paired, gate = analyze(records, n_boot=48, cache_dir=tmp_path)
    assert tables[LCO]["panel/random/64"]["mean"][SCC] == pytest.approx(0)
    assert paired[LCO]["panel/random/64"]["delta_mean"] == pytest.approx(1)
    test = paired[LCO]["control/scratch/S0_Lite"]
    assert test["delta_mean"] == pytest.approx(2)
    assert test["n_source_groups"] == 5 * 28
    assert test["fold_level"]["n_units"] == 15
    assert test["drug_level"]["n_units"] == 4
    assert test["bh_fdr_q"] == pytest.approx(16 * test["wilcoxon_p"], abs=1e-100)
    assert gate["status"] == "NOT_EVALUATED"
    files = list(tmp_path.glob("paired_*.json"))
    assert len(files) == 2
    with pytest.raises(ValueError, match="Stored SCC"):
        bad = {**records[0], "metrics": {**records[0]["metrics"], SCC: 0.7}}
        analyze([bad, *records[1:]], n_boot=48, cache_dir=tmp_path)

    def no_recompute(*args, **kwargs):
        raise AssertionError("Cache miss")

    monkeypatch.setattr(analysis.statistics, "source_group_scc_comparisons", no_recompute)
    assert analyze(list(reversed(records)), n_boot=48, cache_dir=tmp_path)[1] == paired
    with pytest.raises(AssertionError, match="Cache miss"):
        analyze(records, n_boot=49, cache_dir=tmp_path)
    saved = json.loads(files[0].read_text(encoding="utf-8"))
    saved["result"] = {}
    files[0].write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid paired"):
        analyze(records, n_boot=48, cache_dir=tmp_path)


def _all_inputs() -> list[dict]:
    """Gate logic fixtures only. Paired-statistic correctness is tested independently."""
    records = []
    for p, folds in FOLDS.items():
        for fold in folds:
            for name in analysis.REQUIRED:
                if name.startswith("panel/random/"):
                    records.extend(_row(fold, f"{name}/{s}") for s in range(3))
                    continue
                value = (
                    analysis.HISTORY[p].get(name.split("/")[-1], 0.32)
                    if name.startswith("anchor/")
                    else 0.32
                )
                r = _row(fold, name, score=value)
                if name.startswith("view/"):
                    i = int(name[-1])
                    sigma = [1.0, 2.0, 3.5, 3.0, 4.0][i]
                    r["metrics"].update(mean_sigma_raw=sigma, mean_sigma_cal=sigma * 1.2)
                    if i == 4:
                        r["metrics"]["within_drug_err_unc_spearman"] = 0.0
                        r["metrics"]["n_constant_pred_drugs"] = 4
                        r["pred"][:] = 0.5
                records.append(r)
    return records


def _evidence(*args, **kwargs):
    return {
        name: {
            "delta_mean": 0.04,
            "bh_fdr_q": 0.001,
            "ci_low": 0.01,
            "ci_high": 0.09,
            "n_boot_valid": 5000,
        }
        for family in analysis.FAMILIES.values()
        for _, name in family
    }


@pytest.mark.parametrize("minimum, expected", [(None, "NOT_EVALUATED"), (0.0, "FAIL")])
def test_panel_mean_cannot_hide_missing_or_zero_overlap(minimum, expected):
    paired = {p: _evidence() for p in FOLDS}
    jac = {f"{p}/{k}": 0.30 for p in FOLDS for k in (64, 128)}
    jac.update({f"{key}/min": 0.20 for key in jac})
    jac["p4_lto/64/min"] = minimum
    checks = analysis._panels(paired, jac)
    assert checks["p4_lto/64/jaccard"]["status"] == "PASS"
    assert checks["p4_lto/64/min_jaccard"]["status"] == expected
    assert analysis._decision(checks) == expected


def test_gate_requires_actual_measurements_and_discloses_all_missing_prior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(analysis, "_paired", _evidence)
    rows = _all_inputs()
    jac = {f"{p}/{k}": 0.26 for p in FOLDS for k in (64, 128)}
    jac.update({f"{key}/min": 0.20 for key in jac})
    compliance = dict.fromkeys(
        (
            "m2_passed",
            "data_complete",
            "independent_test",
            "pytest_passed",
            "ruff_passed",
            "onnx_passed",
            "leakage_passed",
            "strict_oof_passed",
        ),
        True,
    )
    tables, _, gate = analyze(rows, jaccard=jac, compliance=compliance)
    assert len(tables["lto_by_tissue"]) == 9
    assert tables["lto_by_tissue"][FOLDS[LTO][3]]["tissue"] == "tissue_3"
    assert tables[LCO]["main/S0_Lite"]["retention"]["super"] == pytest.approx(0.32 / 0.3549)
    assert tables["stage1_s0"]["main/S0_Lite"]["delta_stage1"] == pytest.approx(0.32 - 0.2354)
    assert gate["G3-1"]["status"] == gate["G3-2"]["status"] == gate["G3-3"]["status"] == "PASS"
    assert gate["G3-4"]["status"] == gate["status"] == "CONDITIONAL"
    assert gate["G3-4"]["view_diagnostics"][LCO]["mean_sigma_raw"]["strict_v0_to_v4"] is False
    assert gate["G3-5"]["status"] == "PASS"
    assert gate["G3-4"]["stretch"]["S1_128_Lite/hallmark_pcc"]["status"] == "NOT_EVALUATED"
    assert gate["G3-5"]["stretch"]["S1_128_Lite/int8_mb"]["status"] == "PASS"
    assert not gate["eligible_for_stage5"]
    assert analyze(rows[:-1], jaccard=jac, compliance=compliance)[2]["status"] == "NOT_EVALUATED"
    assert (
        analyze(rows, n_boot=250, jaccard=jac, compliance=compliance)[2]["status"]
        == "NOT_EVALUATED"
    )
    assert analyze(rows, jaccard=jac)[2]["G3-5"]["status"] == "NOT_EVALUATED"
    first = next(r for r in rows if r["label"] == "main/S1_128_Lite")
    first["metrics"].pop("int8_mb")
    result = analyze(rows, jaccard=jac, compliance=compliance)[2]
    assert result["G3-5"]["status"] == "NOT_EVALUATED"  # estimate alone is insufficient
    first["metrics"]["int8_mb"] = 0.88
    first["metrics"]["n_constant_pred_drugs"] = 2
    jac["p4_lto/128"] = 0.0
    for r in rows:
        if r["label"] == "anchor/super":
            r["metrics"][SCC] = 0.40  # historical floor passes, matched retention does not
    failed = analyze(rows, jaccard=jac, compliance=compliance)[2]
    assert failed["status"] == "FAIL"
    assert all(failed[f"G3-{i}"]["status"] == "FAIL" for i in range(2, 6))
