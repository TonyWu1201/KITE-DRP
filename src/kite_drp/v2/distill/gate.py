"""Fail-closed M2. A test score can stop production but cannot select its inputs."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from kite_drp.v2.distill.assets import cleaned
from kite_drp.v2.distill.protocol import D1_FLOORS, diagnostic_runs
from kite_drp.v2.distill.statistics import (
    source_group_scc_comparisons,
    source_group_scc_vs_constant,
)
from kite_drp.v2.metrics import benjamini_hochberg_fdr
from kite_drp.v2.models.sentinel import pairwise_jaccard

S0_FOLDS = tuple(f"p1_lco_s0_f{i}" for i in range(5))


def paired_d1(
    predictions: Mapping[str, np.ndarray],
    truth: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    *,
    n_boot: int = 5000,
) -> dict:
    if set(folds) != set(S0_FOLDS) or len(groups) != len(folds):
        raise ValueError("D1 requires all five s0 test folds")
    by_group = {}
    for fold, group in zip(folds, groups, strict=True):
        if by_group.setdefault(group, fold) != fold:
            raise ValueError("A source group appears in multiple s0 tests")
    pairs = [(k, "peer/" + k) for k in D1_FLOORS]
    if any(name not in predictions for pair in pairs for name in pair):
        raise ValueError("A fixed historical mean cannot substitute for a paired reproduction")
    contrasts = source_group_scc_comparisons(
        predictions, truth, groups, folds, pairs, n_boot=n_boot, seed=0
    )
    q = benjamini_hochberg_fdr([contrasts[pair]["wilcoxon_p"] for pair in pairs])
    out = {}
    for (name, peer), adj in zip(pairs, q, strict=True):
        previous, floor = D1_FLOORS[name]
        fixed = source_group_scc_vs_constant(
            predictions[name], truth, groups, folds, previous, n_boot=n_boot, seed=0
        )
        paired = contrasts[(name, peer)]
        out[name] = {
            **paired,
            "bh_fdr_q": float(adj),
            "scc": fixed["value"],
            "peer_reproduction_scc": fixed["value"] - paired["delta_mean"],
            "historical_15_fold": fixed,
            "stage1_floor": floor,
        }
    return cleaned(out)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and bool(np.isfinite(x))


def d1_passed(rows: dict) -> bool:
    if set(rows) != set(D1_FLOORS):
        return False
    for name, (historical, probe) in D1_FLOORS.items():
        row = rows.get(name, {})
        required = ("scc", "delta_mean", "ci_low", "ci_high", "bh_fdr_q", "peer_reproduction_scc")
        if not all(_finite(row.get(k)) for k in required):
            return False
        if not (
            row["scc"] >= probe
            and row["scc"] > historical
            and row["delta_mean"] > 0
            and row["ci_high"] >= row["ci_low"] > 0
            and 0 <= row["bh_fdr_q"] < 0.05
            and row.get("n_boot") == 5000
            and row.get("n_boot_valid") == 5000
            and row.get("n_source_groups") == 715
            and row.get("seed") == 0
            and np.isclose(row["scc"] - row["peer_reproduction_scc"], row["delta_mean"])
        ):
            return False
    return True


def diagnose(records: dict, d1: dict) -> dict:
    """Summarize all five frozen confirmations without tuning on cross-fold tests."""
    if set(records) != set(S0_FOLDS):
        raise ValueError("M2 evidence incomplete")
    expected = diagnostic_runs()
    for row in records.values():
        if set(row["entries"]) != set(expected) or not row.get("choices"):
            raise ValueError("Missing D1-D5 ablation or same-fold choices")
    summary = {}
    for name in expected:
        cohort = [records[f]["entries"][name] for f in S0_FOLDS]
        vals = np.asarray([r["metrics"]["per_drug_scc"] for r in cohort], dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Incomplete SCC: {name}")
        summary[name] = {
            "scc": float(vals.mean()),
            "sd": float(vals.std(ddof=1)),
            "fold_scc": vals.tolist(),
            "mean_validation_scc": float(
                np.mean([r["validation"]["per_drug_scc"] for r in cohort])
            ),
        }
    stability = {}
    for k in (64, 128):
        for method in ("attr", "surrogate", "stg", "hvg", "l1000", "cosmic", "random"):
            for seed in range(3 if method == "random" else 1):
                name = f"D3/{method}/{k}/{seed}"
                panels = [r["entries"][name]["indices"] for r in records.values()]
                if any(len(set(p)) != k for p in panels):
                    raise ValueError(f"Incorrect budget: {name}")
                j = pairwise_jaccard(panels)
                off = j[np.triu_indices(5, 1)]
                stability[name] = {"mean": float(off.mean()), "min": float(off.min())}
    j_ok = all(
        stability[f"D3/attr/{k}/0"]["mean"] >= 0.25 and stability[f"D3/attr/{k}/0"]["min"] > 0
        for k in (64, 128)
    )
    size = all(
        r["entries"][f"D1/{tier}"]["metrics"].get("budget_passed") is True
        for r in records.values()
        for tier in D1_FLOORS
    )
    delta = np.subtract(
        summary["D5/S1_128_Lite/strict_anchor"]["fold_scc"],
        summary["D5/S1_128_Lite/cached"]["fold_scc"],
    )
    diff = abs(float(delta.mean()))
    audit = {
        "strict_minus_cached": delta.tolist(),
        "mean_delta": float(delta.mean()),
        "magnitude": "<0.001" if diff < 0.001 else "0.001-0.002" if diff < 0.002 else ">=0.002",
        "production": "strict_only",
    }
    return {
        "d1": d1,
        "diagnostics": summary,
        "jaccard": stability,
        "sensitivity": audit,
        "selector": "attr",
        "selection": "Preregistered attr, same-fold validation for head and loss",
        "checks": {"d1": d1_passed(d1), "panel_stability": j_ok, "deployment": size},
        "passed": d1_passed(d1) and j_ok and size,
    }
