"""Stage 4 fold tables, source-group paired contrasts and auditable Gate G3.

The diagnostic s0 folds overlap the LCO production table. No aggregate is used
to select a model. Missing tests remain unassessed, including deployment results
when only parameter-based size estimates are available.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import scipy

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.distill import statistics
from kite_drp.v2.distill.assets import cleaned, digest, read_json
from kite_drp.v2.distill.protocol import CONTROLS, CORE, D1_FLOORS, production_runs
from kite_drp.v2.metrics import benjamini_hochberg_fdr
from kite_drp.v2.teachers import write_summary

LCO, LTO = "p1_lco", "p4_lto"
FOLDS = {
    LCO: tuple(f"p1_lco_s{s}_f{f}" for s in range(3) for f in range(5)),
    LTO: tuple(f"p4_lto_s0_f{f}" for f in range(9)),
}
SCC, Z5 = "per_drug_scc", "z_centered_ndcg5"
HISTORY = {
    LCO: {"super": 0.3549, "fullge": 0.3259, "l1000": 0.3024},
    LTO: {"super": 0.1849, "fullge": 0.1613, "l1000": 0.1525},
}
MAIN = tuple(k for k in production_runs(s0_fold=False) if k.startswith("main/"))
PANEL_BASES = ("hvg", "random", "l1000", "cosmic")
PANEL_SIZES = (64, 128)
VIEWS = tuple(f"view/V{i}" for i in range(5))
FAMILIES = {
    "controls": [(f"main/{tier}", f"control/{c}/{tier}") for tier in CORE for c in CONTROLS],
    "panels": [
        (f"panel/attr/{k}", f"panel/{method}/{k}") for k in PANEL_SIZES for method in PANEL_BASES
    ],
}
REQUIRED = sorted(
    {
        *MAIN,
        *VIEWS,
        *(f"anchor/{a}" for a in HISTORY[LCO]),
        *(label for pairs in FAMILIES.values() for pair in pairs for label in pair),
    }
)
REPORT = (
    SCC,
    "per_drug_pcc",
    Z5,
    "z_personalized_hit5",
    "z_centered_regret1",
    "mean_centered_ndcg5",
    "mean_personalized_hit5",
    "mean_centered_regret1",
    "global_rmse",
    "global_r2",
    "global_pcc",
    "per_cell_ndcg5",
    "within_drug_err_unc_spearman",
    "err_unc_spearman",
    "picp_90_raw",
    "picp_90",
    "mean_sigma_raw",
    "mean_sigma_cal",
    "n_constant_pred_drugs",
    "deploy_params",
    "int8_mb",
    "est_int8_mb",
    "budget_passed",
)
UNTESTED = "NOT_EVALUATED"


def _number(x) -> bool:
    return isinstance(x, int | float | np.number) and math.isfinite(x)


def _index(records: list[dict]) -> tuple[dict, dict, dict]:
    by_protocol = {p: {} for p in FOLDS}
    reference, tissues = {}, {}
    for row in records:
        p, f, name = row["protocol"], row["fold"], row["label"]
        if p not in FOLDS or f not in FOLDS[p] or not name:
            raise ValueError(f"Unexpected protocol, outer fold or label: {p}/{f}/{name}")
        by_fold = by_protocol[p].setdefault(name, {})
        if f in by_fold:
            raise ValueError(f"Duplicate fold result: {f}/{name}")
        if p == LTO and row.get("tissue") is not None:
            tissue = cleaned(row["tissue"])
            if tissues.setdefault(f, tissue) != tissue:
                raise ValueError(f"Inconsistent LTO tissue for {f}")
        metrics = cleaned({k: v for k, v in row["metrics"].items() if np.isscalar(v) or v is None})
        if "picp_90" not in metrics and "picp_90_cal" in metrics:
            metrics["picp_90"] = metrics["picp_90_cal"]
        pred = None
        if all(row.get(k) is not None for k in ("pred", "y", "groups")):
            truth, pred = np.asarray(row["y"]), np.asarray(row["pred"])
            groups = np.asarray(row["groups"], dtype=object)
            if truth.ndim != 2 or np.isinf(truth).any() or not np.isfinite(truth).any():
                raise ValueError(f"Invalid response matrix in {f}")
            if pred.shape != truth.shape and not (
                name.startswith("panel/random/") and pred.shape == (3, *truth.shape)
            ):
                raise ValueError(f"Misaligned prediction matrix in {f}/{name}")
            statistics._codes(groups, len(truth), "canonical_source_group")
            if not np.isfinite(pred[..., np.isfinite(truth)]).all():
                raise ValueError(f"Non-finite observed prediction in {f}/{name}")
            ref_y, ref_groups = reference.setdefault(f, (truth, groups))
            if not np.array_equal(ref_y, truth, equal_nan=True) or not np.array_equal(
                ref_groups, groups
            ):
                raise ValueError(f"Unpaired responses or source groups in {f}/{name}")
        by_fold[f] = {"metrics": metrics, "pred": pred}
    return by_protocol, reference, tissues


def _aggregate_random(rows: dict, folds: tuple[str, ...]) -> None:
    """Random-K baseline averages scores from three independent K-gene panels."""
    for k in (32, 64, 128, 256):
        name = f"panel/random/{k}"
        for fold in folds:
            seeds = [rows.get(f"{name}/{s}", {}).get(fold) for s in range(3)]
            if not all(seeds):
                continue
            keys = set.intersection(*(set(r["metrics"]) for r in seeds))
            metrics = {}
            for key in sorted(keys):
                samples = [r["metrics"][key] for r in seeds]
                if all(_number(v) for v in samples):
                    metrics[key] = float(np.mean(samples))
                elif all(v == samples[0] for v in samples):
                    metrics[key] = samples[0]
            pred = None
            if all(r["pred"] is not None for r in seeds):
                pred = np.stack([r["pred"] for r in seeds])
            rows.setdefault(name, {})[fold] = {"metrics": metrics, "pred": pred}


def _summarize(by_fold: dict, expected: tuple[str, ...]) -> dict:
    details = {f: by_fold[f]["metrics"] for f in expected if f in by_fold}
    keys = set(REPORT)
    for metrics in details.values():
        keys.update(k for k, v in metrics.items() if _number(v))
    mean, sd, counts = {}, {}, {}
    for key in sorted(keys):
        values = [m[key] for m in details.values() if _number(m.get(key))]
        mean[key] = float(np.mean(values)) if values else None
        sd[key] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        counts[key] = len(values)
    missing = [f for f in expected if f not in details]
    return {
        "n": len(details),
        "complete": not missing,
        "missing_folds": missing,
        "mean": mean,
        "sd": sd,
        "counts": counts,
        "per_fold": details,
    }


def _complete_mean(row: dict, metric: str) -> float | None:
    return row["mean"].get(metric) if row["counts"].get(metric) == row["n"] else None


def _retention(table: dict, p: str) -> None:
    for row in table.values():
        ratios, historical = {}, {}
        for ref, metric, key in (
            ("super", SCC, "super"),
            ("fullge", SCC, "fullge"),
            ("l1000", SCC, "l1000"),
            ("super", Z5, "z_ndcg5_super"),
        ):
            anchor = table.get(f"anchor/{ref}", {}).get("per_fold", {})
            values = [anchor.get(f, {}).get(metric) for f in row["per_fold"]]
            denom = float(np.mean(values)) if values and all(map(_number, values)) else None
            value = _complete_mean(row, metric)
            ratios[key] = (
                value / denom if value is not None and denom is not None and denom > 0 else None
            )
            if metric == SCC:
                historical[key] = (
                    value / HISTORY[p][ref] if value is not None and row["complete"] else None
                )
        row["retention"] = ratios
        row["historical_retention"] = historical


def _stage1_s0(lco: dict) -> dict:
    result = {}
    for tier, (peer, probe) in D1_FLOORS.items():
        for name in (f"main/{tier}", f"D1/{tier}"):
            rows = lco.get(name, {}).get("per_fold", {})
            scc = [rows.get(f, {}).get(SCC) for f in FOLDS[LCO][:5]]
            mean = float(np.mean(scc)) if all(map(_number, scc)) else None
            result[name] = {
                "s0_fold_mean": mean,
                "stage1": probe,
                "peer": peer,
                "delta_stage1": mean - probe if mean is not None else None,
                "delta_peer": mean - peer if mean is not None else None,
                "comparison": "historical point references only, no paired significance",
            }
    return result


def _check_fold_groups(reference: dict) -> list[str]:
    """A source group can repeat across LCO seeds, never across test folds of one seed."""
    seen, violations = {}, []
    for fold, (_, groups) in sorted(reference.items()):
        split = fold.rsplit("_f", 1)[0]
        previous = seen.setdefault(split, set())
        if previous.intersection(groups):
            violations.append(f"{fold} shares test groups within {split}")
        previous.update(groups)
    if all(f in reference for f in FOLDS[LCO]) and any(
        seen[f"{LCO}_s{s}"] != seen[f"{LCO}_s0"] for s in (1, 2)
    ):
        violations.append("LCO repeats have different source-group populations")
    return violations


def _one_batch(
    predictions: dict,
    y: np.ndarray,
    groups: np.ndarray,
    fold_ids: np.ndarray,
    pairs: list,
    n_boot: int,
    cache_dir: Path | None,
) -> dict:
    """Cache one contrasted tier with its controls. Verify inputs and output independently."""
    path = None
    if cache_dir is not None:
        schema = {
            "n_boot": n_boot,
            "seed": 0,
            "pairs": pairs,
            "code": [sha256_file(__file__), sha256_file(statistics.__file__)],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "fold_ids": fold_ids.tolist(),
            "groups": cleaned(groups),
        }
        h = hashlib.sha256(digest(schema).encode())
        for label, array in [("y", y), *sorted(predictions.items())]:
            h.update(str((label, array.shape, array.dtype)).encode())
            h.update(np.ascontiguousarray(array))
        key = h.hexdigest()
        path = Path(cache_dir) / f"paired_{key}.json"
        if path.is_file():
            saved = read_json(path)
            if saved.get("input") != key or saved.get("digest") != digest(saved.get("result")):
                raise ValueError(f"Invalid paired-statistics cache: {path.name}")
            return saved["result"]
    stats = statistics.source_group_scc_comparisons(
        predictions, y, groups, fold_ids, pairs, n_boot=n_boot, seed=0, complete_draws=True
    )
    result = {b: cleaned(stats[a, b]) for a, b in pairs}
    if path is not None:
        write_summary(path, {"input": key, "digest": digest(result), "result": result})
    return result


def _paired(
    rows: dict, reference: dict, folds: tuple[str, ...], n_boot: int, cache_dir: Path | None
) -> dict:
    """One family per protocol and comparison type, separately at each inference level."""
    tests = {}
    for family, planned in FAMILIES.items():
        for a, b in planned:
            tests[b] = {"a": a, "b": b, "family": family, "status": "Blocked", "bh_fdr_q": None}
        for target in sorted({a for a, _ in planned}):
            pairs = [
                (a, b)
                for a, b in planned
                if a == target
                and all(
                    rows.get(name, {}).get(f, {}).get("pred") is not None
                    and (not name.startswith("panel/random/") or rows[name][f]["pred"].ndim == 3)
                    for name in (a, b)
                    for f in folds
                )
            ]
            if not pairs:
                continue
            if any(np.isfinite(reference[f][0]).sum(0).max(initial=0) < 10 for f in folds):
                for _, b in pairs:
                    tests[b]["reason"] = "A fold has no drug with ten observations"
                continue
            y = np.concatenate([reference[f][0] for f in folds])
            groups = np.concatenate([reference[f][1] for f in folds])
            ids = np.concatenate([np.repeat(f, len(reference[f][0])) for f in folds])
            preds = {
                name: np.concatenate([rows[name][f]["pred"] for f in folds], axis=-2)
                for name in {k for pair in pairs for k in pair}
            }
            result = _one_batch(preds, y, groups, ids, pairs, n_boot, cache_dir)
            for a, b in pairs:
                for name, key in ((a, "mean_a"), (b, "mean_b")):
                    scores = [rows[name][f]["metrics"].get(SCC) for f in folds]
                    if all(map(_number, scores)) and not np.isclose(
                        np.mean(scores), result[b][key], rtol=1e-6, atol=1e-7
                    ):
                        raise ValueError(f"Stored SCC and predictions disagree for {name}")
                tests[b].update(result[b], status="Done")
        for level in (None, "fold_level", "drug_level"):
            entries = [tests[b] if level is None else tests[b].get(level, {}) for _, b in planned]
            # Unavailable comparisons occupy their prespecified positions with p=1,
            # but never receive a q-value or count as measured.
            pvalues = [e.get("wilcoxon_p") for e in entries]
            qvalues = benjamini_hochberg_fdr([p if _number(p) else 1.0 for p in pvalues])
            for entry, p, q in zip(entries, pvalues, qvalues, strict=True):
                if entry:
                    entry["bh_fdr_q"] = float(q) if _number(p) else None
    return tests


def _check(
    checks: dict, name: str, value, criterion: str, passed: bool | None, *, failure: str = "FAIL"
) -> None:
    checks[name] = {
        "value": value,
        "criterion": criterion,
        "status": UNTESTED if passed is None else "PASS" if passed else failure,
    }


def _threshold(checks: dict, name: str, value, limit: float, *, strict: bool = False) -> None:
    passed = (value > limit if strict else value >= limit) if _number(value) else None
    _check(checks, name, value, f"{'>' if strict else '>='} {limit}", passed)


def _decision(rows: dict) -> str:
    states = {item["status"] for item in rows.values()}
    return next((s for s in ("FAIL", UNTESTED, "CONDITIONAL") if s in states), "PASS")


def _effect(test: dict) -> dict:
    return {k: test.get(k) for k in ("delta_mean", "ci_low", "ci_high", "bh_fdr_q", "n_boot_valid")}


def _significant(test: dict, *, ci: bool = False) -> bool | None:
    if not _number(test.get("bh_fdr_q")) or test.get("n_boot_valid") != 5000:
        return None
    return test["delta_mean"] > 0 and test["bh_fdr_q"] < 0.05 and (not ci or test["ci_low"] > 0)


def _distillation(paired: dict) -> dict:
    checks = {}
    for _, baseline in FAMILIES["controls"]:
        a, b = paired[LCO][baseline], paired[LTO][baseline]
        _check(
            checks,
            f"{LCO}/{baseline}",
            _effect(a),
            "CI low > 0 and q < 0.05",
            _significant(a, ci=True),
        )
        _threshold(checks, f"{LTO}/{baseline}", b.get("delta_mean"), 0.0, strict=True)
    return checks


def _accuracy(lco: dict) -> dict:
    checks = {}
    sentinel = lco["main/S1_128_Lite"]
    _threshold(checks, "S1_128_Lite/scc", _complete_mean(sentinel, SCC), 0.295)
    _threshold(checks, "S1_128_Lite/z_ndcg5_super", sentinel["retention"]["z_ndcg5_super"], 0.9)
    for key in ("historical_retention", "retention"):
        _threshold(checks, f"S1_128_Lite/{key}/super", sentinel[key]["super"], 0.83)
        _threshold(checks, f"S1_128_Lite/{key}/fullge", sentinel[key]["fullge"], 0.90)
        for tier in ("S2_256_Lite", "S2_L1000_Standard"):
            ratios = lco[f"main/{tier}"][key]
            _threshold(checks, f"{tier}/{key}/l1000", ratios["l1000"], 1.0, strict=True)
            _threshold(checks, f"{tier}/{key}/super", ratios["super"], 0.87)
    return checks


def _panels(paired: dict, jaccard: dict) -> dict:
    checks = {}
    for k in PANEL_SIZES:
        for p in FOLDS:
            key = f"{p}/{k}"
            jac = jaccard.get(key)
            _check(
                checks,
                key + "/jaccard",
                jac,
                "0.25 <= J <= 1",
                0.25 <= jac <= 1 if _number(jac) else None,
            )
            minimum = jaccard.get(key + "/min")
            _check(
                checks,
                key + "/min_jaccard",
                minimum,
                "AC-09 requires positive overlap for every pair of folds",
                0 < minimum <= jac + 1e-12 if _number(minimum) and _number(jac) else None,
            )
            for method in ("random", "cosmic"):
                test = paired[p][f"panel/{method}/{k}"]
                _check(
                    checks,
                    f"{key}/{method}",
                    _effect(test),
                    "delta > 0 and q < 0.05",
                    _significant(test),
                )
        hvg = {p: paired[p][f"panel/hvg/{k}"] for p in FOLDS}
        wins = [_significant(t) for t in hvg.values()]
        passed = True if True in wins else None if None in wins else False
        lco_gain = hvg[LCO].get("delta_mean")
        _check(
            checks,
            f"hvg/{k}",
            {p: _effect(t) for p, t in hvg.items()},
            "delta > 0 and q < 0.05 on at least one protocol",
            passed,
            failure="CONDITIONAL" if _number(lco_gain) and lco_gain > 0 else "FAIL",
        )
    return checks


def _safety(
    tables: dict,
    paired: dict,
    rows: dict,
) -> tuple[dict, dict]:
    checks, diagnostics = {}, {}
    s0 = paired[LCO]["control/scratch/S0_Lite"]
    _threshold(checks, "S0/delta_vs_scratch", s0.get("delta_mean"), 0.030)
    q = s0.get("bh_fdr_q")
    _check(checks, "S0/q_vs_scratch", q, "q < 0.01", q < 0.01 if _number(q) else None)
    _threshold(
        checks,
        "S0/vs_DNA_Ridge",
        _complete_mean(tables[LCO]["main/S0_Lite"], SCC),
        0.1718,
        strict=True,
    )
    for p in FOLDS:
        diag = diagnostics[p] = {}
        for metric in ("mean_sigma_raw", "mean_sigma_cal"):
            v = [_complete_mean(tables[p][name], metric) for name in VIEWS]
            valid = all(map(_number, v))
            by_count = [v[0], v[1], (v[2] + v[3]) / 2, v[4]] if valid else None
            diag[metric] = {
                "v0_to_v4": v,
                "counts_0_1_3_4": by_count,
                "strict_v0_to_v4": bool(np.all(np.diff(v) > 0)) if valid else None,
            }
            passed = (
                (
                    0 < v[0] < v[1] < v[2] < v[4]
                    and v[0] < v[3] < v[4]
                    and bool(np.all(np.diff(by_count) > 0))
                )
                if valid
                else None
            )
            _check(
                checks,
                f"{p}/{metric}",
                v,
                "strict nested paths V0-V1-V2-V4, V0-V3-V4 and count means 0,1,3,4",
                passed,
            )
        for name in VIEWS:
            row = tables[p][name]
            picp = _complete_mean(row, "picp_90")
            within = _complete_mean(row, "within_drug_err_unc_spearman")
            _check(
                checks,
                f"{p}/{name}/PICP90",
                picp,
                "[0.86, 0.94]",
                0.86 <= picp <= 0.94 if _number(picp) else None,
            )
            _check(
                checks,
                f"{p}/{name}/within_drug",
                within,
                "within-drug error-uncertainty SCC > 0",
                within > 0 if _number(within) else None,
                failure="CONDITIONAL" if name == "view/V4" and within == 0 else "FAIL",
            )
        finite = all(np.isfinite(r["pred"]).all() for r in rows[p]["view/V4"].values())
        _check(checks, f"{p}/V4_finite", finite, "all predictions finite", finite)
        for name in MAIN:
            counts = [r.get("n_constant_pred_drugs") for r in tables[p][name]["per_fold"].values()]
            _check(
                checks,
                f"{p}/{name}/constant_drugs",
                counts,
                "zero in each fold",
                all(c == 0 for c in counts) if all(map(_number, counts)) else None,
            )
    return checks, diagnostics


def _deployment(tables: dict, compliance: dict) -> dict:
    checks = {}
    for key in (
        "m2_passed",
        "data_complete",
        "independent_test",
        "pytest_passed",
        "ruff_passed",
        "onnx_passed",
        "leakage_passed",
        "strict_oof_passed",
    ):
        value = compliance.get(key)
        _check(checks, key, value, "verified", value if isinstance(value, bool) else None)
    for p in FOLDS:
        refs = [
            r.get("centered_ref_source")
            for name in REQUIRED
            for r in tables[p][name]["per_fold"].values()
        ]
        ok = None if None in refs else all(k == "train_fold" for k in refs)
        _check(checks, f"{p}/train_references", ok, "all references derived from train only", ok)
    for name in MAIN:
        limits = (650_000, 0.85) if name.endswith("_Lite") else (1_350_000, 1.50)
        values = [r for p in FOLDS for r in tables[p][name]["per_fold"].values()]
        for key, limit in zip(("deploy_params", "int8_mb"), limits, strict=True):
            measured = [r.get(key) for r in values]
            complete = all(map(_number, measured))
            passed = all(0 < v <= limit for v in measured) if complete else None
            _check(
                checks,
                f"{name}/{key}",
                max(measured) if complete else None,
                f"0 < measured <= {limit} every fold",
                passed,
            )
        budget = [r.get("budget_passed") for r in values]
        passed = all(budget) if all(isinstance(v, bool) for v in budget) else None
        _check(checks, f"{name}/budget", passed, "deployment audit passed every fold", passed)
    return checks


def _stretch(tables: dict, paired: dict, compliance: dict) -> dict:
    """Report the prespecified aspirational targets without changing release criteria."""
    out = {f"G3-{i}": {} for i in range(1, 6)}
    for control in ("scratch", "imputation"):
        test = paired[LTO][f"control/{control}/S1_128_Lite"]
        _check(
            out["G3-1"],
            f"LTO_vs_{control}",
            _effect(test),
            "delta > 0 and q < 0.05",
            _significant(test),
        )
    lco = tables[LCO]
    _threshold(out["G3-2"], "S1_128_Lite/scc", _complete_mean(lco["main/S1_128_Lite"], SCC), 0.3024)
    high = [
        _complete_mean(lco[f"main/{name}"], SCC) for name in ("S2_256_Lite", "S2_L1000_Standard")
    ]
    _threshold(
        out["G3-2"],
        "best_prespecified_S2/scc",
        max(high) if all(map(_number, high)) else None,
        0.3194,
    )
    for p in FOLDS:
        for k in PANEL_SIZES:
            for method in ("hvg", "l1000"):
                test = paired[p][f"panel/{method}/{k}"]
                _check(
                    out["G3-3"],
                    f"{p}/{k}/{method}",
                    _effect(test),
                    "delta > 0 and q < 0.05",
                    _significant(test),
                )
    _threshold(out["G3-4"], "S0/scc", _complete_mean(lco["main/S0_Lite"], SCC), 0.240, strict=True)
    hall = compliance.get("hallmark_pcc", _complete_mean(lco["main/S1_128_Lite"], "hallmark_pcc"))
    _threshold(out["G3-4"], "S1_128_Lite/hallmark_pcc", hall, 0.75)
    measured = [
        r.get("int8_mb") for p in FOLDS for r in tables[p]["main/S1_128_Lite"]["per_fold"].values()
    ]
    size = max(measured) if all(map(_number, measured)) else None
    _check(
        out["G3-5"],
        "S1_128_Lite/int8_mb",
        size,
        "measured maximum <= 0.65 MB",
        0 < size <= 0.65 if size is not None else None,
    )
    return out


def _gate(tables: dict, paired: dict, rows: dict, compliance: dict, n_boot: int) -> dict:
    missing, reasons = {}, []
    for p, expected in FOLDS.items():
        missing[p] = {}
        for name in REQUIRED:
            absent = []
            for f in expected:
                pred = rows[p].get(name, {}).get(f, {}).get("pred")
                if pred is None or (name.startswith("panel/random/") and pred.ndim != 3):
                    absent.append(f)
            if absent:
                missing[p][name] = absent
    if any(missing.values()):
        reasons.append("Missing aligned predictions for required models or random-panel replicates")
    if tables["group_violations"]:
        reasons.extend(tables["group_violations"])
    if n_boot != 5000:
        reasons.append("Formal inference requires 5000 draws")
    tissues = [t["tissue"] for t in tables["lto_by_tissue"].values()]
    if not all(tissues) or len(set(map(str, tissues))) != len(FOLDS[LTO]):
        reasons.append("Missing or duplicate LTO tissue names")
    if compliance.get("data_complete") is False:
        reasons.append("The input manifest is incomplete")
    gate = {
        "status": UNTESTED,
        "eligible_for_stage5": False,
        "missing_records": missing,
        "reasons": reasons,
        "interpretation": (
            "Independence is fold-specific. M2 used p1_lco_s0, also reported in M3. "
            "These overlapping folds are not an independent replication. Historical "
            "Stage 1 point references permit descriptive comparisons only. V2 and V3 "
            "both lack three molecular blocks. A constant V4 prior gives no within-drug "
            "uncertainty ordering, requiring explicit review. Stage 5 requires user sign-off."
        ),
    }
    if reasons:
        for i in range(1, 6):
            gate[f"G3-{i}"] = {"status": UNTESTED, "checks": {}}
        return gate
    safety, diagnostics = _safety(tables, paired, rows)
    dimensions = {
        "G3-1": _distillation(paired),
        "G3-2": _accuracy(tables[LCO]),
        "G3-3": _panels(paired, tables["jaccard"]),
        "G3-4": safety,
        "G3-5": _deployment(tables, compliance),
    }
    stretch = _stretch(tables, paired, compliance)
    for name, checks in dimensions.items():
        gate[name] = {"status": _decision(checks), "checks": checks, "stretch": stretch[name]}
    gate["G3-4"]["view_diagnostics"] = diagnostics
    gate["status"] = _decision({name: gate[name] for name in dimensions})
    gate["eligible_for_stage5"] = gate["status"] == "PASS"
    return gate


def analyze(
    records: list[dict],
    *,
    n_boot: int = 5000,
    jaccard: dict[str, float] | None = None,
    compliance: dict | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[dict, dict, dict]:
    """Return strict-JSON fold summaries, grouped tests and a fail-closed Gate G3.

    Inputs are scalar metrics plus aligned test matrices (pred, y, groups) for
    each protocol/fold/label. Mask unobserved responses with NaN. Supply one row
    per random panel seed. Only the output tables and aggregate tests are saved.
    The attr panel Jaccard mean uses key protocol/K, and its minimum uses protocol/K/min.
    """
    if n_boot < 1:
        raise ValueError("Require a positive bootstrap count")
    rows, reference, tissues = _index(records)
    violations = _check_fold_groups(reference)
    tables = {
        "historical_scc": HISTORY,
        "jaccard": cleaned(jaccard or {}),
        "group_violations": violations,
        "method": (
            "Equal-fold means and sample SD. Metric counts disclose missing values. "
            "Retention uses matched folds and ratios of means. Historical retention uses "
            "the original published project thresholds separately. Random-K uses mean "
            "scores over three panels. No prediction ensemble across panels."
        ),
    }
    paired = {
        "method": (
            "SCC difference A minus B. Resample source groups jointly across seeds. "
            "Re-rank predictions and targets within each fold and drug on every draw. "
            "Condition on all folds having at least one eligible drug. Keep the first "
            "n_boot estimable draws in the seed-0 stream, with up to 500 extra attempts. "
            "Also report the interval from the first n_boot attempts and rejection counts. "
            "Two-sided Wilcoxon on source-group jackknife pseudovalues is approximate. "
            "Fold and drug tests are separate diagnostics. BH per protocol, comparison "
            "family (16 controls, 8 panels) and level. Missing p-values reserve p=1 positions."
        ),
        "n_boot": n_boot,
        "seed": 0,
    }
    for p, folds in FOLDS.items():
        _aggregate_random(rows[p], folds)
        table = {label: _summarize(data, folds) for label, data in sorted(rows[p].items())}
        _retention(table, p)
        tables[p] = table
        paired[p] = _paired(
            {} if violations else rows[p],
            reference,
            folds,
            n_boot,
            Path(cache_dir) if cache_dir is not None else None,
        )
    tables["stage1_s0"] = _stage1_s0(tables[LCO])
    tables["lto_by_tissue"] = {
        f: {
            "tissue": tissues.get(f),
            "metrics": {
                name: summary["per_fold"][f]
                for name, summary in tables[LTO].items()
                if f in summary["per_fold"]
            },
        }
        for f in FOLDS[LTO]
    }
    gate = _gate(tables, paired, rows, cleaned(compliance or {}), n_boot)
    return cleaned(tables), cleaned(paired), cleaned(gate)
