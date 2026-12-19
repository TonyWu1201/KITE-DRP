"""Recompute exploratory B minus A inference, with no model fitting or selection.

Run at repository root using the local project interpreter.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

SEED = 0
N_BOOT = 5000
NAME = "fm_ablation_ridge_ab_paired_partial.json"


def main() -> None:
    from scripts.v2 import run_stage4_ridge_ab as ab

    from kite_drp.v2 import metrics
    from kite_drp.v2.distill import statistics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse verified protocol estimates")
    args = parser.parse_args()
    started = perf_counter()
    assets, folds = ab.load_inputs()
    b = assets.bundle
    groups = np.asarray(assets.canonical_source_groups)
    root = ab.OUT
    if root.resolve() != root:
        raise ValueError("Unexpected private evidence directory")
    summary = ab.restore(root / ab.SUMMARY)
    spec = summary["provenance"]
    if (
        not summary["partial"]
        or summary["fm_ablation_complete"]
        or summary["n_configurations"] != 48
        or summary["n_folds"] != len(folds)
        or summary["contract"] != ab.digest(spec)
        or spec["canonical_group_sha256"] != ab.digest(assets.canonical_source_groups)
        or spec["script_sha256"] != ab.sha256_file(ab.__file__)
        or spec["four_arm_script_sha256"] != ab.sha256_file(ab.fm.__file__)
        or spec["input_sha256"] != ab.INPUT_FILES
        or spec["mirror_sha256_lf"] != ab.MIRRORS
    ):
        raise ValueError("A/B provenance mismatch")
    provenance = {
        "summary_sha256": ab.sha256_file(root / ab.SUMMARY),
        "script_sha256": ab.sha256_file(__file__),
        "statistics_sha256": ab.sha256_file(statistics.__file__),
        "metrics_sha256": ab.sha256_file(metrics.__file__),
        "canonical_group_sha256": spec["canonical_group_sha256"],
        "seed": SEED,
        "n_boot": N_BOOT,
        "estimand": "B minus A, equal-fold mean of within-drug Spearman correlations",
        "unit": "canonical source group shared across all repeated splits within a protocol",
        "bootstrap": "Paired multinomial group counts, reranked in every draw, 95% percentile CI",
        "invalid_draws": "A draw with no eligible drug in any one fold is omitted from the CI",
        "min_cells_per_drug": 10,
        "test": "Two-sided Wilcoxon on delete-one-source-group jackknife pseudovalues",
        "fdr": "Exploratory BH across the two source-group tests for LCO and LTO",
        "secondary": "Fold and drug signed-rank diagnostics are descriptive only",
    }
    rows = {row["fold_name"]: row for row in summary["folds"]}
    if len(rows) != len(folds) or len(summary["folds"]) != len(folds):
        raise ValueError("Incomplete or duplicate A/B folds")
    results = {}
    for protocol in ("p1_lco", "p4_lto"):
        y, labels, sources = [], [], []
        predictions = {arm: [] for arm in ab.ARMS}
        for f in folds:
            if f.protocol != protocol:
                continue
            name = f.fold_name
            split = [x.tolist() for x in (f.train_idx, f.val_idx, f.test_idx)]
            signature = ab.digest([summary["contract"], name, f.split_sha256, split])
            marker = root / "folds" / (name + ".json")
            if rows[name] != ab.restore(marker, signature):
                raise ValueError("Changed A/B fold receipt")
            idx = f.test_idx
            if np.intersect1d(groups[f.train_idx], groups[idx]).size or len(idx) < 10:
                raise ValueError("Outer split not suitable for paired SCC")
            y.append(np.where(b.obs_mask[idx], b.y_matrix[idx], np.nan))
            labels.extend([name] * len(idx))
            sources.extend(groups[idx])
            with np.load(marker.with_suffix(".pred.npz"), allow_pickle=False) as z:
                inner = z["inner_fold_id"]
                tr_groups = groups[f.train_idx]
                if set(inner) != set(range(ab.fm.N_INNER)) or len(
                    set(zip(tr_groups, inner, strict=True))
                ) != len(set(tr_groups)):
                    raise ValueError("Invalid or split canonical groups in inner folds")
                for arm in ab.ARMS:
                    predictions[arm].append(z[f"pred_{arm}"])
        key = ab.digest([provenance, protocol])
        cache = root / f"paired/{protocol}.json"
        if args.resume and cache.is_file():
            stats = ab.restore(cache, key)["statistics"]
        else:
            stats = statistics.source_group_scc_comparisons(
                {k: np.vstack(v) for k, v in predictions.items()},
                np.vstack(y),
                sources,
                labels,
                [("B", "A")],
                n_boot=N_BOOT,
                seed=SEED,
            )[("B", "A")]
        for field, arm in (("mean_a", "B"), ("mean_b", "A")):
            expected = summary["protocols"][protocol]["arms"][arm]["per_drug_scc"]["mean"]
            if not np.isclose(stats[field], expected, atol=1e-8, rtol=1e-7):
                raise ValueError("Paired SCC and original fold mean disagree")
        if stats["n_source_groups"] != len(set(sources)) or stats["n_boot"] != N_BOOT:
            raise ValueError("Incorrect group count or resampling budget")
        ab.publish(cache, {"contract": key, "statistics": stats}, [])
        stats["B"] = stats.pop("mean_a")
        stats["A"] = stats.pop("mean_b")
        stats["n_boot_invalid"] = stats["n_boot"] - stats["n_boot_valid"]
        results[protocol] = stats
        print(protocol, stats, "elapsed_s", round(perf_counter() - started, 3), flush=True)
    qs = metrics.benjamini_hochberg_fdr([s["wilcoxon_p"] for s in results.values()])
    for row, q in zip(results.values(), qs, strict=True):
        row["exploratory_bh_q"] = float(q)
    ab.publish(
        root / NAME,
        {
            "contract": ab.digest(provenance),
            "partial": True,
            "scope": "A/B only. No C or D estimate. No student or G3 evidence.",
            "provenance": provenance,
            "protocols": results,
        },
        [],
    )
    ab.restore(root / NAME, ab.digest(provenance))
    print(
        "q",
        qs,
        "elapsed_s",
        round(perf_counter() - started, 3),
        "sha256",
        ab.sha256_file(root / NAME),
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    main()
