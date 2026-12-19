"""Paired inference for Stage 4, resampling canonical source groups across repeats.

For SCC the estimand is the equal-fold mean of per-drug Spearman coefficients.
Draws operate on *predictions*, never on global ranks or precomputed SCCs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def _codes(labels: Sequence, n: int, name: str) -> tuple[np.ndarray, int]:
    values = np.asarray(labels, dtype=object)
    if (
        values.shape != (n,)
        or pd.isna(values).any()
        or any(not str(label).strip() for label in values)
    ):
        raise ValueError(f"{name} must supply one non-missing ID per row")
    indices, unique = pd.factorize(values, sort=True)
    return indices, len(unique)


def _draw_counts(n: int, n_boot: int, seed: int) -> np.ndarray:
    """One column per draw; group multiplicities are shared across all folds."""
    if n < 2 or n_boot < 1:
        raise ValueError("Need at least two source groups and a positive n_boot")
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=n_boot)
    return np.ascontiguousarray(counts.T, dtype=np.float64)


def _interval(samples: np.ndarray) -> dict[str, float | int]:
    valid = samples[np.isfinite(samples)]
    lo, hi = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
    return {
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(samples.size),
        "n_boot_valid": int(valid.size),
    }


def _signed_rank(diffs: np.ndarray) -> dict[str, float | int]:
    diffs = diffs[np.isfinite(diffs)]
    p = float("nan")
    if diffs.size >= 2:
        p = float(stats.wilcoxon(diffs, alternative="two-sided").pvalue) if np.any(diffs) else 1.0
    return {
        "n_units": int(diffs.size),
        "win_rate": float(np.mean(diffs > 0.0)) if diffs.size else float("nan"),
        "wilcoxon_p": p,
    }


def _secondary(diffs: np.ndarray) -> dict[str, float | int]:
    return {
        **_signed_rank(diffs),
        "delta_mean": float(np.mean(diffs)) if diffs.size else float("nan"),
    }


def _rank_index(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate the two prefix sums delimiting each tie block, in original row order."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    edges = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1, len(order)]
    counts = np.diff(edges)
    left, right = np.empty_like(order), np.empty_like(order)
    left[order] = np.repeat(edges[:-1], counts)
    right[order] = np.repeat(edges[1:], counts)
    return order, left, right


def _midrank(
    weights: np.ndarray,
    total: np.ndarray,
    index: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Twice the centered midrank, exactly as if repeated rows were expanded."""
    order, left, right = index
    prefix = np.empty((weights.shape[0] + 1, weights.shape[1]), dtype=weights.dtype)
    prefix[0] = 0
    np.cumsum(weights[order], axis=0, out=prefix[1:])
    return prefix[left] + prefix[right] - total


@dataclass(frozen=True)
class _Scores:
    # Columns are full sample, bootstrap replicates, then delete-one-group estimates.
    draws: np.ndarray
    folds: np.ndarray
    drugs: np.ndarray
    estimable: np.ndarray


def _completed_interval(samples: np.ndarray, estimable: np.ndarray, target: int) -> dict:
    """Keep the first target estimable draws, with the original fixed-draw CI alongside.

    The mask is shared by every comparison and computed from responses and group
    multiplicities only. A failed model prediction is never grounds for a redraw.
    Exhausting the bounded reserve leaves the shortfall visible to the gate.
    """
    if not np.array_equal(np.isfinite(samples), estimable):
        raise ValueError("Unexpected non-finite prediction contrast on an estimable draw")
    kept = np.flatnonzero(estimable)[:target]
    attempted = int(kept[-1]) + 1 if kept.size == target else len(samples)
    return {
        **_interval(samples[kept]),
        "n_boot": target,
        "n_boot_attempted": attempted,
        "n_boot_rejected": attempted - int(kept.size),
        "initial_fixed_draws": _interval(samples[:target]),
    }


def _scc_scores(
    predictions: Mapping[str, np.ndarray],
    y_true: np.ndarray,
    source_groups: Sequence,
    fold_ids: Sequence | None,
    n_boot: int,
    seed: int,
    min_cells_per_drug: int,
    *,
    jackknife: bool,
) -> dict[str, _Scores]:
    truth = np.asarray(y_true, dtype=np.float64)
    if truth.ndim != 2 or np.isinf(truth).any() or min_cells_per_drug < 2:
        raise ValueError("Expected cell x drug responses (NaN for unobserved) and threshold >= 2")
    n_rows, n_drugs = truth.shape
    observed = ~np.isnan(truth)
    models = {name: np.asarray(pred) for name, pred in predictions.items()}
    for name, pred in models.items():
        if pred.shape != truth.shape or not np.isfinite(pred[observed]).all():
            raise ValueError(f"Missing or non-finite prediction for observed response in {name}")
    groups, n_groups = _codes(source_groups, n_rows, "canonical_source_group")
    folds, n_folds = _codes(
        np.zeros(n_rows, dtype=int) if fold_ids is None else fold_ids, n_rows, "fold_ids"
    )
    counts = _draw_counts(n_groups, n_boot, seed)
    weights = np.ones((n_groups, 1 + n_boot + (n_groups if jackknife else 0)))
    weights[:, 1 : 1 + n_boot] = counts
    if jackknife:
        np.fill_diagonal(weights[:, 1 + n_boot :], 0.0)
    del counts
    scores = np.zeros((len(models), weights.shape[1]))
    estimable = np.ones(n_boot, dtype=bool)
    per_fold = np.empty((len(models), n_folds))
    per_drug = np.full((len(models), n_folds, n_drugs), np.nan)
    for f in range(n_folds):
        sums = np.zeros_like(scores)
        valid_drugs = np.zeros(weights.shape[1], dtype=int)
        for d in range(n_drugs):
            rows = np.flatnonzero((folds == f) & observed[:, d])
            # Freeze original eligibility. Never promote a sparse drug by duplicating cells.
            if len(rows) < min_cells_per_drug or np.ptp(truth[rows, d]) == 0.0:
                continue
            idx_y = _rank_index(truth[rows, d])
            idx_p = [_rank_index(pred[rows, d]) for pred in models.values()]
            # Limit working memory independently of the number of bootstrap draws.
            for i in range(0, weights.shape[1], 480):
                s = slice(i, i + 480)
                w = weights[groups[rows], s]
                total = w.sum(axis=0)
                y_rank = _midrank(w, total, idx_y)
                wy = w * y_rank
                yy = np.einsum("ij,ij->j", wy, y_rank)
                valid = (total >= min_cells_per_drug) & (yy > 0)
                valid_drugs[s] += valid
                for m, idx in enumerate(idx_p):
                    p_rank = _midrank(w, total, idx)
                    pp = np.einsum("ij,ij,ij->j", w, p_rank, p_rank)
                    yp = np.einsum("ij,ij->j", wy, p_rank)
                    # Constant predictions count as zero. Never drop such a drug.
                    corr = np.divide(
                        yp, np.sqrt(yy * pp), out=np.zeros_like(yp), where=valid & (pp > 0)
                    )
                    sums[m, s] += corr
                    if i == 0:
                        per_drug[m, f, d] = corr[0]
        if not valid_drugs[0]:
            raise ValueError(f"No eligible drugs in fold {f}")
        # A draw losing a whole fold cannot estimate the equal-fold mean.
        estimable &= valid_drugs[1 : 1 + n_boot] > 0
        sums[:, valid_drugs == 0] = np.nan
        sums /= valid_drugs.clip(1)
        per_fold[:, f] = sums[:, 0]
        scores += sums / n_folds
    eligible = np.isfinite(per_drug[0]).any(axis=0)
    drug_scores = np.nanmean(per_drug[:, :, eligible], axis=1)
    return {
        name: _Scores(scores[m], per_fold[m], drug_scores[m], estimable)
        for m, name in enumerate(models)
    }


def source_group_scc_comparisons(
    predictions: Mapping[str, np.ndarray],
    y_true: np.ndarray,
    source_groups: Sequence,
    fold_ids: Sequence | None,
    comparisons: Sequence[tuple[str, str]],
    *,
    n_boot: int = 5000,
    seed: int = 0,
    min_cells_per_drug: int = 10,
    complete_draws: bool = False,
) -> dict[tuple[str, str], dict]:
    """Compare multiple models using the same grouped draws and each model only once.

    Stack matrix rows from all folds. Each row needs a unique *split* ID (including
    seed) and its canonical source-group ID. The latter is shared across repeats.
    Missing responses must be NaN. For random panels pass one matrix per panel
    along a leading replicate axis: each draw averages SCCs, never predictions
    across panels (which would effectively increase the gene budget).
    The primary signed-rank diagnostic uses source-
    group jackknife pseudovalues because a single cell has no per-drug SCC. These
    are approximate influence-based tests. Fold and drug diagnostics are separate.
    Apply BH-FDR across the prespecified family of reported p-values.

    M4 can request a fixed number of estimable replicates. Continue the same
    random stream for at most 500 additional draws, retaining the original
    fixed-attempt interval too. M0 and D1 keep their original fixed attempts.
    """
    if not comparisons:
        return {}
    names = dict.fromkeys(k for pair in comparisons for k in pair)
    arrays, replicas = {}, {}
    for name in names:
        pred = np.asarray(predictions[name])
        if pred.ndim not in (2, 3) or len(pred) == 0:
            raise ValueError(
                f"Expected prediction matrix or stack of replicate matrices for {name}"
            )
        keys = []
        for matrix in pred if pred.ndim == 3 else [pred]:
            key = str(len(arrays))
            arrays[key] = matrix
            keys.append(key)
        replicas[name] = keys
    reserve = min(n_boot, 500) if complete_draws else 0
    total = n_boot + reserve
    raw = _scc_scores(
        arrays,
        y_true,
        source_groups,
        fold_ids,
        total,
        seed,
        min_cells_per_drug,
        jackknife=True,
    )
    scores = {
        name: _Scores(
            np.mean([raw[k].draws for k in keys], axis=0),
            np.mean([raw[k].folds for k in keys], axis=0),
            np.mean([raw[k].drugs for k in keys], axis=0),
            raw[keys[0]].estimable,
        )
        for name, keys in replicas.items()
    }
    results = {}
    for a, b in comparisons:
        first, second = scores[a], scores[b]
        delta = first.draws - second.draws
        draws = delta[1 : 1 + total]
        interval = (
            _completed_interval(draws, first.estimable, n_boot)
            if complete_draws
            else _interval(draws)
        )
        deletion = delta[1 + total :]
        n = len(deletion)
        pseudo = n * delta[0] - (n - 1) * deletion
        test = _signed_rank(pseudo)
        if test["n_units"] != n:
            # Undefined delete-one estimates must not silently change the tested population.
            test["wilcoxon_p"] = float("nan")
        results[(a, b)] = {
            "comparison": "paired_per_drug_scc",
            "mean_a": float(first.draws[0]),
            "mean_b": float(second.draws[0]),
            "delta_mean": float(delta[0]),
            "n_source_groups": n,
            "wilcoxon_unit": "source_group_jackknife_pseudovalue",
            "seed": seed,
            **interval,
            **test,
            "fold_level": _secondary(first.folds - second.folds),
            "drug_level": _secondary(first.drugs - second.drugs),
        }
    return results


def source_group_scc_vs_constant(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    source_groups: Sequence,
    fold_ids: Sequence | None,
    constant: float,
    *,
    n_boot: int = 5000,
    seed: int = 0,
    min_cells_per_drug: int = 10,
) -> dict:
    """Interval for SCC minus a fixed target. No paired claim about a historical model."""
    if not np.isfinite(constant):
        raise ValueError("A finite historical reference is required")
    scores = _scc_scores(
        {"candidate": y_pred},
        y_true,
        source_groups,
        fold_ids,
        n_boot,
        seed,
        min_cells_per_drug,
        jackknife=False,
    )["candidate"].draws
    return {
        "comparison": "fixed_reference",
        "value": float(scores[0]),
        "reference": float(constant),
        "delta_mean": float(scores[0] - constant),
        "n_units": len(np.unique(source_groups)),
        "seed": seed,
        **_interval(scores[1:] - constant),
    }


def source_group_paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    source_groups: Sequence,
    *,
    y_true: np.ndarray | None = None,
    fold_ids: Sequence | None = None,
    n_boot: int = 5000,
    seed: int = 0,
    min_cells_per_drug: int = 10,
) -> dict:
    """Paired group bootstrap for additive scores or nonlinear per-drug SCC.

    One-dimensional data are paired scalar scores averaged per independent group.
    For cell x drug predictions pass the corresponding y_true and fold_ids.
    """
    if y_true is not None:
        return source_group_scc_comparisons(
            {"a": a, "b": b},
            y_true,
            source_groups,
            fold_ids,
            [("a", "b")],
            n_boot=n_boot,
            seed=seed,
            min_cells_per_drug=min_cells_per_drug,
        )[("a", "b")]
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or fold_ids is not None:
        raise ValueError("Provide paired scalar scores, or pass y_true for matrix SCC")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite paired scores")
    group, n = _codes(source_groups, len(x), "canonical_source_group")
    draws = _draw_counts(n, n_boot, seed)
    diffs = np.bincount(group, weights=x - y) / np.bincount(group)
    return {
        "comparison": "paired_group_mean",
        "seed": seed,
        **_secondary(diffs),
        **_interval(diffs @ draws / n),
    }
