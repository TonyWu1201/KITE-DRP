"""Stage 4 panel stability, enrichment and held-out biological reconstruction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from kite_drp.v2.distill.assets import cleaned
from kite_drp.v2.distill.statistics import _codes, _draw_counts, _interval, _signed_rank
from kite_drp.v2.metrics import _row_corr, benjamini_hochberg_fdr
from kite_drp.v2.models.sentinel import hallmark_enrichment, pairwise_jaccard, panel_summary

type Row = dict[str, Any]
MIN_CELLS = 3


def _panel_stats(
    rows: list[Row], genes: Sequence[str], names: Sequence[str], weights: np.ndarray
) -> Row:
    """Compare only the same method, budget and prespecified random replicate."""
    parts = rows[0]["label"].split("/")
    if len(parts) not in (3, 4):
        raise ValueError("Invalid panel label")
    k = int(parts[2])
    if parts[1] == "random" and len(parts) != 4:
        raise ValueError("Random panels must identify the random replicate")
    panels = [row["panel"] for row in rows]
    result = panel_summary([p["indices"] for p in panels], genes, k)
    distinct = len({frozenset(p["indices"]) for p in panels})
    result["n_distinct_panels"] = distinct
    result["fixed_random_control"] = parts[1] == "random" and distinct == 1
    fold_names = [str(r["fold"]) for r in rows]
    result.update(
        fold_names=fold_names,
        method=parts[1],
        panel_seed=int(parts[3]) if len(parts) == 4 else None,
    )
    # The background in each fold is the universe the method could actually
    # select from. The retrospective consensus uses the union of these pools.
    backgrounds = []
    support = defaultdict(int)
    proxy_stability = {}
    for fold, panel in zip(fold_names, panels, strict=True):
        if panel.get("method", parts[1]) != parts[1]:
            raise ValueError(f"Panel method mismatch for {fold}")
        selected = panel["indices"]
        actual = [str(genes[i]) for i in selected]
        if "genes" in panel and list(panel["genes"]) != actual:
            raise ValueError(f"Panel gene order mismatch for {fold}")
        pool = panel.get("pool_indices")
        if pool is None:
            pool = np.arange(len(genes))
        if len(pool) != panel.get("pool_size", len(pool)):
            raise ValueError(f"Missing or incomplete candidate pool for {fold}")
        backgrounds.append(pool)
        for test in hallmark_enrichment(selected, weights, names, universe=pool):
            support[test["pathway"]] += int(test["q"] < 0.05)
        runs = panel.get("run_indices")
        if runs is not None and len(runs) > 1:
            matrix = pairwise_jaccard(runs)
            pairs = matrix[np.triu_indices(len(runs), k=1)]
            proxy_stability[fold] = {
                "n_runs": len(runs),
                "mean_jaccard": float(pairs.mean()),
                "min_jaccard": float(pairs.min()),
                "zero_jaccard_pairs": int(np.count_nonzero(pairs == 0)),
            }
    universe = np.unique(np.concatenate(backgrounds))
    result["enrichment"] = hallmark_enrichment(
        result["core_indices"], weights, names, universe=universe
    )
    for test in result["enrichment"]:
        test["folds_q_lt_0_05"] = support[test["pathway"]]
    result["proxy_stability"] = proxy_stability
    return result


@dataclass(frozen=True)
class _Measured:
    fold: str
    true: np.ndarray
    pred: np.ndarray
    mask: np.ndarray
    groups: np.ndarray | None
    cells: np.ndarray | None


def _measurement(row: Row, target: str, dim: int) -> _Measured | None:
    truth = row.get(f"{target}_true")
    pred = row.get(f"{target}_pred")
    if truth is None and pred is None:
        return None
    y = np.asarray(truth, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != dim or y.shape != p.shape or not len(y):
        raise ValueError(f"Incomplete or inconsistent {target} matrices")
    raw_mask = row.get(f"{target}_mask")
    if target == "crispr" and raw_mask is None:
        raise ValueError("CRISPR observation mask is mandatory")
    if raw_mask is None:
        mask = np.isfinite(y)
    else:
        observed = np.asarray(raw_mask)
        if observed.shape == (len(y),):
            observed = observed[:, None]
        if observed.shape not in {y.shape, (len(y), 1)} or not np.isin(observed, [0, 1]).all():
            raise ValueError(f"Invalid {target} observation mask")
        mask = np.broadcast_to(observed.astype(bool), y.shape)
    if not np.isfinite(y[mask]).all() or not np.isfinite(p[mask]).all():
        raise ValueError(f"Non-finite observed {target} values")
    cells = groups = None
    order = np.arange(len(y))
    if row.get("cell_ids") is not None:
        cells = np.asarray(row["cell_ids"], dtype=object)
        if _codes(cells, len(y), "cell_ids")[1] != len(y):
            raise ValueError("Duplicate cell in a held-out fold")
        order = np.argsort(cells, kind="stable")
        cells = cells[order]
    if row.get("source_groups") is not None:
        _codes(row["source_groups"], len(y), "source_groups")
        groups = np.asarray(row["source_groups"], dtype=object)[order]
    return _Measured(
        str(row["fold"]),
        np.where(mask, y, 0)[order],
        np.where(mask, p, 0)[order],
        mask[order],
        groups,
        cells,
    )


def _mean(values: np.ndarray, axis: int) -> np.ndarray:
    valid = np.isfinite(values)
    n = valid.sum(axis=axis)
    return np.divide(
        np.where(valid, values, 0).sum(axis=axis),
        n,
        out=np.full(np.shape(n), np.nan),
        where=n > 0,
    )


def _correlations(blocks: list[_Measured], names: Sequence[str]) -> Row:
    """First average feature correlations within fold, then weight folds equally."""
    pcc, scc, constant, counts = [], [], [], []
    for block in blocks:
        args = block.true.T, block.pred.T, block.mask.T
        pearson, flat = _row_corr(*args, rank=False)
        spearman, _ = _row_corr(*args)
        n = block.mask.sum(axis=0)
        small = n < MIN_CELLS
        pearson[small] = spearman[small] = np.nan
        counts.append(n)
        constant.append(flat & ~small)
        pcc.append(pearson)
        scc.append(spearman)
    pc, sc, nobs = np.stack(pcc), np.stack(scc), np.stack(counts)
    insufficient = nobs < MIN_CELLS
    target_flat = ~insufficient & ~np.isfinite(pc)
    fold_p, fold_s = _mean(pc, 1), _mean(sc, 1)
    feature_p, feature_s = _mean(pc, 0), _mean(sc, 0)
    fold_counts = np.stack(constant)
    features = [
        {
            "name": str(name),
            "pcc": feature_p[i],
            "scc": feature_s[i],
            "n_evaluable_folds": np.isfinite(pc[:, i]).sum(),
            "n_insufficient_folds": insufficient[:, i].sum(),
            "n_constant_target_folds": target_flat[:, i].sum(),
            "n_constant_prediction_folds": fold_counts[:, i].sum(),
            "observations_by_fold": nobs[:, i].tolist(),
        }
        for i, name in enumerate(names)
    ]
    folds = [
        {
            "fold": block.fold,
            "mean_pcc": fold_p[i],
            "mean_scc": fold_s[i],
            "n_evaluable_features": np.isfinite(pc[i]).sum(),
            "n_insufficient_features": insufficient[i].sum(),
            "n_constant_targets": target_flat[i].sum(),
            "n_constant_predictions": fold_counts[i].sum(),
        }
        for i, block in enumerate(blocks)
    ]
    return {
        "n_folds": len(blocks),
        "n_evaluable_folds": np.isfinite(fold_p).sum(),
        "n_features": len(names),
        "mean_pcc": _mean(fold_p, 0).item(),
        "mean_scc": _mean(fold_s, 0).item(),
        "sd_pcc": np.nanstd(fold_p, ddof=1) if np.isfinite(fold_p).sum() > 1 else None,
        "sd_scc": np.nanstd(fold_s, ddof=1) if np.isfinite(fold_s).sum() > 1 else None,
        "features": features,
        "folds": folds,
    }


def _normalized(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Affine rescaling leaves PCC unchanged and stabilizes weighted moments."""
    mean = np.where(mask, values, 0.0).sum(axis=0) / mask.sum(axis=0).clip(1)
    residual = np.where(mask, values - mean, 0.0)
    flat = np.where(mask, values, np.inf).min(axis=0) == np.where(mask, values, -np.inf).max(axis=0)
    residual[:, flat] = 0.0
    scale = np.abs(residual).max(axis=0)
    return residual / np.where(scale > 0, scale, 1)


def _from_sums(
    sx: np.ndarray,
    sxx: np.ndarray,
    sxy: np.ndarray,
    sy: np.ndarray,
    yy: np.ndarray,
    den: np.ndarray,
    keep: np.ndarray,
) -> np.ndarray:
    xx = sxx - sx**2 / den
    return np.divide(
        sxy - sx * sy / den,
        np.sqrt((yy * xx).clip(min=0)),
        out=np.zeros_like(sxy),
        where=keep & (xx > 1e-12),
    ).clip(-1, 1)


def _pcc_deltas(
    first: _Measured, second: _Measured, groups: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Exact differences of mean per-feature PCC for shared source-group draws."""
    mask = first.mask
    valid = mask.sum(axis=0) >= MIN_CELLS
    m = mask[:, valid]
    y, a, b = (_normalized(x[:, valid], m) for x in (first.true, first.pred, second.pred))
    # The nine sufficient statistics permit block-matrix multiplication for
    # all pathways/genes. Every draw still recomputes its own PCC denominators.
    moments = np.hstack([m, y, y * y, a, a * a, y * a, b, b * b, y * b])
    out = np.full(weights.shape[1], np.nan)
    for start in range(0, weights.shape[1], 256):
        s = slice(start, start + 256)
        sums = weights[groups, s].T @ moments
        n, sy, syy, sa, saa, sya, sb, sbb, syb = np.split(sums, 9, axis=1)
        den = n.clip(min=1)
        yy = syy - sy**2 / den
        keep = (n >= MIN_CELLS) & (yy > 1e-12)

        diff = _from_sums(sa, saa, sya, sy, yy, den, keep)
        diff -= _from_sums(sb, sbb, syb, sy, yy, den, keep)
        out[s] = _mean(np.where(keep, diff, np.nan), 1)
    return out


def _paired(first: list[_Measured], second: list[_Measured], n_boot: int, seed: int) -> Row:
    if [b.fold for b in first] != [b.fold for b in second]:
        return {"status": "unmatched_folds"}
    for a, b in zip(first, second, strict=True):
        if any(
            not np.array_equal(x, y)
            for x, y in (
                (a.true, b.true),
                (a.mask, b.mask),
                (a.groups, b.groups),
                (a.cells, b.cells),
            )
        ):
            raise ValueError(f"Unpaired biological targets or IDs in {a.fold}")
    if any(block.groups is None for block in first):
        return {"status": "descriptive_only_no_source_groups"}
    # Remove all-unobserved rows from the resampling universe, especially the
    # cells lacking CRISPR assays. No repeat of a source gets its own draw.
    available = [b.mask.any(axis=1) for b in first]
    if any(not a.any() for a in available):
        return {"status": "no_observations_in_a_fold"}
    keys = np.concatenate([b.groups[m] for b, m in zip(first, available, strict=True)])
    codes, total = _codes(keys, len(keys), "source_groups")
    if total < MIN_CELLS:
        return {"status": "insufficient_source_groups", "n_source_groups": total}
    weights = np.ones((total, 1 + n_boot + total))
    weights[:, 1 : 1 + n_boot] = _draw_counts(total, n_boot, seed)
    np.fill_diagonal(weights[:, 1 + n_boot :], 0)
    delta = np.zeros(weights.shape[1])
    offset = 0
    for a, b, mask in zip(first, second, available, strict=True):
        # All-unobserved rows have only zero sufficient statistics.
        local = np.zeros(len(mask), dtype=int)
        local[mask] = codes[offset : offset + mask.sum()]
        offset += int(mask.sum())
        delta += _pcc_deltas(a, b, local, weights) / len(first)
    if not np.isfinite(delta[0]):
        return {"status": "no_evaluable_features", "n_source_groups": total}
    pseudo = total * delta[0] - (total - 1) * delta[1 + n_boot :]
    # Round away purely numerical residuals when the paired PCCs coincide.
    pseudo[np.abs(pseudo) < 1e-10] = 0
    test = _signed_rank(pseudo)
    if test["n_units"] != total:
        test["wilcoxon_p"] = float("nan")
    return {
        "status": "paired" if test["n_units"] == total else "incomplete_delete_one",
        "n_source_groups": total,
        "seed": seed,
        "wilcoxon_unit": "source_group_jackknife_pseudovalue",
        **test,
        **_interval(delta[1 : 1 + n_boot]),
    }


def _contrasts(
    groups: dict[str, dict[str, list[_Measured]]], summaries: Row, n_boot: int, seed: int
) -> list[Row]:
    """Prespecified D4 and D5 tests, using PCC as the biological endpoint."""
    comparisons = []
    for tier in ("S0_Lite", "S1_128_Lite"):
        for stage, left, right, targets in (
            ("D5", "strict", "fm", ("hallmark", "crispr")),
            ("D4", "hallmark", "both", ("hallmark",)),
            ("D4", "bio", "hallmark", ("crispr",)),
            ("D4", "bio", "both", ("hallmark", "crispr")),
        ):
            a, b = f"{stage}/{tier}/{left}", f"{stage}/{tier}/{right}"
            for target in targets:
                if target not in groups.get(a, {}) or target not in groups.get(b, {}):
                    continue
                test = _paired(groups[a][target], groups[b][target], n_boot, seed)
                row = {"left": a, "right": b, "target": target, "endpoint": "pcc", **test}
                if test["status"] != "unmatched_folds":
                    for metric in ("pcc", "scc"):
                        key = f"mean_{metric}"
                        row[f"delta_{metric}"] = (
                            summaries[a][target][key] - summaries[b][target][key]
                        )
                comparisons.append(row)
    return comparisons


def biological_summary(
    rows: list[Row],
    ge_genes: Sequence[str],
    hallmark_names: Sequence[str],
    hallmark_weights: np.ndarray,
    crispr_genes: Sequence[str],
    *,
    n_boot: int = 5000,
    seed: int = 0,
) -> Row:
    """Summarize held-out predictions, keeping protocols, budgets and seeds distinct.

    Each row supplies protocol, label and fold. RNA comparisons also supply the
    frozen panel. Biological predictions require the corresponding measured
    targets and a CRISPR mask. Source IDs are needed for inference, and cell IDs
    allow alignment when two models return different row orders.
    """
    if n_boot < 1:
        raise ValueError("Expected a positive number of paired bootstrap draws")
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        key = (str(row["protocol"]), str(row["label"]), str(row["fold"]))
        if key in seen:
            raise ValueError(f"Duplicate biological result for {key}")
        seen.add(key)
        groups[key[0]][key[1]].append(row)
    protocols = {}
    family = []
    for protocol, collection in sorted(groups.items()):
        panels, biology, blocks = {}, {}, {}
        for label, items in sorted(collection.items()):
            items.sort(key=lambda r: str(r["fold"]))
            if label.startswith(("panel/", "D3/")):
                if hallmark_weights.shape != (len(hallmark_names), len(ge_genes)):
                    raise ValueError("Hallmark weights and gene axes do not match")
                panels[label] = _panel_stats(items, ge_genes, hallmark_names, hallmark_weights)
            for target, names in (("hallmark", hallmark_names), ("crispr", crispr_genes)):
                measured = [
                    b for r in items if (b := _measurement(r, target, len(names))) is not None
                ]
                if not measured:
                    continue
                if len(measured) != len(items):
                    raise ValueError(f"Missing {target} results in {protocol}/{label}")
                blocks.setdefault(label, {})[target] = measured
                biology.setdefault(label, {})[target] = _correlations(measured, names)
        contrasts = _contrasts(blocks, biology, n_boot, seed)
        family.extend(contrasts)
        protocols[protocol] = {"panels": panels, "biology": biology, "contrasts": contrasts}
    adjusted = benjamini_hochberg_fdr([test.get("wilcoxon_p", np.nan) for test in family])
    for test, q in zip(family, adjusted, strict=True):
        test["q"] = q
    return cleaned(
        {
            "protocols": protocols,
            "min_observed_cells": MIN_CELLS,
            "correlation_rule": (
                "Equal fold means of within-feature correlations across observed cells. "
                "Constant predictions count as zero. Constant targets and insufficient "
                "samples are undefined. Fold SDs are descriptive."
            ),
            "panel_rule": (
                "Consensus panels are retrospective only. Fisher enrichment uses the union "
                "of eligible pools for consensus and the actual pool for each fold. BH within "
                "each panel. Repeated-fold support counts are descriptive. Fixed random "
                "panels have identical membership by design, not learned stability."
            ),
            "paired_rule": (
                "PCC differences use shared canonical source-group bootstrap draws across repeats. "
                "Exploratory two-sided Wilcoxon tests on source-group jackknife pseudovalues "
                "with BH over D4/D5 biological contrasts. SCC differences are descriptive."
            ),
        }
    )
