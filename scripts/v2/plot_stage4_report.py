"""Render verified Stage 4 score, ablation and calibration figures on a local CPU."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from kite_drp.v2.distill.assets import ROOT, read_json, restore
from kite_drp.v2.distill.protocol import CORE
from kite_drp.v2.teachers import atomic_output

FIGURES = ("stage4_fig2_pareto_frontier", "stage4_fig3_kd_ablation_and_controls")
INPUTS = ("stage4_analysis_tables.json", "stage4_paired_tests.json", "sentinel_panels_summary.json")
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelpad": 2,
    "axes.titlepad": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "lines.linewidth": 1.1,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": "#344655",
    "text.color": "#172F42",
    "axes.labelcolor": "#253B4A",
    "xtick.color": "#344655",
    "ytick.color": "#344655",
}
P1, P4 = "p1_lco", "p4_lto"
BLUE, TEAL, GOLD, PLUM, INK = "#275F9E", "#108071", "#B76B18", "#825782", "#213E55"
MARKERS = ("o", "s", "^", "D")
SCC, Z5 = "per_drug_scc", "z_centered_ndcg5"
VARS = ("S0", "S1_32", "S1_64", "S1_128", "S2_256", "S2_L1000")
GENES = ("DNA", "32", "64", "128", "256", "944")
CONTROLS = ("scratch", "self_kd", "shuffled", "imputation")
LABELS = ("Scratch", "Self-KD", "Shuffled", "Imputed")


def load_tables(folder: Path):
    bundle = restore(folder / "stage4_results_bundle.json")
    if (
        bundle.get("schema") != "stage4_results_v1"
        or bundle["status"] != "COMPLETE"
        or bundle.get("m3_complete", {}).get("n_folds") != 24
        or set(bundle["artifacts"]) != set(INPUTS)
    ):
        raise ValueError("Only a complete verified M4 bundle can produce final figures")
    tables, paired, biology = [read_json(folder / file) for file in INPUTS]
    if paired.get("n_boot") != 5000 or paired.get("seed") != 0 or tables["group_violations"]:
        raise ValueError("Cannot plot unverified source-group tests")
    return tables, paired, biology["protocols"]


def _number(y):
    if not isinstance(y, (float, int, np.number)) or not np.isfinite(y):
        raise ValueError("A required figure measurement is missing")
    return float(y)


def _stat(table, label, key=SCC, kind="mean"):
    row = table[label]
    count = row["n"]
    if count < 5 or row["counts"].get(key) != count:
        raise ValueError(f"Missing fold measurement for {label}/{key}")
    if not row["complete"] and not (label.startswith(("D4/", "pareto/")) and count == 5):
        raise ValueError(f"Incomplete protocol for {label}")
    return _number(row[kind][key])


def _scatter_frontier(x, y):
    """Return actual non-dominated observations in order of increasing cost."""
    best = -math.inf
    front = []
    for idx in sorted(range(len(x)), key=lambda i: (x[i], -y[i])):
        if y[idx] > best:
            best = y[idx]
            front.append(idx)
    return np.asarray(front, dtype=int)


def _grid(rows):
    fig, axes = plt.subplots(rows, 2, figsize=(183 / 25.4, (181 if rows == 3 else 231) / 25.4))
    fig.subplots_adjust(
        left=0.095,
        right=0.977,
        bottom=0.092 if rows == 3 else 0.071,
        top=0.89 if rows == 3 else 0.949,
        hspace=0.79 if rows == 3 else 0.76,
        wspace=0.35,
    )
    for i, ax in enumerate(axes.flat):
        ax.set_gid(chr(97 + i))
        ax.text(
            -0.18,
            1.075,
            chr(97 + i),
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(axis="y", color="#DFE6E9", lw=0.52, zorder=0)
        ax.set_axisbelow(True)
        ax.margins(x=0.06, y=0.12)
    return fig, axes


def _legend(ax, n=2, **kw):
    # Reserve the top margin for legend text, independent of the data range.
    low, high = ax.get_ylim()
    ceiling = low + 0.82 * (high - low)
    if ax.get_ylabel() == "PICP at 90%":
        ceiling = min(1.0, ceiling)
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= ceiling])
    ax.legend(ncol=n, handlelength=1.4, columnspacing=0.9, borderaxespad=0.2, **kw)


def make_frontier(tables):
    fig, axes = _grid(3)
    refs = (
        ("super", "Super-teacher", INK, "--"),
        ("fullge", "Ridge, full GE", PLUM, "-."),
        ("l1000", "Ridge, L1000", GOLD, ":"),
    )
    keys = [
        Line2D([], [], marker=m, color=c, label=title, ms=4)
        for m, c, title in (("o", BLUE, "Lite"), ("s", TEAL, "Standard"))
    ]
    keys.extend(Line2D([], [], ls=style, color=c, label=name) for _, name, c, style in refs)
    fig.legend(
        handles=keys,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.993),
        columnspacing=1.7,
        handlelength=2.3,
    )
    for col, (protocol, title) in enumerate(((P1, "LCO, 15 folds"), (P4, "LTO, 9 tissues"))):
        table = tables[protocol]
        for row, (metric, ylabel) in enumerate(((SCC, "Per-drug SCC"), (Z5, "Z-centred NDCG@5"))):
            ax = axes[row, col]
            ax.set_title(
                ("Drug sensitivity" if not row else "Drug prioritisation") + " · " + title,
                loc="left",
            )
            for key, _, color, style in refs:
                ax.axhline(_stat(table, "anchor/" + key, metric), color=color, ls=style, lw=0.9)
            for cap, offset, color, m in (
                ("Lite", -0.077, BLUE, "o"),
                ("Standard", 0.077, TEAL, "s"),
            ):
                idx = [i for i in range(6) if not (i == 1 and cap == "Standard")]
                labels = [f"main/{VARS[i]}_{cap}" for i in idx]
                values = [_stat(table, k, metric) for k in labels]
                sd = [_stat(table, k, metric, "sd") for k in labels]
                ax.errorbar(
                    np.asarray(idx) + offset,
                    values,
                    sd,
                    fmt=m + "-",
                    ms=3.4,
                    capsize=1.7,
                    color=color,
                    elinewidth=0.72,
                    zorder=3,
                )
            ax.set_xticks(range(6), GENES)
            ax.set_xlim(-0.4, 5.4)
            ax.set_xlabel("Additional RNA genes")
            ax.set_ylabel(ylabel)
    for col, (tier, subtitle) in enumerate((("S0_Lite", "DNA only"), ("S1_128_Lite", "128 genes"))):
        ax = axes[2, col]
        table = tables[P1]
        sizes, performance, depths = [], [], []
        for depth in (1, 2, 3):
            for width in (128, 192, 224, 288, 320):
                tag = f"pareto/{tier}/{width}/{depth}"
                sizes.append(_stat(table, tag, "est_int8_mb"))
                performance.append(_stat(table, tag))
                depths.append(depth)
        front = _scatter_frontier(sizes, performance)
        x, y = np.asarray(sizes), np.asarray(performance)
        ax.plot(x[front], y[front], "-", color=INK, lw=1, zorder=2)
        for i, c in enumerate((BLUE, TEAL, GOLD)):
            mask = np.asarray(depths) == i + 1
            ax.scatter(
                x[mask],
                y[mask],
                s=18,
                color=c,
                marker=MARKERS[i],
                edgecolor="white",
                lw=0.4,
                zorder=3,
                label=f"L = {i + 1}",
            )
        ax.axvline(0.85, ymax=0.82, ls=":", color=PLUM, lw=0.9)
        ax.set_title("Capacity frontier · " + subtitle, loc="left")
        ax.set_xlabel("Estimated INT8 size (MB)")
        ax.set_ylabel("Per-drug SCC")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        _legend(ax, 3, loc="upper left", bbox_to_anchor=(0.0, 1.005))
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.2 * (high - low))
    fig.text(
        0.535,
        0.016,
        "a–d   Mean ± s.d. across outer folds.     e–f   LCO seed 0, five folds. "
        " Dotted line, Lite budget (0.85 MB).",
        ha="center",
        fontsize=6.6,
    )
    return fig


def _room(ax, frac=0.30):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + frac * (hi - lo))


def _paired_controls(ax, table):
    ax.set_title("Net distillation gain · LCO", loc="left")
    locs = np.arange(4)
    for j, (tier, color, title) in enumerate(
        zip(CORE, (BLUE, TEAL, GOLD, PLUM), ("S0", "S1-64", "S1-128", "L1000"), strict=True)
    ):
        main = table["main/" + tier]["per_fold"]
        if len(main) != 15:
            raise ValueError("Need 15 LCO folds")
        for index, cond in enumerate(CONTROLS):
            other = table[f"control/{cond}/{tier}"]["per_fold"]
            delta = [_number(main[f][SCC]) - _number(other[f][SCC]) for f in sorted(main)]
            x = index + (j - 1.5) * 0.2
            ax.bar(
                x,
                np.mean(delta),
                width=0.175,
                color=color,
                alpha=0.88,
                lw=0,
                label=title if index == 0 else None,
                zorder=2,
            )
            ax.scatter(
                x + np.linspace(-0.06, 0.06, len(delta)),
                delta,
                s=3,
                alpha=0.68,
                color=color,
                edgecolor="white",
                lw=0.16,
                zorder=3,
            )
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(locs, LABELS)
    ax.set_ylabel("Paired ΔSCC")
    _room(ax)
    _legend(ax, 4, loc="upper center")


def _intervals(ax, paired):
    ax.set_title("Source-group intervals · S1-128", loc="left")
    ax.grid(axis="y", visible=False)
    ax.axvline(0, ymax=0.82, color=INK, lw=0.7, ls="--")
    for j, (p, title, c) in enumerate(((P1, "LCO", BLUE), (P4, "LTO", TEAL))):
        for i, cond in enumerate(CONTROLS):
            row = paired[p][f"control/{cond}/S1_128_Lite"]
            if row["status"] != "Done":
                raise ValueError("Incomplete paired control")
            delta, lo, hi, q = (
                _number(row[k]) for k in ("delta_mean", "ci_low", "ci_high", "bh_fdr_q")
            )
            y = 3 - i + (0.11 if j == 0 else -0.11)
            ax.plot([lo, hi], [y, y], color=c, lw=1.25, solid_capstyle="round")
            ax.plot(
                delta,
                y,
                MARKERS[j],
                color=c,
                ms=4,
                mfc=c if q < 0.05 and lo > 0 else "white",
                label=title if not i else None,
            )
    ax.set_yticks(range(4), LABELS[::-1])
    ax.set_ylim(-0.5, 4.22)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("ΔSCC and 95% bootstrap CI")
    _legend(ax, loc="upper center")


def _layers(ax, table):
    ax.set_title("OOF-PKD losses · LCO seed 0", loc="left")
    losses = (
        "scratch",
        "response",
        "variance",
        "rank",
        "profile",
        "cka",
        "both",
        "hallmark",
        "bio",
    )
    names = ("Fit", "Resp", "Var", "Rank", "RKD", "CKA", "Both", "Path", "Bio")
    for i, (tag, c, line) in enumerate((("S0_Lite", BLUE, "S0"), ("S1_128_Lite", TEAL, "S1-128"))):
        vals = [_stat(table, f"D4/{tag}/{k}") for k in losses]
        ax.plot(range(len(vals)), vals, marker=MARKERS[i], ms=3.4, color=c, label=line)
    ax.set_xticks(range(len(names)), names, rotation=32, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Per-drug SCC")
    _room(ax)
    _legend(ax, loc="upper center")


def _selectors(ax, tables):
    ax.set_title("Equal-budget panels · 128 genes", loc="left")
    methods = ("attr", "hvg", "random", "l1000", "cosmic")
    for i, (p, c, line) in enumerate(((P1, BLUE, "LCO"), (P4, TEAL, "LTO"))):
        tags = [f"panel/{m}/128" for m in methods]
        vals = [_stat(tables[p], k) for k in tags]
        err = [_stat(tables[p], k, kind="sd") for k in tags]
        ax.errorbar(
            np.arange(len(tags)) + (i - 0.5) * 0.18,
            vals,
            err,
            fmt=MARKERS[i],
            ms=4,
            capsize=2,
            lw=1,
            color=c,
            label=line,
        )
    ax.set_xticks(range(5), ("Attr.", "HVG", "Random", "L1000", "OncoKB"))
    ax.set_ylabel("Per-drug SCC")
    _room(ax)
    _legend(ax, loc="upper center")


def _overlap(ax, biology):
    ax.set_title("Selection stability · attribution", loc="left")
    for j, (p, c, title) in enumerate(((P1, BLUE, "LCO"), (P4, TEAL, "LTO"))):
        for i, k in enumerate((64, 128)):
            panel = biology[p]["panels"][f"panel/attr/{k}"]
            matrix = np.asarray(panel["jaccard"])
            if matrix.shape != ((15, 15) if j == 0 else (9, 9)):
                raise ValueError("Jaccard comparison matrix missing")
            pairs = matrix[np.triu_indices(len(matrix), 1)]
            x = i + (j - 0.5) * 0.31
            ax.scatter(
                x + 0.20 * (np.mod(np.arange(len(pairs)) * 0.618034, 1.0) - 0.5),
                pairs,
                s=4,
                color=c,
                alpha=0.28,
                lw=0,
            )
            ax.plot(
                x,
                _number(panel["mean_jaccard"]),
                MARKERS[j],
                color=c,
                ms=5,
                label=title if not i else None,
                mec="white",
                mew=0.5,
            )
    ax.axhline(0.25, ls="--", lw=0.8, color=PLUM)
    ax.set_ylim(-0.035, 1.2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks([0, 1], ["64 genes", "128 genes"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Pairwise Jaccard")
    _legend(ax, loc="upper center")


def _pathways(ax, biology):
    ax.set_title("Pathway enrichment · LCO, 128 genes", loc="left")
    rows = biology[P1]["panels"]["panel/attr/128"]["enrichment"][:4]
    if len(rows) != 4:
        raise ValueError("Missing pathway enrichment results")
    ax.grid(False)
    for pos, item in enumerate(reversed(rows)):
        q = _number(item["q"])
        if not 0 < q <= 1:
            raise ValueError("Fisher BH q must be positive and at most one")
        val = -math.log10(q)
        ax.barh(pos, val, height=0.25, color=TEAL if q < 0.05 else "#ACC1D1")
        label = item["pathway"].removeprefix("HALLMARK_").replace("_", " ")
        ax.vlines(-math.log10(0.05), pos - 0.20, pos + 0.16, color=PLUM, lw=0.8)
        ax.text(
            0.01,
            pos + 0.22,
            label,
            ha="left",
            va="bottom",
            fontsize=6.25,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks([])
    ax.set_ylim(-0.28, 3.76)
    ax.set_xlabel("Enrichment, −log10(BH q)")
    ax.xaxis.set_major_locator(MaxNLocator(5))


def _uncertainty(ax, coverage, tables):
    ax.set_title(
        "90% interval coverage" if coverage else "Uncertainty by missing assay count", loc="left"
    )
    if coverage:
        ax.axhspan(0.86, 0.94, color=TEAL, alpha=0.11, lw=0)
        ax.axhline(0.90, lw=0.75, ls="--", color=INK)
    for j, (p, c, title) in enumerate(((P1, BLUE, "LCO"), (P4, TEAL, "LTO"))):
        t = tables[p]
        if coverage:
            for key, what, style in (("picp_90_raw", "raw", ":"), ("picp_90", "cal.", "-")):
                vals = [_stat(t, f"view/V{i}", key) for i in range(5)]
                ax.plot(
                    range(5),
                    vals,
                    ls=style,
                    marker=MARKERS[j],
                    ms=3,
                    mfc="white" if what == "raw" else c,
                    color=c,
                    label=title + " " + what,
                )
        else:
            v = [_stat(t, f"view/V{i}", "mean_sigma_cal") for i in range(5)]
            ax.plot(
                [0, 1, 3, 4],
                [v[0], v[1], (v[2] + v[3]) / 2, v[4]],
                marker=MARKERS[j],
                ms=3.2,
                color=c,
                label=title,
            )
            ax.scatter(
                [3, 3],
                v[2:4],
                s=17,
                marker=MARKERS[j],
                facecolors="white",
                edgecolors=c,
                linewidth=0.8,
                zorder=4,
            )
    if coverage:
        ax.set_xticks(range(5), [f"V{i}" for i in range(5)])
        ax.set_ylabel("PICP at 90%")
        ax.set_xlabel("Missingness view")
        ax.set_ylim(max(ax.get_ylim()[0], 0), ax.get_ylim()[1])
        _room(ax, 0.42)
    else:
        ax.set_xticks([0, 1, 3, 4], ["0", "1", "3", "4"])
        ax.set_xlabel("Missing molecular blocks")
        ax.set_ylabel("Mean calibrated σ")
        _room(ax)
    _legend(ax, loc="upper center")


def make_controls(tables, paired, biology):
    fig, axes = _grid(4)
    _paired_controls(axes[0, 0], tables[P1])
    _intervals(axes[0, 1], paired)
    _layers(axes[1, 0], tables[P1])
    _selectors(axes[1, 1], tables)
    _overlap(axes[2, 0], biology)
    _pathways(axes[2, 1], biology)
    _uncertainty(axes[3, 0], False, tables)
    _uncertainty(axes[3, 1], True, tables)
    fig.text(
        0.53,
        0.012,
        "a   Bars, fold means.   b   Filled, CI > 0 and q < 0.05.   "
        "d   Mean ± s.d.   g   Open markers, V2 and V3.   h   Band, 0.86–0.94.",
        ha="center",
        fontsize=6.3,
    )
    return fig


def _check_geometry(fig):
    """Portable check in addition to the publication alignment audit when installed."""
    fig.canvas.draw()
    rects = [ax.get_position().bounds for ax in fig.axes]
    for i, rect in enumerate(rects):
        if not np.allclose(rect[2:], rects[0][2:]) or not np.isclose(rect[0], rects[i % 2][0]):
            raise ValueError("Figure grid is not aligned")
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    for i, box in enumerate(boxes):
        if not (bounds.contains(*box.min) and bounds.contains(*box.max)):
            raise ValueError(f"Clipped panel {i}")
        if any(box.overlaps(other) for other in boxes[:i]):
            raise ValueError(f"Panel {i} overlaps a neighbouring panel")


def _save(fig, path: Path, audit: Path | None):
    _check_geometry(fig)
    if audit is not None:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        audit.mkdir(parents=True, exist_ok=True)
        require_matplotlib_panel_alignment(
            fig,
            panel_ids=[ax.get_gid() for ax in fig.axes],
            json_out=audit / (path.name + ".alignment.json"),
            overlay_svg=audit / (path.name + ".alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )
    with atomic_output(path.with_suffix(".pdf")) as stream:
        fig.savefig(stream, format="pdf", dpi=300, facecolor="white")
    with atomic_output(path.with_suffix(".png")) as stream:
        fig.savefig(stream, format="png", dpi=300, facecolor="white")


def render(tables, paired, biology, out: Path, *, audit: Path | None = None):
    with mpl.rc_context(STYLE):
        for name, builder in zip(
            FIGURES,
            (lambda: make_frontier(tables), lambda: make_controls(tables, paired, biology)),
            strict=True,
        ):
            fig = builder()
            try:
                _save(fig, out / name, audit)
            finally:
                plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=ROOT / "experiments/v2/stage4")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "plans&notes/v2")
    parser.add_argument(
        "--audit-dir", type=Path, help="Optional Nature figure QA working directory"
    )
    args = parser.parse_args(argv)
    tables, paired, bio = load_tables(args.analysis_dir)
    render(tables, paired, bio, args.out_dir, audit=args.audit_dir)


if __name__ == "__main__":
    main()
