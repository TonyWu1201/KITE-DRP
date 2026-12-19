"""Synthetic figure layout fixtures, never used by the production analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image
from scripts.v2 import plot_stage4_report as plot

from kite_drp.v2.distill.assets import publish
from kite_drp.v2.distill.protocol import diagnostic_runs, production_runs
from kite_drp.v2.teachers import write_summary


def _fixture():
    rng = np.random.default_rng(92)
    tables = {"group_violations": []}
    paired = {"n_boot": 5000, "seed": 0}
    biology = {}
    for protocol, n in (("p1_lco", 15), ("p4_lto", 9)):
        table, tests, panels = {}, {}, {}
        labels = set(production_runs(s0_fold=n == 15))
        if n == 15:
            labels.update(diagnostic_runs())
        labels.update(f"anchor/{k}" for k in ("super", "l1000", "fullge"))
        labels.update(f"view/V{i}" for i in range(5))
        labels.update(f"panel/random/{k}" for k in (64, 128))
        for tag in sorted(labels):
            small = tag.startswith(("D4/", "pareto/"))
            count = 5 if small else n
            centre = (0.27 if n == 15 else 0.16) + rng.normal(0, 0.023)
            metrics = {
                "per_drug_scc": centre,
                "z_centered_ndcg5": centre + 0.25,
                "est_int8_mb": rng.uniform(0.2, 1.5),
                "int8_mb": rng.uniform(0.3, 0.7),
            }
            if tag.startswith("view/"):
                metrics.update(
                    {
                        "mean_sigma_cal": 0.035 + 0.012 * int(tag[-1]) + rng.uniform(0, 0.007),
                        "picp_90_raw": rng.uniform(0.63, 0.9),
                        "picp_90": rng.uniform(0.8, 0.96),
                    }
                )
            table[tag] = {
                "n": count,
                "complete": not small,
                "counts": dict.fromkeys(metrics, count),
                "mean": metrics,
                "sd": dict.fromkeys(metrics, 0.02 if n == 15 else 0.062),
                "per_fold": {
                    str(f): {"per_drug_scc": centre + rng.normal(0, 0.02)} for f in range(count)
                },
            }
        for c in plot.CONTROLS:
            mu = rng.normal(0.02, 0.02)
            tests[f"control/{c}/S1_128_Lite"] = {
                "delta_mean": mu,
                "ci_low": mu - 0.02,
                "ci_high": mu + 0.02,
                "bh_fdr_q": 0.03,
                "status": "Done",
            }
        terms = [
            "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
            "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION",
            "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY",
            "HALLMARK_IL6_JAK_STAT3_SIGNALING",
        ]
        for budget in (64, 128):
            matrix = rng.uniform(0.1, 0.52, (n, n))
            panels[f"panel/attr/{budget}"] = {
                "jaccard": matrix.tolist(),
                "mean_jaccard": float(matrix.mean()),
                "enrichment": [
                    {"q": q, "pathway": s}
                    for q, s in zip((0.002, 0.013, 0.07, 0.28), terms, strict=True)
                ],
            }
        tables[protocol] = table
        paired[protocol] = tests
        biology[protocol] = {"panels": panels}
    return tables, paired, biology


def test_frontier_filters_dominated_and_tied_points():
    assert plot._scatter_frontier([2, 1, 1, 3], [0.2, 0.25, 0.27, 0.4]).tolist() == [2, 3]


def test_skips_partial_and_rejects_changed_evidence(tmp_path):
    paths = [tmp_path / name for name in plot.INPUTS]
    t, p, b = _fixture()
    for f, d in zip(paths, (t, p, {"protocols": b}), strict=True):
        write_summary(f, d)
    path = tmp_path / "stage4_results_bundle.json"
    payload = {"schema": "stage4_results_v1", "status": "COMPLETE", "m3_complete": {"n_folds": 5}}
    publish(path, payload, paths)
    with pytest.raises(ValueError, match="complete verified"):
        plot.load_tables(tmp_path)
    payload["m3_complete"]["n_folds"] = 24
    publish(path, payload, paths)
    plot.load_tables(tmp_path)
    paths[0].write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        plot.load_tables(tmp_path)


def render_fixture(out: Path, audit=None):
    tables, paired, biology = _fixture()
    with plot.mpl.rc_context(plot.STYLE):
        for name, maker in (
            ("fixture_frontier", lambda: plot.make_frontier(tables)),
            ("fixture_controls", lambda: plot.make_controls(tables, paired, biology)),
        ):
            fig = maker()
            try:
                fig.text(
                    0.008, 0.995, "SYNTHETIC TEST", ha="left", va="top", fontsize=6, color="#A23034"
                )
                plot._save(fig, out / name, audit)
            finally:
                plt.close(fig)


def test_figures_fit_the_page_and_preserve_resolution(tmp_path):
    render_fixture(tmp_path)
    for name in ("fixture_frontier", "fixture_controls"):
        with Image.open(tmp_path / (name + ".png")) as img:
            assert img.width > 2100 and min(img.info["dpi"]) >= 299
        assert (tmp_path / (name + ".pdf")).read_bytes().startswith(b"%PDF")
