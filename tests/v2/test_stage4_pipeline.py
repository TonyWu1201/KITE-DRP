"""Cross-stage controls and corruption tests, all offline."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.v2 import run_stage4_students as cli

from kite_drp.v2.distill.assets import publish, verify_stage3_oof
from kite_drp.v2.distill.gate import S0_FOLDS, d1_passed, diagnose, paired_d1
from kite_drp.v2.distill.protocol import (
    D1_FLOORS,
    choose_for_fold,
    diagnostic_runs,
    fold_screen,
    production_runs,
)
from kite_drp.v2.teachers import write_summary


def test_no_production_without_gate(tmp_path):
    with pytest.raises(ValueError, match="blocked"):
        cli.require_m2(tmp_path, "test")
    write_summary(tmp_path / "m2_gate.json", {"passed": True})
    with pytest.raises(ValueError, match="Damaged"):
        cli.require_m2(tmp_path, "test")
    publish(tmp_path / "m2_gate.json", {"passed": False, "contract": "test"}, [])
    with pytest.raises(ValueError, match="blocked"):
        cli.require_m2(tmp_path, "test")
    with pytest.raises(ValueError, match="contract mismatch"):
        cli.require_m2(tmp_path, "wrong")


def test_preflight_oncokb_and_biology_axes():
    genes = [f"g{i}" for i in range(18396)]
    groups = list(range(715))
    assets = SimpleNamespace(
        bundle=SimpleNamespace(ge_genes=genes, cell_source_groups=groups),
        canonical_source_groups=groups,
        hallmark_names=range(67),
        crispr_genes=range(400),
        crispr_mask=np.arange(715) < 538,
    )
    panels = {"l1000": {"genes": genes[:944]}, "oncokb": {"genes": genes[:1027]}}
    exp = SimpleNamespace(assets=assets, panels=panels)
    assert cli._check_axes(exp)["oncokb"] == 1027
    panels["oncokb"]["genes"].pop()
    with pytest.raises(ValueError, match="input axes"):
        cli._check_axes(exp)


def test_same_fold_validation_only():
    rows = {
        k: {
            "fold": "p1_lco_s0_f0",
            "validation": {"per_drug_scc": 0.3, "z_centered_ndcg5": 0.6},
            "deploy_ok": True,
        }
        for k in fold_screen()
    }
    rows["D4/S1_128_Lite/profile"]["validation"]["per_drug_scc"] = 0.4
    assert choose_for_fold(rows)["rna_loss"] == "profile"
    rows["D4/S1_128_Lite/profile"]["deploy_ok"] = False
    assert choose_for_fold(rows)["rna_loss"] != "profile"
    first = next(iter(rows))
    rows[first]["test"] = {"per_drug_scc": 1.0}
    with pytest.raises(ValueError, match="validation"):
        choose_for_fold(rows)
    rows[first]["fold"] = "p1_lco_s0_f1"
    with pytest.raises(ValueError, match="fold-local"):
        choose_for_fold(rows)


def test_replicated_groups_and_fixed_thresholds():
    rng = np.random.default_rng(181)
    truth = rng.normal(size=(70, 12))
    groups = np.arange(len(truth))
    folds = np.repeat(S0_FOLDS, 14)
    y = dict.fromkeys(D1_FLOORS, truth)
    with pytest.raises(ValueError, match="paired"):
        paired_d1(y, truth, groups, folds, n_boot=25)
    y.update({"peer/" + k: rng.normal(size=truth.shape) for k in D1_FLOORS})
    result = paired_d1(y, truth, groups, folds, n_boot=25)
    assert result["S0_Lite"]["scc"] == pytest.approx(1)
    assert not d1_passed(result)  # A reduced smoke-test draw count cannot pass.
    groups[-1] = groups[0]
    with pytest.raises(ValueError, match="multiple"):
        paired_d1(y, truth, groups, folds, n_boot=25)


def _example():
    evidence = {}
    for name, (peer, probe) in D1_FLOORS.items():
        evidence[name] = {
            "scc": probe,
            "delta_mean": probe - peer,
            "peer_reproduction_scc": peer,
            "ci_low": 0.002,
            "ci_high": 0.06,
            "bh_fdr_q": 0.01,
            "n_boot": 5000,
            "n_boot_valid": 5000,
            "seed": 0,
            "n_source_groups": 715,
        }
    return evidence


@pytest.mark.parametrize(
    ("metric", "value"),
    [
        ("ci_low", 0),
        ("bh_fdr_q", 0.05),
        ("scc", 0.29069),
        ("delta_mean", np.nan),
        ("n_boot_valid", 4999),
        ("n_source_groups", 714),
        ("seed", 1),
        ("ci_high", None),
    ],
)
def test_d1_boundaries(metric, value):
    result = _example()
    assert d1_passed(result)
    result["S1_128_Lite"][metric] = value
    assert not d1_passed(result)


def test_full_grid_and_real_gate_dependencies(tmp_path: Path):
    trial = diagnostic_runs()
    first, second = production_runs(s0_fold=True), production_runs(s0_fold=False)
    for grid in (first, second):
        assert len([k for k in grid if k.startswith("main/")]) == 12
        assert len([k for k in grid if k.startswith("control/")]) == 16
        assert all(x.teacher == "strict" for x in grid.values())
        for k in (64, 128):
            assert sum(x.startswith(f"panel/random/{k}/") for x in grid) == 3
    assert len([k for k in first if k.startswith("pareto/")]) == 30
    assert not any(k.startswith("pareto/") for k in second)
    assert trial["D1/S1_128_Lite"].selector == "hvg"
    assert trial["D5/S1_128_Lite/strict"].loss == trial["D5/S1_128_Lite/fm"].loss == "bio"
    records = {}
    files = [tmp_path / "d1_gate.json"]
    paired = _example()
    d1_inputs = cli._d1_files(tmp_path)
    gate = {"contract": "test", "paired": paired, "passed": True}
    publish(files[0], gate, [])
    with pytest.raises(ValueError, match="complete paired evidence"):
        cli._checked_d1(tmp_path, "test")
    for item in d1_inputs:
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(b"fixture")
    for i, f in enumerate(S0_FOLDS):
        entries = {}
        for key, spec in trial.items():
            scc = D1_FLOORS.get(spec.variant, (0.0, 0.2))[1] if key.startswith("D1/") else 0.2
            entries[key] = {
                "metrics": {"per_drug_scc": scc, "budget_passed": True},
                "validation": {"per_drug_scc": 0.2, "z_centered_ndcg5": 0.6},
                "indices": list(range(i, i + spec.k)),
                "spec": asdict(spec),
            }
        choice = choose_for_fold(
            {
                k: {"fold": f, "validation": entries[k]["validation"], "deploy_ok": True}
                for k in fold_screen()
            }
        )
        publish(
            tmp_path / "results/d1" / f"{f}.json",
            {"entries": {k: entries[k] for k in cli.d1()}},
            [],
        )
        files.append(tmp_path / "results" / "m2" / f"{f}.json")
        records[f] = publish(files[-1], {"fold": f, "entries": entries, "choices": choice}, [])
    publish(files[0], gate, d1_inputs)
    result = diagnose(records, paired)
    assert result["passed"]
    publish(tmp_path / "m2_gate.json", {"contract": "test", **result}, files)
    assert len(cli.require_m2(tmp_path, "test")) == 5
    peer = next(p for p in d1_inputs if p.suffix == ".npz" and "peer_reference" in p.parts)
    peer.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.require_m2(tmp_path, "test")
    peer.write_bytes(b"fixture")
    records[S0_FOLDS[0]]["entries"]["D3/attr/128/0"]["indices"] = list(range(500, 628))
    assert not diagnose(records, paired)["passed"]
    files[-1].write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.require_m2(tmp_path, "test")


def test_assets_and_required_resume(tmp_path):
    path = tmp_path / "stage3_teacher_summary.json"
    write_summary(path, {"oof_sha256_manifest": {}})
    with pytest.raises(ValueError, match="manifest"):
        verify_stage3_oof(tmp_path, path)
    args = [
        "--stage",
        "m3",
        "--v2-data-dir",
        "a",
        "--oof-dir",
        "b",
        "--fm-dir",
        "c",
        "--out-dir",
        "d",
    ]
    with pytest.raises(SystemExit):
        cli.parse(args)
    assert cli.parse([*args, "--resume"]).resume
    with pytest.raises(SystemExit):
        cli.parse([*args, "--resume", "--out-dir", "c/unwanted"])
