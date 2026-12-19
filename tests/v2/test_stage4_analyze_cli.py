"""Synthetic M4 receipt, axis, calibration and fail-closed CLI tests. No study data."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scripts.v2 import analyze_stage4 as cli
from scripts.v2.export_stage4 import MANIFEST, SCHEMA, verify_evidence

from kite_drp.v2.distill.assets import cleaned, digest, read_json, restore
from kite_drp.v2.distill.protocol import Run
from kite_drp.v2.teachers.data_bridge import FoldSplit


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(row):
    return json.dumps(cleaned(row), allow_nan=False).encode()


def _receipt(**fields):
    payload = {"artifacts": {}, **fields}
    return _json({**payload, "record_sha256": digest(payload)})


def _npz(**arrays):
    blob = BytesIO()
    np.savez(blob, **arrays)
    return blob.getvalue()


def _zip(tmp_path, files, *, partial=False):
    path = tmp_path / "test.zip"
    manifest = {
        "schema": SCHEMA,
        "private": True,
        "code": "fixture",
        "contract": "fixture-id",
        "results": {k: [] if partial else list(v) for k, v in cli.STAGES.items()},
        "partial": partial,
        "m2_passed": None if partial else True,
        "d1_passed": not partial,
        "m3_complete": not partial,
        "fm_ablation_complete": not partial,
        "files": {k: _sha(v) for k, v in files.items()},
    }
    with ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr(MANIFEST, _json(manifest))
    path.with_suffix(".zip.sha256").write_text(f"{_sha(path.read_bytes())}  {path.name}\n")
    return path


def test_partial_never_reaches_local_inputs_or_gate(tmp_path, monkeypatch):
    path = _zip(tmp_path, {"metadata/biology.json": _json({})}, partial=True)
    out = tmp_path / "outputs"
    monkeypatch.setattr(cli, "_summarize", lambda *_: pytest.fail("No partial inference"))
    with pytest.raises(ValueError, match="Incomplete"):
        cli.run(path, out)
    assert not out.exists()
    cli.main(["--evidence", str(path), "--out-dir", str(out), "--partial"])
    assert [p.name for p in out.iterdir()] == ["stage4_partial_summary.json"]
    report = read_json(out / "stage4_partial_summary.json")
    assert report["status"] == "PARTIAL" and "gate" not in report
    assert report["reported_by_export"]["m2_passed"] is None
    path.with_suffix(".zip.sha256").write_text("wrong")
    with pytest.raises(ValueError, match="Transport SHA"):
        cli.run(path, out, partial=True)


def test_raw_source_groups_require_a_bijection_before_a_canonical_audit():
    pairs = pd.DataFrame(
        {"cell_line_uid": ["c2", "c1", "c1", "c3"], "source_group": ["a", "a", "a", "b"]}
    )
    assets = SimpleNamespace(
        bundle=SimpleNamespace(pairs=pairs, cell_ids=["c1", "c2", "c3"]),
        canonical_source_groups=["x", "x", "y"],
    )
    proof = cli._group_mapping(assets)
    assert proof["partition_equivalent"] and proof["n_identical_ids"] == 0
    assert proof["n_raw_groups"] == proof["n_canonical_groups"] == 2
    for bad in (["x", "y", "x"], ["x", "x", "x"], ["x", "y", "z"]):
        assets.canonical_source_groups = bad
        with pytest.raises(ValueError, match="split or merge"):
            cli._group_mapping(assets)
    pairs.loc[2, "source_group"] = "unexpected"
    with pytest.raises(ValueError, match="ambiguous"):
        cli._group_mapping(assets)


def test_d1_deployment_stop_exports_evidence_without_claiming_a_paired_result():
    fold = cli.S0_FOLDS[0]
    m = {"results": {"d1": [fold]}, "code": "fixture", "d1_passed": None}
    entries = {
        k: {"metrics": {"deploy_params": 600000, "int8_bytes": 800000, "budget_passed": True}}
        for k in cli.d1()
    }
    metrics = entries["D1/S0_Lite"]["metrics"]
    metrics.update(int8_bytes=850001, budget_passed=False)
    row = {"fold": fold, "code": m["code"], "entries": entries}
    e = SimpleNamespace(manifest=m, files={}, receipt=lambda name: row)
    result = cli._diagnostic_receipts(e)
    assert "No M3 release" in result["stop"] and "d1" not in result and "gate" not in result
    assert result["deployment_failures"][0]["int8_bytes"] == 850001
    metrics.update(budget_passed=True)
    with pytest.raises(ValueError, match="deployment receipt"):
        cli._diagnostic_receipts(e)
    m["m2_passed"] = True
    with pytest.raises(ValueError, match="without D1"):
        cli._diagnostic_receipts(e)


def test_failed_gate_discloses_scores_but_cannot_issue_g3():
    pairs = {k: {"scc": 0.16, "ci_low": -0.02, "n_boot": 5000} for k in cli.D1_FLOORS}
    m = {
        "d1_passed": False,
        "m2_passed": False,
        "contract": "key",
        "code": "some_version",
        "results": {"d1": list(cli.S0_FOLDS)},
    }
    files = {f"results/d1/{f}.json": f for f in cli.S0_FOLDS}
    rows = {
        name: {
            "code": m["code"],
            "fold": fold,
            "entries": {
                k: {"metrics": {"per_drug_scc": 0.16, "budget_passed": True}} for k in cli.d1()
            },
        }
        for name, fold in files.items()
    }
    rows["d1_gate.json"] = {"paired": pairs, "passed": False, "artifacts": files.copy()}
    files.update({"d1_gate.json": "bound", "m2_gate.json": "other"})
    rows["m2_gate.json"] = {"d1": pairs, "passed": False, "artifacts": {"d1_gate.json": "bound"}}
    evidence = SimpleNamespace(manifest=m, files=files, receipt=lambda name, *args: rows[name])
    result = cli._diagnostic_receipts(evidence)
    assert result["stop"].startswith("D1 failed") and "gate" not in result
    assert result["d1"]["S0_Lite"]["scc"] == 0.16
    pairs["S0_Lite"]["scc"] = 0.2
    with pytest.raises(ValueError, match="five fold"):
        cli._diagnostic_receipts(evidence)


def test_flags_cannot_replace_evidence_or_gate(tmp_path):
    path = _zip(tmp_path, {})
    m = verify_evidence(path)
    m["results"]["m3"].pop()
    with pytest.raises(ValueError, match="Incomplete m3"):
        cli._check_manifest(m, partial=False)
    with pytest.raises(ValueError, match="Missing evidence member: d1_gate"):
        cli.run(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_transport_and_npz_allowlist(tmp_path):
    path = _zip(tmp_path, {"../escape": b"bad"})
    with pytest.raises(ValueError, match="archive paths"):
        cli.run(path, tmp_path / "out", partial=True)
    assert not (tmp_path / "escape").exists()
    files = {
        "aux.npz": _npz(test_idx=np.arange(3), raw_secret=np.zeros(1)),
        "object.npz": _npz(a=np.array([object()], dtype=object)),
        "infinite.npz": _npz(a=[np.inf]),
        "marker.json": _json({"record_sha256": "bad", "artifacts": {}}),
    }
    path = _zip(tmp_path, files)
    with ZipFile(path) as archive:
        e = cli.Evidence(archive, verify_evidence(path))
        with pytest.raises(ValueError, match="Unexpected array"):
            e.arrays("aux.npz", {"test_idx"})
        with pytest.raises(ValueError, match="allow_pickle=False"):
            e.arrays("object.npz", {"a"})
        with pytest.raises(ValueError, match="Invalid array"):
            e.arrays("infinite.npz", {"a"})
        with pytest.raises(ValueError, match="Damaged"):
            e.receipt("marker.json")


def test_independent_verified_inputs_are_optional_and_bound(tmp_path):
    m = {"code": "commit", "contract": "revision"}
    assert all(v is None for v in cli._verification(None, m).values())
    witness = tmp_path / "checks.json"
    witness.write_bytes(_json({**m, "pytest_passed": True, "onnx_passed": False}))
    flags = cli._verification(witness, m)
    assert flags["pytest_passed"] and flags["onnx_passed"] is False
    assert flags["leakage_passed"] is None
    for item in ({"pytest_passed": 1}, {"code": "other"}, {"m2_passed": True}):
        witness.write_bytes(_json({**m, **item}))
        with pytest.raises(ValueError, match="Independent verification"):
            cli._verification(witness, m)


def test_atomic_outputs_and_cache_path(tmp_path, monkeypatch):
    path = _zip(tmp_path, {})
    out = tmp_path / "out"

    def aggregate(e, data, witness, cache):
        assert cache == out / ".cache/paired"
        assert not any(witness.values()) and e.files == {}
        return {"gate": {"status": "NOT_EVALUATED"}}, ({"a": 1}, {"b": None}, {"c": np.nan})

    monkeypatch.setattr(cli, "_summarize", aggregate)
    cli.main(["--evidence", str(path), "--out-dir", str(out)])
    receipt = restore(out / cli.BUNDLE)
    assert set(receipt["artifacts"]) == set(cli.OUTPUTS)
    assert receipt["provenance"]["evidence_sha256"] == _sha(path.read_bytes())
    assert read_json(out / cli.OUTPUTS[-1]) == {"c": None}
    assert {p.name for p in out.iterdir()} == {*cli.OUTPUTS, cli.BUNDLE}
    (out / cli.OUTPUTS[0]).write_text("tampered")
    with pytest.raises(ValueError, match="Artifact SHA"):
        restore(out / cli.BUNDLE)
    other = _zip(tmp_path, {"runtime.json": b"{}"})
    with pytest.raises(ValueError, match="different experiment"):
        cli.run(other, out)


def _context():
    rng = np.random.default_rng(12)
    n, d = 32, 12
    b = SimpleNamespace(
        cell_ids=[f"c{i}" for i in range(n)],
        drug_ids=[f"d{i}" for i in range(d)],
        ge_genes=[f"g{i}" for i in range(128)],
        ge=rng.normal(size=(n, 128)).astype("f"),
        cnv=rng.normal(size=(n, 7)).astype("f"),
        panel_mu=rng.integers(2, size=(n, 2)),
        panel_cna=rng.normal(size=(n, 2)).astype("f"),
        mut_burden=rng.normal(size=(n, 1)).astype("f"),
        lineage_onehot=np.ones((n, 1)),
        y_matrix=rng.random((n, d)).astype("f"),
        obs_mask=np.ones((n, d), bool),
    )
    f = FoldSplit(
        "p1_lco", 0, 0, np.arange(15), np.arange(15, 20), np.arange(20, n), cli.S0_FOLDS[0], "split"
    )
    a = SimpleNamespace(bundle=b, canonical_source_groups=b.cell_ids)
    exp = cli.Experiment(a, [f], {}, cli.META / "unused", "fixture")
    mu, sd = cli._drug_stats(b.y_matrix, b.obs_mask, f.train_idx)
    return cli.FoldRun(
        exp,
        f,
        cli.Path(),
        cli.torch.device("cpu"),
        {"strict": {"drug_ref_mean": mu, "drug_ref_std": sd}},
        {"strict": "teacher", "cached": "old"},
    )


def test_ridge_anchors_are_train_only_and_include_dna(monkeypatch):
    ctx = _context()
    b, f = ctx.experiment.assets.bundle, ctx.fold
    idx = np.array([3, 7, 11])
    raw = cli._ridge(b, f, idx)
    b.y_matrix[f.test_idx] = -100
    b.y_matrix[f.val_idx] = 100
    b.ge[f.val_idx] = 1e4
    b.cnv[f.val_idx] = 1e4
    repeated = cli._ridge(b, f, idx)
    for key in ("fullge", "l1000"):
        assert raw[key].shape == (12, 12)
        np.testing.assert_array_equal(raw[key], repeated[key])
    features = {}

    def observe(x, bundle, train, test, *, alpha):
        np.testing.assert_array_equal(train, f.train_idx)
        np.testing.assert_array_equal(test, f.test_idx)
        features[alpha] = x

    monkeypatch.setattr(cli, "predict_ridge_matrix", observe)
    cli._ridge(b, f, idx)
    assert features[1000].shape[1] == 2 + 2 + 1 + 1 + len(idx)
    np.testing.assert_array_equal(features[1000][:, :2], b.panel_mu)
    np.testing.assert_array_equal(features[1000][:, -3:], features[5000][:, idx])
    np.testing.assert_allclose(features[5000][f.train_idx].mean(axis=0), 0, atol=2e-7)


def _view_run(ctx):
    b, f = ctx.experiment.assets.bundle, ctx.fold
    run = Run("S3_AnyModal_Lite", seeds=1)
    ids = list(range(run.k))
    panel = _json({"indices": ids, "genes": b.ge_genes})
    prefix = f"runs/{f.fold_name}/{run.slug}/"
    rng = np.random.default_rng(123)
    z = {"test_idx": f.test_idx}
    for name in ("test_", *(f"test_V{i}_" for i in range(5))):
        z[name + "mu"] = rng.random((12, 12)).astype("f")
        z[name + "sigma"] = 0.05 + 0.05 * rng.random((12, 12)).astype("f")
        z[name + "sigma_cal"] = z[name + "sigma"] * 2
    stop, cal = cli.validation_groups(f.val_idx, b.cell_ids, seed=1543)
    val = {"per_drug_scc": 0.1, "z_centered_ndcg5": 0.2}
    meta = {
        "spec": asdict(run),
        "teacher_sha256": "teacher",
        "checkpoint": "seed_42/single.pt",
        "deployment": {
            "budget_passed": True,
            "fp32_bytes": 850000,
            "int8_bytes": 230000,
            "fp32_sha256": "a" * 64,
            "int8_sha256": "b" * 64,
            "int8_mb": 0.23,
            "opset": 17,
            "fp32_max_abs_error": 1e-7,
        },
        "validation": val,
        "replicates": [{"seed": 42, "kind": "single", "epoch": 7, "validation": val}],
        "selected_seed": 42,
        "selected_kind": "single",
        "selected_epoch": 7,
        "selection": "validation_only",
        "contract": ctx.signature(run),
        "code": "fixture",
        "protocol": f.protocol,
        "slug": run.slug,
        "fold": f.fold_name,
        "split_sha256": f.split_sha256,
        "train_count": len(f.train_idx),
        "stop_count": len(stop),
        "cal_count": len(cal),
        "input_hash": digest({}),
        "artifacts": {
            "panel.json": _sha(panel),
            "student.pred.npz": "original",
            "seed_42/single.pt": "checkpoint",
        },
    }
    marker = _receipt(**meta)
    scores = cleaned(cli.student_scores(ctx, meta, {**z, "drug_ids": b.drug_ids}))
    item = {
        "spec": asdict(run),
        "slug": run.slug,
        "record_sha256": _sha(marker),
        "indices": ids,
        "pred_sha256": "original",
        "teacher_sha256": "teacher",
        "student_sha256": "checkpoint",
        "validation": meta["validation"],
        "validation_by_average": None,
        "metrics": scores["primary"],
        "views": scores["views"],
        "averaging": {},
    }
    return (
        run,
        item,
        {
            prefix + "metrics.json": marker,
            prefix + "panel.json": panel,
            prefix + "student.pred.npz": _npz(**z),
        },
    )


def test_main_views_scores_and_input_contract(tmp_path):
    ctx = _context()
    run, item, files = _view_run(ctx)
    path = _zip(tmp_path, files)
    with ZipFile(path) as archive:
        e = cli.Evidence(archive, verify_evidence(path))
        meta = cli._metadata(e, ctx, {run})[run]
        entries = [("main/S3_AnyModal_Lite", item)]
        panel, z = cli._student(e, ctx, run, entries, meta)
        assert len(panel["indices"]) == 128 and len(z) == 19
        assert np.isclose(item["views"]["V4"]["mean_sigma_cal"], z["test_V4_sigma_cal"].mean())
        assert e.used == set(files)
        with pytest.raises(ValueError, match="Selected checkpoint"):
            cli._selection(run, {**meta, "selected_epoch": 8})
        item["metrics"]["int8_mb"] = 0.1
        with pytest.raises(ValueError, match="Student receipt mismatch"):
            cli._student(e, ctx, run, entries, meta)
        item["metrics"]["int8_mb"] = 0.23
        item["views"]["V4"]["picp_90"] = -1
        with pytest.raises(ValueError, match="do not reproduce"):
            cli._student(e, ctx, run, entries, meta)
        ctx.hashes["strict"] = "tampered"
        with pytest.raises(ValueError, match="Contract mismatch"):
            cli._metadata(e, ctx, {run})


def test_peer_requires_matching_drugs_and_test_indices(tmp_path):
    ctx = _context()
    b, f = ctx.experiment.assets.bundle, ctx.fold
    tier = "S0_Lite"
    base = f"peer_reference/{tier}/{f.fold_name}"
    pred = b.y_matrix[f.test_idx]

    def load(ids, idx):
        raw = _npz(drug_ids=ids, test_idx=idx, test_mu=pred)
        row = {"contract": cli.peer._contract(tier, f.fold_name, "old"), "sha256": _sha(raw)}
        path = _zip(tmp_path, {base + ".json": _json(row), base + ".npz": raw})
        with ZipFile(path) as archive:
            return cli._peer(cli.Evidence(archive, verify_evidence(path)), ctx, tier)

    np.testing.assert_array_equal(load(b.drug_ids, f.test_idx), pred)
    with pytest.raises(ValueError, match="Peer test axes"):
        load(b.drug_ids[::-1], f.test_idx)
    with pytest.raises(ValueError, match="Peer test axes"):
        load(b.drug_ids, f.test_idx[::-1])


def test_d1_binds_both_sides_and_rechecks_results(monkeypatch):
    files, originals, rows, records, peers = {}, {}, {}, [], {}
    for i, fold in enumerate(cli.S0_FOLDS):
        root = f"results/d1/{fold}.json"
        files[root] = originals[root] = digest(root)
        rows[fold] = {"entries": {}}
        for tier in cli.D1_FLOORS:
            for ext in ("json", "npz"):
                key = f"peer_reference/{tier}/{fold}.{ext}"
                files[key] = originals[key] = digest(key)
            base = f"runs/{fold}/{tier}/"
            for suffix in ("metrics.json", "panel.json"):
                files[base + suffix] = originals[base + suffix] = digest(base + suffix)
            files[base + "student.pred.npz"] = "reduced"
            originals[base + "student.pred.npz"] = "full"
            rows[fold]["entries"]["D1/" + tier] = {"slug": tier, "pred_sha256": "full"}
            groups = np.arange(143) + i * 143
            y = groups[:, None] / 715
            records.append(
                {"fold": fold, "label": "D1/" + tier, "groups": groups, "y": y, "pred": y}
            )
            peers[fold, tier] = 1 - y
    stats = {
        tier: {
            "scc": 0.4,
            "peer_reproduction_scc": 0.3,
            "delta_mean": 0.1,
            "ci_low": 0.08,
            "ci_high": 0.13,
            "bh_fdr_q": 0.01,
            "n_boot": 5000,
            "n_boot_valid": 5000,
            "n_source_groups": 715,
            "seed": 0,
        }
        for tier in cli.D1_FLOORS
    }
    first = {"artifacts": originals, "paired": stats}
    second = {"passed": True, "diagnostics": {"D1/" + k: {"scc": 0.4} for k in stats}}

    def check(pred, y, groups, ids):
        assert set(ids) == set(cli.S0_FOLDS)
        np.testing.assert_array_equal(groups, np.arange(715))
        for tier in stats:
            np.testing.assert_array_equal(pred[tier], y)
            np.testing.assert_array_equal(pred["peer/" + tier], 1 - y)
        return stats

    monkeypatch.setattr(cli, "paired_d1", check)
    monkeypatch.setattr(cli, "diagnose", lambda *_: second)
    args = (SimpleNamespace(files=files), rows, records, peers)
    cli._confirm_m2(*args, first, second)
    changed = {k: {**v, "bh_fdr_q": 0.02} for k, v in stats.items()}
    with pytest.raises(ValueError, match="paired recheck failed"):
        cli._confirm_m2(*args, {**first, "paired": changed}, second)
    files["peer_reference/S0_Lite/p1_lco_s0_f0.npz"] = "substituted"
    with pytest.raises(ValueError, match="original evidence"):
        cli._confirm_m2(*args, first, second)


def test_non_s0_selection_is_rebuilt_before_accepting_m3(tmp_path, monkeypatch):
    ctx = _context()
    ctx = cli.FoldRun(
        ctx.experiment,
        FoldSplit(
            "p1_lco",
            1,
            0,
            ctx.fold.train_idx,
            ctx.fold.val_idx,
            ctx.fold.test_idx,
            "p1_lco_s1_f0",
            "split",
        ),
        ctx.out,
        ctx.device,
        ctx.teachers,
        ctx.hashes,
    )
    screen = cli.fold_screen()
    vals = {
        name: {
            "fold": ctx.fold.fold_name,
            "validation": {"per_drug_scc": 0.3, "z_centered_ndcg5": 0.2},
            "deploy_ok": True,
        }
        for name in screen
    }
    choices = cli.choose_for_fold(vals)

    def meta(e, context, runs):
        return {
            spec: {
                "contract": context.signature(spec),
                "validation": {"per_drug_scc": 0.3, "z_centered_ndcg5": 0.2},
                "deployment": {"budget_passed": True},
            }
            for spec in runs
        }

    monkeypatch.setattr(cli, "_metadata", meta)
    grid = cli.production_runs(s0_fold=False, choices=choices)
    key = digest(["m3", choices, {k: ctx.signature(v) for k, v in grid.items()}])

    def collect(selected):
        row = _receipt(
            code="fixture",
            fold=ctx.fold.fold_name,
            choices=selected,
            entries={k: {} for k in grid},
            contract=key,
        )
        path = _zip(tmp_path, {f"results/m3/{ctx.fold.fold_name}.json": row})
        with ZipFile(path) as archive:
            return cli._trials(cli.Evidence(archive, verify_evidence(path)), ctx)

    trials, aliases, _ = collect(choices)
    assert trials["m3"]["choices"] == choices
    assert set(aliases) == set(grid.values())
    with pytest.raises(ValueError, match="Wrong m3 trial"):
        collect({**choices, "head": "other"})
