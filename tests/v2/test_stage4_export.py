"""Private evidence transport, synthetic dimensions only."""

from __future__ import annotations

import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from scripts.v2 import analyze_stage4 as analyze
from scripts.v2 import export_stage4 as export
from scripts.v2 import reproduce_stage4_peer as peer
from scripts.v2.run_stage3_fm_ablation import ridge_inputs
from scripts.v2.run_stage4_students import _choose, _d1_files, protocol_hash

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.distill.assets import INPUT_FILES, Experiment, digest, publish, write_arrays
from kite_drp.v2.distill.gate import S0_FOLDS
from kite_drp.v2.distill.protocol import Run, d1, fold_screen
from kite_drp.v2.distill.runner import FoldRun
from kite_drp.v2.teachers import write_summary
from kite_drp.v2.teachers.data_bridge import FoldSplit


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    assets = SimpleNamespace(
        bundle=SimpleNamespace(drug_ids=["D1", "D2"], cell_source_groups=list("AABBCCDD")),
        canonical_source_groups=list("11223344"),
        hallmark_names=["H1"],
        crispr_genes=["G1", "G2", "G3"],
    )
    folds = [
        FoldSplit(
            p,
            s,
            i,
            np.arange(4),
            np.arange(4, 6),
            np.arange(6, 8),
            f"{p}_s{s}_f{i}",
            f"split-{p}-{s}",
        )
        for p, seeds, count in (("p1_lco", 3, 5), ("p4_lto", 1, 9))
        for s in range(seeds)
        for i in range(count)
    ]
    panels = tmp_path / "reference_gene_panels.json"
    hall = tmp_path / "hallmark_pathways.npz"
    write_summary(panels, {"l1000": ["G1"]})
    write_arrays(hall, weights=np.ones((1, 3)))
    signatures = {
        **dict.fromkeys(INPUT_FILES, "fixture"),
        **{f"{f.protocol}_s{f.seed}.json": f.split_sha256 for f in folds},
        "groups": "group-hash",
        "holdout": "holdout-hash",
        panels.name: sha256_file(panels),
        hall.name: sha256_file(hall),
    }
    exp = Experiment(assets, folds, signatures, panels, "test-only")
    out = tmp_path / "out"
    oof = tmp_path / "oof"
    orig = {}
    for fold in folds:
        file = oof / f"{fold.fold_name}.npz"
        write_arrays(
            file,
            test_pred_super=np.ones((2, 2)),
            test_std_super=np.full((2, 2), 0.1),
            test_cell_ids=np.array(["private1", "private2"]),
            y_true=np.ones((2, 2)),
        )
        orig[fold.fold_name] = sha256_file(file)

    def read_teacher(path, sha, assets, fold, *, strict, mode="t_priv_full"):
        assert (path.parent != oof) == strict
        assert sha256_file(path) == sha
        assert mode == "t_priv_full"

    monkeypatch.setattr(export, "verify_stage3_oof", lambda path: orig)
    monkeypatch.setattr(export, "read_teacher", read_teacher)
    monkeypatch.setattr(peer, "_manifest", lambda root: orig)
    return SimpleNamespace(exp=exp, out=out, oof=oof, orig=orig, contract=protocol_hash(exp, orig))


def _run(work, fold, run, teacher_sha: str, *, over_budget=False) -> tuple[dict, str]:
    folder = work.out / "runs" / fold.fold_name / run.slug
    panel, pred, model = (folder / name for name in ("panel.json", "student.pred.npz", "model.pt"))
    indices = list(range(run.k))
    write_summary(panel, {"indices": indices, "genes": [f"G{i}" for i in indices]})
    predictions = {
        f"test_{prefix}{suffix}": np.ones((2, 2), dtype="f")
        for prefix in ("", *(f"V{i}_" for i in range(5)))
        for suffix in ("mu", "sigma", "sigma_cal")
    }
    write_arrays(
        pred,
        test_idx=fold.test_idx,
        drug_ids=np.asarray(work.exp.assets.bundle.drug_ids),
        test_hallmark=np.ones((2, 1)),
        test_crispr=np.ones((2, 3)),
        test_cell_ids=np.array(["private1", "private2"]),
        test_y=np.ones((2, 2)),
        **predictions,
    )
    model.write_bytes(b"private model")
    marker = folder / "metrics.json"
    deployment = {
        "budget_passed": not over_budget,
        "deploy_params": 500000,
        "int8_bytes": 850001 if over_budget else 625000,
    }
    ctx = FoldRun(work.exp, fold, work.out, torch.device("cpu"), {}, {run.teacher: teacher_sha})
    meta = publish(
        marker,
        {
            "contract": ctx.signature(run),
            "code": work.exp.code,
            "fold": fold.fold_name,
            "slug": run.slug,
            "spec": asdict(run),
            "split_sha256": fold.split_sha256,
            "input_hash": digest(work.exp.signatures),
            "teacher_sha256": teacher_sha,
            "checkpoint": model.name,
            "validation": {"per_drug_scc": 0.4, "z_centered_ndcg5": 0.5},
            "deployment": deployment,
        },
        [model, pred, panel],
    )
    entry = {
        "slug": run.slug,
        "spec": asdict(run),
        "record_sha256": sha256_file(marker),
        "indices": indices,
        "teacher_sha256": teacher_sha,
        "pred_sha256": sha256_file(pred),
        "student_sha256": sha256_file(model),
        "metrics": {"per_drug_scc": 0.1, **deployment},
    }
    return entry, meta["contract"]


def _failed_d1(work, *, budget_stop=False) -> None:
    write_summary(
        work.out / "protocol.json",
        {
            "code": work.exp.code,
            "oof": work.orig,
            "data": work.exp.signatures,
            "contract": work.contract,
        },
    )
    files = []
    for fold in work.exp.folds[:5]:
        name = fold.fold_name
        root = work.out / "strict_oof_s0"
        teacher = root / "oof" / f"{name}.npz"
        write_arrays(
            teacher,
            hallmark_test=np.ones((2, 1)),
            crispr_test=np.ones((2, 3)),
            crispr_mask_test=np.ones((2, 3), bool),
            test_y=np.ones((2, 2)),
        )
        sha = sha256_file(teacher)
        write_summary(
            root / "metrics" / f"{name}.json",
            {
                "elapsed_seconds": 3,
                "neural_mode": "t_priv_full",
                "gbdt_backend": "lightgbm",
                "strict_nested_stacking": True,
                "fold_name": name,
                "n_pillar_fits": 15,
                "leakage_audit_passed": True,
                "oof_npz_sha256": sha,
            },
        )
        entries, contracts = {}, {}
        for label, run in d1().items():
            entries[label], contracts[label] = _run(
                work, fold, run, sha, over_budget=budget_stop and label == "D1/S0_Lite"
            )
            path, marker = peer._paths(work.out, run.variant, name)
            write_arrays(
                path,
                test_mu=np.zeros((2, 2), dtype="f"),
                test_idx=fold.test_idx,
                drug_ids=np.asarray(work.exp.assets.bundle.drug_ids),
            )
            write_summary(
                marker,
                {
                    "contract": peer._contract(run.variant, name, work.orig[name]),
                    "sha256": sha256_file(path),
                },
            )
        files.append(work.out / "results/d1" / f"{name}.json")
        publish(
            files[-1],
            {
                "contract": digest(["d1", {}, contracts]),
                "fold": name,
                "code": work.exp.code,
                "choices": {},
                "entries": entries,
            },
            [],
        )
        if budget_stop:
            return  # A failed size check occurs before the aggregate D1 receipt.
    first = work.out / "d1_gate.json"
    publish(first, {"contract": work.contract, "passed": False, "paired": {}}, _d1_files(work.out))
    publish(
        work.out / "m2_gate.json",
        {
            "contract": work.contract,
            "passed": False,
            "d1": {},
            "reason": "D1 failed",
        },
        [first],
    )


def test_partial_d1_budget_archive_roundtrip_does_not_unlock_m3(work: SimpleNamespace) -> None:
    _failed_d1(work, budget_stop=True)
    write_summary(work.out / "runtime.json", {"status": "stopped_at_d1_budget", "exit_code": 1})
    archive = export.export_evidence(work.out, work.exp, work.oof)
    out = work.out / "report"
    with pytest.raises(ValueError, match="Incomplete"):
        analyze.run(archive, out)
    result = analyze.run(archive, out, partial=True)
    assert result["status"] == "PARTIAL" and "gate" not in result
    assert result["reported_by_export"]["d1_passed"] is None
    assert result["reported_by_export"]["m2_passed"] is None
    assert result["reported_by_export"]["results"]["m3"] == []
    assert result["diagnostics"]["deployment_failures"] == [
        {"fold": S0_FOLDS[0], "label": "D1/S0_Lite", "deploy_params": 500000, "int8_bytes": 850001}
    ]
    assert not (out / analyze.BUNDLE).exists()


def test_failed_d1_exports_only_verified_required_fields(work: SimpleNamespace) -> None:
    _failed_d1(work)
    write_summary(work.out / "runtime.json", {"status": "gated", "token": "private"})
    path = export.export_evidence(work.out, work.exp, work.oof)
    manifest = export.verify_evidence(path)
    assert manifest["partial"] and not manifest["m3_complete"]
    assert manifest["d1_passed"] is manifest["m2_passed"] is False
    assert manifest["results"] == {"d1": list(S0_FOLDS), "m2": [], "m3": []}
    with ZipFile(path) as archive:
        assert json.loads(archive.read("runtime.json")) == {"status": "gated"}
        assert json.loads(archive.read("metadata/biology.json"))["hallmark_names"] == ["H1"]
        teachers = json.loads(archive.read("strict_teacher_summary.json"))
        assert set(teachers["strict"]) == set(S0_FOLDS)
        assert teachers["source_groups_equivalent"] and not teachers["source_groups_identical"]
        bound = json.loads(archive.read("d1_gate.json"))["artifacts"]
        assert len(bound) == 55
        peer_files = [name for name in archive.namelist() if name.startswith("peer_reference/")]
        assert len(peer_files) == 20
        assert all(bound[name] == manifest["files"][name] for name in peer_files)
        assert all(not f.endswith(".pt") for f in archive.namelist())
        for name in archive.namelist():
            if name.startswith("runs/") and name.endswith(".npz"):
                with np.load(BytesIO(archive.read(name)), allow_pickle=False) as z:
                    assert set(z.files) == {"test_idx", "test_mu"}
            if name.startswith("auxiliary/"):
                with np.load(BytesIO(archive.read(name)), allow_pickle=False) as z:
                    assert set(z.files) == {
                        "test_idx",
                        "teacher_mu",
                        "teacher_sigma",
                        "hallmark_test",
                        "crispr_test",
                        "crispr_mask_test",
                    }
                    np.testing.assert_allclose(z["teacher_sigma"], 0.1)
    before = sha256_file(path)
    assert sha256_file(export.export_evidence(work.out, work.exp, work.oof)) == before
    folder = work.out / "runs" / S0_FOLDS[0] / d1()["D1/S0_Lite"].slug
    for file in (
        folder / "panel.json",
        folder / "student.pred.npz",
        folder / "metrics.json",
        work.out / "results/d1" / f"{S0_FOLDS[0]}.json",
        work.out / "peer_reference/S0_Lite" / f"{S0_FOLDS[0]}.npz",
    ):
        original = file.read_bytes()
        file.write_bytes(b"{}")
        with pytest.raises(ValueError, match="SHA-256|completion marker"):
            export.export_evidence(work.out, work.exp, work.oof)
        assert sha256_file(path) == before
        file.write_bytes(original)


def test_cpu_only_cli_partial(work: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    files = []
    for fold in work.exp.folds:
        path = work.out / "fm_ablation" / f"{fold.fold_name}.json"
        pred = path.with_suffix(".pred.npz")
        write_arrays(pred, test_cell_ids=np.array(["private1", "private2"]))
        publish(path, {"fold_name": fold.fold_name}, [pred])
        files.append(path)
    publish(
        work.out / "fm_ablation_ridge.json",
        {
            "n_folds": 24,
            "n_configurations": 96,
            "spec": {"commit": work.exp.code, "dataset": ridge_inputs(work.exp)},
        },
        files,
    )
    monkeypatch.setattr(export, "load_experiment", lambda *args: work.exp)
    args = [
        "--out-dir",
        str(work.out),
        "--oof-dir",
        str(work.oof),
        "--v2-data-dir",
        str(work.exp.panels.parent),
    ]
    with pytest.raises(SystemExit):
        export.main(args)
    export.main([*args, "--resume"])
    path = work.out / "exports/stage4_evidence.zip"
    manifest = export.verify_evidence(path)
    assert manifest["partial"] and manifest["fm_ablation_complete"]
    assert manifest["d1_passed"] is manifest["m2_passed"] is None
    assert not any(manifest["results"].values())
    assert not any(name.endswith("pred.npz") for name in manifest["files"])
    path.with_suffix(".zip.sha256").write_text("changed")
    with pytest.raises(ValueError, match="Transport"):
        export.verify_evidence(path)


@pytest.mark.parametrize("label", ["main/S3_AnyModal_Lite", "main/S0_Lite", "D4/S0_Lite/bio"])
def test_reduced_student_fields(work: SimpleNamespace, label: str) -> None:
    fold = work.exp.folds[0]
    run = Run(label.split("/")[1])
    entry, contract = _run(work, fold, run, "teacher")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        assert (
            export._student(export._Writer(archive), work.out, work.exp, fold, [(label, entry)])
            == contract
        )
    expected = {"test_idx", "test_mu"}
    if label.startswith("main/"):
        expected |= {"test_sigma", "test_sigma_cal"}
    if "AnyModal" in label:
        expected |= {f"test_V{i}_{s}" for i in range(5) for s in ("mu", "sigma", "sigma_cal")}
    else:
        expected |= {"test_hallmark", "test_crispr"}
    with ZipFile(buffer) as archive:
        name = f"runs/{fold.fold_name}/{run.slug}/student.pred.npz"
        with np.load(BytesIO(archive.read(name)), allow_pickle=False) as z:
            assert set(z.files) == expected


def test_validation_screen_receipts_have_no_test_arrays(work: SimpleNamespace) -> None:
    fold = work.exp.folds[5]
    teachers = {"strict": {fold.fold_name: "teacher"}}
    rows = {}
    for label, run in fold_screen().items():
        _run(work, fold, run, "teacher")
        path = work.out / "runs" / fold.fold_name / run.slug / "metrics.json"
        rows[label] = json.loads(path.read_bytes())
    choices = _choose(rows)
    with ZipFile(BytesIO(), "w") as archive:
        writer = export._Writer(archive)
        writer.add(path.relative_to(work.out).as_posix(), path.read_bytes())
        export._screen(writer, work.out, work.exp, fold, teachers, choices)
        assert all(key.endswith("/metrics.json") for key in writer.files)
        assert len(writer.files) == len({run.slug for run in fold_screen().values()})
        with pytest.raises(ValueError, match="Validation choices"):
            export._screen(writer, work.out, work.exp, fold, teachers, {**choices, "head": "wrong"})
        path.write_bytes(b"{}")
        with pytest.raises(ValueError, match="validation receipt"):
            export._screen(writer, work.out, work.exp, fold, teachers, choices)


def test_invalid_or_sensitive_members_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.zip"
    for key, match in (("../bad", "invalid archive paths"), ("ok", "SHA-256")):
        with ZipFile(path, "w") as archive:
            writer = export._Writer(archive)
            with pytest.raises(ValueError, match="private"):
                writer.add("private.json", b'{"nested":[{"patient_ids":["A"]}]}')
            archive.writestr(key, "broken")
            archive.writestr(
                export.MANIFEST,
                json.dumps(
                    {
                        "schema": export.SCHEMA,
                        "files": {key: "invalid"},
                    }
                ),
            )
        path.with_suffix(".zip.sha256").write_text(f"{sha256_file(path)}  {path.name}\n")
        with pytest.raises(ValueError, match=match):
            export.verify_evidence(path)
