"""Control-plane rehearsal only. No network, GPU, private data or Drive writes."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scripts.v2 import colab_stage4_bootstrap as boot


def _fake_cloud(tmp_path, monkeypatch, *, stop=False, corrupt=False, fault=False, budget=None):
    calls = []

    def invoke(argv, **_kwargs):
        assert argv[:2] == [boot.sys.executable, "-m"]
        assert "--resume" in argv
        name = argv[2].split(".")[-1]
        if name == "run_stage4_students":
            name = argv[argv.index("--stage") + 1]
        if name == "reproduce_stage4_peer":
            assert "--verify-only" in argv
        calls.append(name)
        out = Path(argv[argv.index("--out-dir") + 1])
        assert out == tmp_path / "stage4_cache"
        if name == "m2":
            if budget is not None:
                return budget(out, _kwargs["error_tail"])
            if fault:
                return 7
            (out / "m2_gate.json").write_text(json.dumps({"passed": not stop}))
            return 4 if stop else 0
        if name == "export_stage4":
            target = out / "exports/stage4_evidence.zip"
            target.parent.mkdir()
            target.write_bytes(b"fixture archive")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            target.with_suffix(".zip.sha256").write_text("wrong" if corrupt else digest)
        return 0

    monkeypatch.setattr(boot, "_command", invoke)
    return calls


@pytest.mark.parametrize("stop", [False, True])
def test_bootstrap_training_gate_and_resume(tmp_path, monkeypatch, stop):
    calls = _fake_cloud(tmp_path, monkeypatch, stop=stop)
    args = boot._parse(["--resume"])
    code, archive = boot._run_stages(
        args, tmp_path / "repo", tmp_path, boot.time.monotonic(), {}, colab=True
    )
    assert code == (4 if stop else 0)
    assert calls == [
        "verify",
        "reproduce_stage4_peer",
        "m2",
        *([] if stop else ["m3"]),
        "export_stage4",
    ]
    assert archive.is_file()
    receipt = json.loads((tmp_path / "stage4_cache/runtime.json").read_text())
    assert receipt["exit_code"] == code
    assert receipt["status"] == ("stopped_at_gate" if stop else "training_complete")


@pytest.mark.parametrize("fault", [True, False])
def test_abort_training_or_damaged_archive(tmp_path, monkeypatch, fault):
    calls = _fake_cloud(tmp_path, monkeypatch, fault=fault, corrupt=not fault)
    with pytest.raises((ValueError, RuntimeError), match="exited 7|SHA-256"):
        boot._run_stages(
            boot._parse(["--resume"]),
            tmp_path / "repo",
            tmp_path,
            boot.time.monotonic(),
            {},
            colab=True,
        )
    if fault:
        assert "m3" not in calls and "export_stage4" not in calls


def _budget_receipts(out, error_tail, failed="S0_Lite", problem=None):
    """Write synthetic D1 receipts using the locked producer's actual seal and model slugs."""
    from kite_drp.v2.distill.assets import digest, publish
    from kite_drp.v2.distill.protocol import d1

    grid = d1()
    protocol = {
        "code": boot.TRAINING_COMMIT,
        "protocol": {"diagnostics": {label: asdict(spec) for label, spec in grid.items()}},
    }
    (out / "protocol.json").write_text(json.dumps(protocol))
    for i in (0, 1):
        fold = f"p1_lco_s0_f{i}"
        entries, contracts = {}, {}
        for label, spec in grid.items():
            folder = out / "runs" / fold / spec.slug
            folder.mkdir(parents=True)
            paths = [folder / name for name in ("model.pt", "student.pred.npz", "panel.json")]
            paths[0].write_bytes(b"fixture")
            np.savez(paths[1], test_idx=np.array([0, 1]), test_mu=np.ones((2, 1)), drug_ids=["D1"])
            indices = list(range(spec.k))
            paths[2].write_text(json.dumps({"indices": indices}))
            marker = folder / "metrics.json"
            ok = not (i == 1 and spec.variant == failed and problem != "no_denial")
            if problem == "integer" and not ok:
                ok = 0
            contracts[label] = digest([spec.slug, fold])
            meta = publish(
                marker,
                {
                    "code": boot.TRAINING_COMMIT,
                    "fold": fold,
                    "slug": spec.slug,
                    "contract": contracts[label],
                    "spec": asdict(spec),
                    "split_sha256": digest(fold),
                    "input_hash": digest({}),
                    "teacher_sha256": digest(fold),
                    "checkpoint": "model.pt",
                    "deployment": {"budget_passed": ok},
                },
                paths,
            )
            entries[label] = {
                "slug": spec.slug,
                "spec": asdict(spec),
                "indices": indices,
                "teacher_sha256": meta["teacher_sha256"],
                "metrics": {"budget_passed": ok, "per_drug_scc": 0.3},
                "record_sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
                "pred_sha256": meta["artifacts"]["student.pred.npz"],
                "student_sha256": meta["artifacts"]["model.pt"],
            }
            if problem == "fit_hash" and not ok:
                marker.write_bytes(b"{}")
            if problem == "budget_conflict" and not ok:
                entries[label]["metrics"]["budget_passed"] = True
        if problem == "incomplete" and i == 1:
            entries.pop("D1/S1_128_Lite")
        path = out / "results/d1" / f"{fold}.json"
        publish(
            path,
            {
                "contract": digest(["d1", {}, contracts]),
                "code": boot.TRAINING_COMMIT,
                "entries": entries,
                "choices": {},
                "fold": fold,
            },
            [],
        )
        if (problem == "prior_hash" and i == 0) or (problem == "fold_hash" and i == 1):
            record = json.loads(path.read_bytes())
            record["record_sha256"] = "0" * 64
            path.write_text(json.dumps(record))
    if problem in ("d1_gate", "m2_gate", "m3_complete"):
        (out / f"{problem}.json").write_text('{"passed":true}')
    if problem == "wrong_tier":
        failed = "S1_128_Lite"
    error_tail.append(
        "RuntimeError: interrupted"
        if problem == "other_fault"
        else f"ValueError: D1 model outside deployment limits: {failed}"
    )
    return 1


@pytest.mark.parametrize("failed", ["S0_Lite", "S1_128_Lite"])
def test_confirmed_d1_budget_failure_exports_only_partial(tmp_path, monkeypatch, failed):
    calls = _fake_cloud(
        tmp_path,
        monkeypatch,
        budget=lambda out, tail: _budget_receipts(out, tail, failed=failed),
    )
    code, archive = boot._run_stages(
        boot._parse(["--resume"]),
        tmp_path / "repo",
        tmp_path,
        boot.time.monotonic(),
        {},
        colab=True,
    )
    assert calls == ["verify", "reproduce_stage4_peer", "m2", "export_stage4"]
    assert code == 1 and archive.is_file()
    out = tmp_path / "stage4_cache"
    runtime = json.loads((out / "runtime.json").read_bytes())
    assert runtime["status"] == "stopped_at_d1_budget"
    assert runtime["exit_code"] == code and runtime["release_requested"] is True
    assert not (out / "d1_gate.json").exists() and not (out / "m2_gate.json").exists()


def test_locked_exporter_accepts_partial_d1_without_gates(tmp_path, monkeypatch):
    from scripts.v2 import export_stage4 as export
    from scripts.v2.run_stage4_students import protocol_hash

    from kite_drp.v2.distill.assets import digest

    tail = []
    _budget_receipts(tmp_path, tail)
    assert boot._d1_budget_stop(tmp_path, tail)
    names = [f"p1_lco_s0_f{i}" for i in (0, 1)]
    exp = SimpleNamespace(
        code=boot.TRAINING_COMMIT,
        signatures={},
        assets=SimpleNamespace(bundle=SimpleNamespace(drug_ids=["D1"])),
        folds=[
            SimpleNamespace(fold_name=n, split_sha256=digest(n), test_idx=np.array([0, 1]))
            for n in names
        ],
    )
    path = tmp_path / "protocol.json"
    protocol = json.loads(path.read_bytes())
    protocol.update(contract=protocol_hash(exp, {}), data={}, oof={})
    path.write_text(json.dumps(protocol))
    # Only the upstream data and teacher preflight are replaced. Run the real ZIP exporter.
    monkeypatch.setattr(export, "verify_stage3_oof", lambda *_: {})
    monkeypatch.setattr(export, "_metadata", lambda *_: None)
    monkeypatch.setattr(export, "_auxiliary", lambda *_: {"strict": {n: digest(n) for n in names}})
    target = export.export_evidence(tmp_path, exp, tmp_path / "oof")
    manifest = export.verify_evidence(target)
    assert manifest["results"] == {"d1": names, "m2": [], "m3": []}
    assert manifest["partial"] and not manifest["m3_complete"]
    assert manifest["d1_passed"] is manifest["m2_passed"] is None
    assert not any(name.endswith("gate.json") for name in manifest["files"])


@pytest.mark.parametrize(
    "problem",
    [
        "prior_hash",
        "fold_hash",
        "fit_hash",
        "incomplete",
        "integer",
        "budget_conflict",
        "other_fault",
        "wrong_tier",
        "no_denial",
        "d1_gate",
        "m2_gate",
        "m3_complete",
    ],
)
def test_never_promote_stale_or_invalid_budget_failures(tmp_path, monkeypatch, problem):
    calls = _fake_cloud(
        tmp_path,
        monkeypatch,
        budget=lambda out, tail: _budget_receipts(out, tail, problem=problem),
    )
    with pytest.raises(RuntimeError, match="m2 exited 1"):
        boot._run_stages(
            boot._parse(["--resume"]),
            tmp_path / "repo",
            tmp_path,
            boot.time.monotonic(),
            {},
            colab=True,
        )
    assert calls == ["verify", "reproduce_stage4_peer", "m2"]
    runtime = json.loads((tmp_path / "stage4_cache/runtime.json").read_bytes())
    assert runtime["status"] == "interrupted" and runtime["exit_code"] == 1


def test_m2_error_capture_forwards_logs_and_retains_nonzero_exit(capsys):
    tail = []
    message = "D1 model outside deployment limits: S0_Lite"
    code = boot._command(
        [boot.sys.executable, "-B", "-c", f"raise ValueError({message!r})"],
        check=False,
        error_tail=tail,
    )
    assert code == 1 and tail == ["ValueError: " + message]
    assert "Traceback" in capsys.readouterr().err


@pytest.mark.parametrize("stage", ["verify", "m0-cpu", "m0-s0", "m2", "m3", "export"])
def test_standalone_stages_do_not_expand(tmp_path, monkeypatch, stage):
    calls = _fake_cloud(tmp_path, monkeypatch)
    (tmp_path / "stage4_cache").mkdir()
    boot._run_stages(
        boot._parse(["--resume", "--stage", stage]),
        tmp_path / "repo",
        tmp_path,
        boot.time.monotonic(),
        {},
        colab=False,
    )
    assert ("m3" in calls) == (stage == "m3")
    assert ("m2" in calls) == (stage == "m2")
    if stage == "export":
        assert calls == ["export_stage4"]


def test_colab_releases_even_if_drive_authorization_aborts(monkeypatch):
    services = Mock(), Mock(), Mock()
    monkeypatch.setattr(boot, "_colab_services", lambda: services)
    monkeypatch.setattr(boot, "_hardware", lambda *_: {"gpu": "L4"})
    services[0].mount.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        boot.main(["--resume"])
    services[2].unassign.assert_called_once_with()


@pytest.mark.parametrize("code", [0, 1, 4])
def test_colab_releases_after_download_even_when_stopped(tmp_path, monkeypatch, code):
    services = Mock(), Mock(), Mock()
    monkeypatch.setattr(boot, "_colab_services", lambda: services)
    monkeypatch.setattr(boot, "_hardware", lambda *_: {"gpu": "T4"})
    monkeypatch.setattr(boot, "_setup_colab", lambda: None)
    monkeypatch.setattr(boot, "_checkout", lambda *_: tmp_path)
    monkeypatch.setattr(boot, "_command", Mock(return_value=0))
    monkeypatch.setattr(boot, "_run_stages", Mock(return_value=(code, tmp_path / "fixture.zip")))
    project = Path("/content/drive/MyDrive/KITE-DRP-v2")
    monkeypatch.setattr(boot, "Path", lambda x: tmp_path if Path(x) == project else Path(x))
    assert boot.main(["--resume"]) == code
    assert services[1].download.call_count == 2
    services[2].unassign.assert_called_once_with()


def test_resume_required_and_data_paths_protected(tmp_path):
    with pytest.raises(SystemExit):
        boot._parse([])
    args = boot._parse(["--resume", "--out-dir", str(tmp_path / "data_v2")])
    with pytest.raises(ValueError, match="Overlapping"):
        boot._paths(args, tmp_path / "repo", tmp_path)


def test_refuse_unapproved_gpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "Other card")
    with pytest.raises(RuntimeError, match="L4"):
        boot._hardware(boot._parse(["--resume"]), True)


def test_colab_notebook_is_the_same_pinned_launcher():
    repo = Path(__file__).resolve().parents[2]
    data = json.loads((repo / "notebooks/v2/stage4_colab_runner.ipynb").read_text(encoding="utf-8"))
    assert data["metadata"]["colab"]["gpuType"] == "L4"
    (code,) = [cell for cell in data["cells"] if cell["cell_type"] == "code"]
    assert not code["outputs"] and code["execution_count"] is None
    src = "".join(code["source"])
    compile(src, "stage4_colab_runner.ipynb", "exec")
    script = Path(boot.__file__).read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
    assert "".join(code["source"][1:-4]).encode("utf-8") == script.encode("utf-8")
    assert 'STAGE = "all"' in src and 'main(["--stage", STAGE, "--resume"])' in src
    assert len(boot.TRAINING_COMMIT) == 40 and boot.TRAINING_COMMIT in src
