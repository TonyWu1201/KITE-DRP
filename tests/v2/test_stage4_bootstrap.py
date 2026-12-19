"""Control-plane rehearsal only. No network, GPU, private data or Drive writes."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from scripts.v2 import colab_stage4_bootstrap as boot


def _fake_cloud(tmp_path, monkeypatch, *, stop=False, corrupt=False, fault=False):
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


def test_colab_releases_on_success(tmp_path, monkeypatch):
    services = Mock(), Mock(), Mock()
    monkeypatch.setattr(boot, "_colab_services", lambda: services)
    monkeypatch.setattr(boot, "_hardware", lambda *_: {"gpu": "T4"})
    monkeypatch.setattr(boot, "_setup_colab", lambda: None)
    monkeypatch.setattr(boot, "_checkout", lambda *_: tmp_path)
    monkeypatch.setattr(boot, "_command", Mock(return_value=0))
    monkeypatch.setattr(boot, "_run_stages", Mock(return_value=(0, tmp_path / "fixture.zip")))
    project = Path("/content/drive/MyDrive/KITE-DRP-v2")
    monkeypatch.setattr(boot, "Path", lambda x: tmp_path if Path(x) == project else Path(x))
    assert boot.main(["--resume"]) == 0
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
    assert script.rstrip() in src
    assert 'STAGE = "all"' in src and 'main(["--stage", STAGE, "--resume"])' in src
    assert len(boot.TRAINING_COMMIT) == 40 and boot.TRAINING_COMMIT in src
