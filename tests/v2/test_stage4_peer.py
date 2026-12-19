"""Offline integrity and data-isolation checks for the pinned peer reproduction."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scripts.v2 import reproduce_stage4_peer as peer

from kite_drp.v2.contracts import sha256_file


@pytest.mark.parametrize("verify", [False, True])
def test_isolated_worker_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verify: bool
) -> None:
    monkeypatch.setenv("GOOGLE_TOKEN", "must-not-be-passed")
    monkeypatch.setenv("GITHUB_TOKEN", "must-not-be-passed")
    monkeypatch.setenv("PYTHONPATH", "must-not-be-passed")
    monkeypatch.setattr(peer, "_materialize", Mock())
    invoke = Mock()
    monkeypatch.setattr(peer.subprocess, "run", invoke)
    for folder in ("legacy", "v2", "oof"):
        (tmp_path / folder).mkdir()
    args = [
        "--data-dir",
        str(tmp_path / "legacy"),
        "--v2-data-dir",
        str(tmp_path / "v2"),
        "--out-dir",
        str(tmp_path / "results"),
        "--oof-dir",
        str(tmp_path / "oof"),
    ]
    if verify:
        args.append("--verify-only")
    with pytest.raises(SystemExit):
        peer.main(args)
    invoke.assert_not_called()
    peer.main([*args, "--resume"])
    cmd = invoke.call_args.args[0]
    options = invoke.call_args.kwargs
    assert cmd[1:3] == ["-I", "-B"] and "--resume" in cmd
    assert ("--verify-only" in cmd) == verify
    assert cmd[cmd.index("--device") + 1] == "auto"
    assert not {"PYTHONPATH", "GOOGLE_TOKEN", "GITHUB_TOKEN"} & options["env"].keys()
    assert options["check"] and options["cwd"] != peer.ROOT
    assert not (tmp_path / "results").exists()


def test_verify_paths_fail_before_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(peer, "ROOT", tmp_path)
    probe = Mock()
    monkeypatch.setattr(peer, "_materialize", probe)
    for folder in ("legacy", "v2", "oof"):
        (tmp_path / folder).mkdir()
    args = [
        "--verify-only",
        "--resume",
        "--data-dir",
        str(tmp_path / "legacy"),
        "--v2-data-dir",
        str(tmp_path / "v2"),
        "--oof-dir",
        str(tmp_path / "oof"),
        "--out-dir",
        str(tmp_path / "results"),
    ]
    with pytest.raises(ValueError, match="separate"):
        peer.main([*args, "--out-dir", str(tmp_path / "oof" / "result")])
    with pytest.raises(ValueError, match="working data"):
        peer.main([*args, "--v2-data-dir", str(tmp_path / "data/processed/v2")])
    with pytest.raises(NotADirectoryError):
        peer.main([*args, "--oof-dir", str(tmp_path / "missing")])
    with pytest.raises(RuntimeError, match="isolated"):
        peer.main([*args, "--worker"])
    probe.assert_not_called()
    assert not (tmp_path / "results").exists()


def test_verify_runtime_rejects_missing_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    peer._verify_runtime("auto")
    with pytest.raises(RuntimeError, match="not available"):
        peer._verify_runtime("cuda")


@pytest.mark.parametrize("local", [True, False])
def test_materialization_refuses_unverified_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local: bool
) -> None:
    # Test both full-history and single-branch clones without using Git or the network.
    calls = []

    def fake_git(*args: str, stdin: bytes = b"") -> SimpleNamespace:
        calls.append(args)
        if args[0] == "fetch":
            assert args[-2:] == ("origin", peer.PEER_COMMIT)
            return SimpleNamespace(returncode=0)
        if args[1] == "-e":
            return SimpleNamespace(returncode=0 if local else 1)
        assert args == ("cat-file", "--batch")
        requests = stdin.decode().splitlines()
        assert all(s.startswith(peer.PEER_COMMIT + ":") for s in requests)
        return SimpleNamespace(returncode=0, stdout=b"hash blob 3\nbad\n" * len(requests))

    monkeypatch.setattr(peer, "_git", fake_git)
    with pytest.raises(ValueError, match="fingerprint"):
        peer._materialize(tmp_path)
    assert not list(tmp_path.iterdir())
    assert ("fetch" in [call[0] for call in calls]) != local
    (tmp_path / "other.py").write_text("raise AssertionError()", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected file"):
        peer._legacy(tmp_path)


def test_pinned_assets_verify_all_24(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = peer._manifest(peer.ROOT)
    assert len(real) == 24 and set(peer.FOLDS) <= set(real)
    args = argparse.Namespace(
        data_dir=tmp_path / "base", v2_data_dir=tmp_path / "cloud", oof_dir=tmp_path / "oof"
    )
    for relative in peer._BASE:
        data = args.data_dir / relative
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_bytes(relative.encode())
        pointer = tmp_path / "data/processed" / relative
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(f"pointer\noid sha256:{sha256_file(data)}\n", encoding="utf-8")
    hashes = {}
    args.oof_dir.mkdir()
    for fold in real:
        file = args.oof_dir / f"{fold}.npz"
        file.write_bytes(fold.encode())
        hashes[fold] = sha256_file(file)
    monkeypatch.setattr(peer, "_manifest", lambda root: hashes)
    assert peer._verify_assets(args, tmp_path) == hashes
    (args.oof_dir / "p4_lto_s0_f8.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="p4_lto_s0_f8"):
        peer._verify_assets(args, tmp_path)
    (args.data_dir / peer._BASE[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="input SHA"):
        peer._verify_assets(args, tmp_path)


@dataclass
class _Bundle:
    y_matrix: np.ndarray
    obs_mask: np.ndarray
    pairs: pd.DataFrame
    drug_ids: list[str]

    @property
    def cell_ids(self) -> list[str]:
        return [f"C{i}" for i in range(len(self.y_matrix))]


def test_verify_worker_checks_all_folds_without_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(
        data_dir=tmp_path / "data",
        v2_data_dir=tmp_path / "cloud",
        oof_dir=tmp_path / "oof",
        out_dir=tmp_path / "out",
        device="cpu",
        verify_only=True,
        resume=True,
    )
    rows = np.arange(10)
    bundle = _Bundle(
        np.arange(30, dtype=np.float32).reshape(10, 3),
        np.ones((10, 3), dtype=bool),
        pd.DataFrame({"y": [1]}),
        ["D1", "D2", "D3"],
    )
    folds = [
        SimpleNamespace(fold_name=name, train_idx=rows[rows % 5 != i], test_idx=rows[rows % 5 == i])
        for i, name in enumerate(peer.FOLDS)
    ]
    hashes = peer._manifest(peer.ROOT)
    cli = SimpleNamespace(
        _parse_args=Mock(
            return_value=argparse.Namespace(**vars(args), processed_dir=args.data_dir)
        ),
        load_stage3_assets=Mock(return_value=SimpleNamespace(bundle=bundle)),
        _select_folds=Mock(return_value=folds),
        load_oof_fold_cache=Mock(),
    )
    legacy, runtime, assets = Mock(return_value=cli), Mock(), Mock(return_value=hashes)
    monkeypatch.setattr(peer, "_legacy", legacy)
    monkeypatch.setattr(peer, "_verify_runtime", runtime)
    monkeypatch.setattr(peer, "_verify_assets", assets)
    train = Mock(side_effect=AssertionError("Preflight entered training"))
    monkeypatch.setattr(peer, "_run_fold", train)
    peer._worker(args)
    legacy.assert_called_once_with(Path.cwd())
    runtime.assert_called_once_with("cpu")
    assets.assert_called_once_with(args, Path.cwd())
    assert "preflight passed" in capsys.readouterr().out
    assert not args.out_dir.exists()
    assert cli.load_oof_fold_cache.call_count == 5
    for call in cli.load_oof_fold_cache.call_args_list:
        file, fold, redacted = call.args
        assert file == args.oof_dir / f"{fold.fold_name}.npz"
        assert call.kwargs["expected_sha256"] == hashes[fold.fold_name]
        assert redacted.pairs.empty and not redacted.obs_mask[fold.test_idx].any()
        assert np.isnan(redacted.y_matrix[fold.test_idx]).all()
    _, marker = peer._paths(args.out_dir, peer.VARIANTS[0], peer.FOLDS[0])
    marker.parent.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="contract"):
        peer._worker(args)
    assert marker.read_bytes() == b"{}"
    folds[-1].test_idx = folds[0].test_idx
    with pytest.raises(ValueError, match="exactly once"):
        peer._worker(args)
    train.assert_not_called()


def test_paired_reproduction_masks_holdouts_and_checks_resume(tmp_path: Path) -> None:
    fold = SimpleNamespace(
        fold_name=peer.FOLDS[2], train_idx=np.arange(10), test_idx=np.array([13, 12])
    )
    bundle = _Bundle(
        np.arange(42, dtype=np.float32).reshape(14, 3),
        np.ones((14, 3), bool),
        pd.DataFrame({"test_label": [42]}),
        ["D1", "D2", "D3"],
    )
    args = argparse.Namespace(
        resume=True,
        oof_dir=tmp_path,
        out_dir=tmp_path,
        seed=42,
        cal_fraction=0.15,
        attribution_lambda_factor=10,
        attribution_subsamples=5,
        max_gene_corr=0.9,
        hvg_pool_multiplier=4.0,
        min_hvg_pool=256,
    )
    fit = Mock(
        return_value={
            "predictions": {"test": {"mu": np.eye(2, 3, dtype=np.float32)}},
            "fit_idx": list(range(8)),
            "cal_idx": [8, 9],
            "best_epoch": 8,
            "result": SimpleNamespace(device="cpu"),
        }
    )
    panel = Mock(return_value={"panels": {"128": {"indices": list(range(128))}}})
    cli = SimpleNamespace(
        load_oof_fold_cache=Mock(),
        train_and_evaluate_fold=fit,
        prepare_blocks_for_variant=Mock(),
        get_variant=Mock(),
        _train_config=Mock(),
        _loss_config=Mock(),
        select_attribution_panels_for_fold=panel,
    )
    name = fold.fold_name
    digest = peer._manifest(peer.ROOT)[name]
    peer._run_fold(cli, args, fold, bundle, digest)
    peer._run_fold(cli, args, fold, bundle, digest)
    assert fit.call_count == 2 and panel.call_count == 1
    for call in [*fit.call_args_list, panel.call_args]:
        trained = call.kwargs["bundle"]
        assert trained.pairs.empty and not trained.obs_mask[10:].any()
        assert np.isnan(trained.y_matrix[10:]).all()
        np.testing.assert_array_equal(trained.y_matrix[:10], bundle.y_matrix[:10])
    assert np.isfinite(bundle.y_matrix).all() and not bundle.pairs.empty
    assert panel.call_args.kwargs["hvg_pool_multiplier"] == 4
    fields = {"drug_ids": bundle.drug_ids, "test_idx": fold.test_idx, "oof_sha256": digest}
    for variant in peer.VARIANTS:
        output = peer.load_peer_reference(tmp_path, variant, name, **fields)
        np.testing.assert_array_equal(output, np.eye(2, 3))
        path, marker = peer._paths(tmp_path, variant, name)
        assert json.loads(marker.read_bytes())["contract"]["origin"] == "reproduction"
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == {"test_idx", "drug_ids", "test_mu"}
    for changed in [
        {"drug_ids": bundle.drug_ids[::-1]},
        {"test_idx": fold.test_idx[::-1]},
        {"oof_sha256": "wrong"},
    ]:
        with pytest.raises(ValueError):
            peer.load_peer_reference(tmp_path, peer.VARIANTS[0], name, **(fields | changed))
    path, marker = peer._paths(tmp_path, peer.VARIANTS[0], name)
    path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        peer._run_fold(cli, args, fold, bundle, digest)
    assert fit.call_count == 2
    meta = json.loads(marker.read_bytes())
    meta["contract"]["peer_commit"] = "wrong"
    marker.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="contract"):
        peer.load_peer_reference(tmp_path, peer.VARIANTS[0], name, **fields)
