"""Reproduce two legacy students for paired p1_lco_s0 comparisons only.

The published 0.2179 and 0.2599 are 15-fold estimates. These five-fold
predictions are reproductions from the peer commit, never original artifacts
or strict student targets. Only the old protocol uses the old OOF caches.
Use --verify-only --resume with the same directories to check the isolated
runtime, pinned inputs and existing results without fitting or publishing.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PEER_COMMIT = "08e0703c4f3550b5ff5958bcc2b1721d49ffcfe5"
SNAPSHOT_SHA256 = "33537ea3826fcce925a89652cb2b31110bcbb1be3bb159da96394d1716f9e5cb"
MANIFEST_SHA256 = "8021098f94950b81875e61f8e530af2bd41e2a1772df919c70e742a5a6a6f120"
FOLDS = tuple(f"p1_lco_s0_f{i}" for i in range(5))
VARIANTS = ("S0_Lite", "S1_128_Lite")
_ENTRY = "scripts/v2/run_stage4_students.py"
_SUMMARY = "experiments/v2/stage3/stage3_teacher_summary.json"
_META = "configs/v2/stage2_meta"
_BASE = (
    "teacher_inputs.npz",
    "teacher_pairs.parquet",
    "drug_features.npz",
    "student_inputs/panel_mutations_A.npz",
    "student_inputs/mut_burden.parquet",
)
_MODULES = (
    "__init__",
    "contracts",
    "metrics",
    "student_inputs",
    "baselines",
    "phase0_probe",
    "teachers/__init__",
    "teachers/data_bridge",
    "models/__init__",
    "models/student",
    "models/sentinel",
    "distill/__init__",
    "distill/calibration",
    "distill/data",
    "distill/losses",
    "distill/runner",
    "distill/trainer",
)
_FILES = sorted(
    [
        _ENTRY,
        _SUMMARY,
        "src/kite_drp/__init__.py",
        f"{_META}/external_holdout_lock.json",
        f"{_META}/p1_lco_s0.json",
        "configs/v2/stage3_meta/gdsc2_canonical_groups.json",
        *(f"src/kite_drp/v2/{name}.py" for name in _MODULES),
        *(f"data/processed/{name}" for name in _BASE),
    ]
)


def _git(*args: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    # Do not log remote URLs, authentication diagnostics or process environment.
    return subprocess.run(
        ["git", "--no-replace-objects", "--no-optional-locks", *args],
        cwd=ROOT,
        input=stdin,
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )


def _check_snapshot(blobs: dict[str, bytes]) -> None:
    digest = hashlib.sha256()
    for name in _FILES:
        digest.update(name.encode() + b"\0" + hashlib.sha256(blobs[name]).digest())
    if digest.hexdigest() != SNAPSHOT_SHA256:
        raise ValueError("Peer source or metadata fingerprint mismatch")


def _materialize(folder: Path) -> None:
    """Read raw Git objects, never check out, import or execute the remote branch."""
    if _git("cat-file", "-e", f"{PEER_COMMIT}^{{commit}}").returncode:
        # A single-branch Colab clone need not contain the peer's Git objects.
        fetch = _git(
            "fetch",
            "--quiet",
            "--no-write-fetch-head",
            "--no-tags",
            "--no-recurse-submodules",
            "--depth=1",
            "origin",
            PEER_COMMIT,
        )
        if fetch.returncode:
            raise RuntimeError(f"Cannot fetch pinned peer commit {PEER_COMMIT} from origin")
    request = "".join(f"{PEER_COMMIT}:{name}\n" for name in _FILES).encode()
    read = _git("cat-file", "--batch", stdin=request)
    if read.returncode:
        raise RuntimeError("Cannot read pinned peer Git blobs")
    stream = io.BytesIO(read.stdout)
    blobs = {}
    for name in _FILES:
        header = stream.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Missing pinned peer file {name}")
        blobs[name] = stream.read(int(header[2]))
        if stream.read(1) != b"\n":
            raise ValueError("Truncated pinned peer blob")
    _check_snapshot(blobs)
    for name, raw in blobs.items():
        dest = folder / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(raw)


def _manifest(root: Path) -> dict[str, str]:
    summary = json.loads((root / _SUMMARY).read_text(encoding="utf-8"))
    manifest = summary["oof_sha256_manifest"]
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if len(manifest) != 24 or hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Expected the pinned 24-fold Stage 3 OOF manifest")
    return {Path(key).stem: value for key, value in manifest.items()}


def _input_path(path: Path) -> Path:
    actual = path.resolve()
    if actual.is_relative_to((ROOT / "data/processed/v2").resolve()):
        raise ValueError("Peer cannot read local Stage 2 working data")
    return actual


def _check_paths(args: argparse.Namespace) -> None:
    """Check paths without creating an output directory or probing it with writes."""
    out = args.out_dir.resolve()
    if out.is_relative_to((ROOT / "data").resolve()):
        raise ValueError("Peer output directory cannot be under repository data")
    for path in (args.data_dir, args.v2_data_dir, args.oof_dir):
        src = _input_path(path)
        if not src.is_dir():
            raise NotADirectoryError(src)
        if src.is_relative_to(out) or out.is_relative_to(src):
            raise ValueError("Peer output must be separate from every input")
    existing = next((p for p in (out, *out.parents) if p.exists()), None)
    if existing is None or not existing.is_dir() or not os.access(existing, os.W_OK):
        raise PermissionError("No writable parent for peer output")
    for variant in VARIANTS:
        folder = out / "peer_reference" / variant
        for part in (folder.parent, folder):
            if part.is_symlink() or (part.exists() and not part.is_dir()):
                raise ValueError("Unexpected peer output path")


def _verify_assets(args: argparse.Namespace, snapshot: Path) -> dict[str, str]:
    from kite_drp.v2.contracts import sha256_file

    # LFS pointers in the pinned revision bind the five exact baseline files.
    for name in _BASE:
        pointer = (snapshot / "data/processed" / name).read_text().splitlines()
        actual = _input_path(args.data_dir / name)
        if pointer[1] != f"oid sha256:{sha256_file(actual)}":
            raise ValueError(f"Legacy input SHA-256 mismatch: {name}")
    # Never give the legacy loader a directory containing untracked parquet.
    # Its only v2 inputs are the pinned split, group map and external lock.
    # Verify any materialized cloud lock before relying on the pinned copy.
    cloud_lock = _input_path(args.v2_data_dir / "external_holdout_lock.json")
    locked = snapshot / _META / "external_holdout_lock.json"
    if cloud_lock.is_file():
        raw = cloud_lock.read_bytes()
        pointer = raw.startswith(b"version https://git-lfs.github.com/spec/v1")
        if not pointer and json.loads(raw) != json.loads(locked.read_bytes()):
            raise ValueError("Conflicting external holdout lock")
    hashes = _manifest(snapshot)
    if hashes != _manifest(ROOT):
        raise ValueError("Current and legacy OOF manifests differ")
    for fold, expected in hashes.items():
        if sha256_file(_input_path(args.oof_dir / f"{fold}.npz")) != expected:
            raise ValueError(f"Legacy OOF SHA-256 mismatch: {fold}")
    return hashes


def _paths(out: Path, variant: str, fold: str) -> tuple[Path, Path]:
    if fold not in FOLDS or variant not in VARIANTS:
        raise ValueError("Only S0_Lite and S1_128_Lite on p1_lco_s0 are reproducible")
    path = out / "peer_reference" / variant / f"{fold}.npz"
    marker = path.with_suffix(".json")
    if any(p.is_symlink() or (p.exists() and not p.is_file()) for p in (path, marker)):
        raise ValueError("Unexpected peer artifact path")
    return path, marker


def _contract(variant: str, fold: str, oof_sha256: str) -> dict[str, Any]:
    return {
        "schema": 1,
        "origin": "reproduction",
        "peer_commit": PEER_COMMIT,
        "snapshot_sha256": SNAPSHOT_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
        "oof_sha256": oof_sha256,
        "variant": variant,
        "fold_name": fold,
        "seed": 42,
        "cal_fraction": 0.15,
        "epochs": 160,
        "selector": "hybrid-512" if variant == "S1_128_Lite" else "none",
    }


def _validate(idx: np.ndarray, drugs: np.ndarray, mu: np.ndarray) -> None:
    if (
        idx.ndim != 1
        or not len(idx)
        or idx.dtype.kind not in "iu"
        or (idx < 0).any()
        or np.unique(idx).size != idx.size
        or drugs.ndim != 1
        or not len(drugs)
        or drugs.dtype.kind != "U"
        or (drugs == "").any()
        or np.unique(drugs).size != drugs.size
        or mu.shape != (len(idx), len(drugs))
        or mu.dtype != np.float32
        or not np.isfinite(mu).all()
    ):
        raise ValueError("Invalid peer predictions or axes")


def load_peer_reference(
    out_dir: str | Path,
    variant: str,
    fold_name: str,
    *,
    test_idx: np.ndarray,
    drug_ids: list[str] | np.ndarray,
    oof_sha256: str | None = None,
) -> np.ndarray:
    """Load one reproduction with identical fold, row order, drug axis and cache."""
    from kite_drp.v2.contracts import sha256_file

    path, marker = _paths(Path(out_dir), variant, fold_name)
    expected = _manifest(ROOT)[fold_name]
    if oof_sha256 is not None and oof_sha256 != expected:
        raise ValueError("Expected the original Stage 3 OOF SHA-256 for the peer")
    meta = json.loads(marker.read_bytes())
    if meta.get("contract") != _contract(variant, fold_name, expected):
        raise ValueError("Peer reproduction contract mismatch")
    if meta.get("sha256") != sha256_file(path):
        raise ValueError("Peer reproduction SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"test_idx", "drug_ids", "test_mu"}:
            raise ValueError("Unexpected peer prediction fields")
        idx, ids, mu = data["test_idx"], data["drug_ids"], data["test_mu"]
    _validate(idx, ids, mu)
    if not np.array_equal(idx, test_idx) or not np.array_equal(ids, np.asarray(drug_ids, str)):
        raise ValueError("Peer test rows or drug axis mismatch")
    return mu


def _train_only(bundle: Any, train_idx: np.ndarray) -> Any:
    """Hide non-training labels even from the peer's post-fit evaluator."""
    labels = np.full_like(bundle.y_matrix, np.nan)
    mask = np.zeros_like(bundle.obs_mask)
    labels[train_idx] = bundle.y_matrix[train_idx]
    mask[train_idx] = bundle.obs_mask[train_idx]
    return replace(bundle, y_matrix=labels, obs_mask=mask, pairs=bundle.pairs.iloc[:0].copy())


def _run_fold(
    cli: SimpleNamespace, peer: argparse.Namespace, fold: Any, bundle: Any, digest: str
) -> None:
    from kite_drp.v2.contracts import sha256_file
    from kite_drp.v2.teachers import atomic_output, write_summary

    if not peer.resume:
        raise ValueError("Peer training requires --resume")
    name = fold.fold_name
    train = _train_only(bundle, fold.train_idx)
    cache = cli.load_oof_fold_cache(
        peer.oof_dir / f"{name}.npz", fold, train, expected_sha256=digest
    )
    for variant in VARIANTS:
        path, marker = _paths(peer.out_dir, variant, name)
        if marker.exists():
            load_peer_reference(
                peer.out_dir,
                variant,
                name,
                test_idx=fold.test_idx,
                drug_ids=train.drug_ids,
                oof_sha256=digest,
            )
            print(f"[peer] {variant}/{name} verified and reused", flush=True)
            continue
        panel = None
        if variant == "S1_128_Lite":
            result = cli.select_attribution_panels_for_fold(
                fold=fold,
                cache=cache,
                bundle=train,
                k_values=(128,),
                ridge_lambda_factor=peer.attribution_lambda_factor,
                n_subsamples=peer.attribution_subsamples,
                seed=peer.seed,
                max_abs_corr=peer.max_gene_corr,
                diversity=False,
                hvg_pool_multiplier=peer.hvg_pool_multiplier,
                min_hvg_pool=peer.min_hvg_pool,
            )
            panel = np.asarray(result["panels"]["128"]["indices"], dtype=np.int64)
            if panel.size != 128 or np.unique(panel).size != 128:
                raise ValueError("Invalid peer hybrid panel")
        spec = cli.get_variant(variant)
        blocks = cli.prepare_blocks_for_variant(train, fold.train_idx, spec, panel)
        fit = cli.train_and_evaluate_fold(
            fold=fold,
            cache=cache,
            bundle=train,
            variant=spec,
            blocks=blocks,
            train_config=cli._train_config(peer),
            loss_config=cli._loss_config(peer),
            control="none",
            cal_fraction=peer.cal_fraction,
            evaluate_views=False,
            cal_from_val=False,
        )
        fitted, calibrated = set(fit["fit_idx"]), set(fit["cal_idx"])
        if fitted & calibrated or fitted | calibrated != set(fold.train_idx):
            raise ValueError("Peer internal partitions do not cover the training fold")
        mu = np.asarray(fit["predictions"]["test"]["mu"], np.float32)
        ids = np.asarray(train.drug_ids, str)
        _validate(fold.test_idx, ids, mu)
        with atomic_output(path) as stream:
            np.savez_compressed(stream, test_idx=fold.test_idx, test_mu=mu, drug_ids=ids)
        write_summary(
            marker,
            {
                "contract": _contract(variant, name, digest),
                "sha256": sha256_file(path),
                "device": fit["result"].device,
                "best_epoch": int(fit["best_epoch"]),
                "n_fit": len(fit["fit_idx"]),
                "n_cal": len(fit["cal_idx"]),
                "panel_indices": [] if panel is None else panel.tolist(),
            },
        )
        print(f"[peer] {variant}/{name} persisted", flush=True)


def _legacy(snapshot: Path) -> SimpleNamespace:
    # Check the snapshot again in the isolated process before importing a module.
    for item in snapshot.rglob("*"):
        if item.is_symlink() or (
            item.is_file() and item.relative_to(snapshot).as_posix() not in _FILES
        ):
            raise ValueError("Unexpected file in peer snapshot")
    _check_snapshot({name: (snapshot / name).read_bytes() for name in _FILES})
    sys.path.insert(0, str(snapshot / "src"))
    cli = SimpleNamespace(**runpy.run_path(str(snapshot / _ENTRY)))
    for name, module in sys.modules.items():
        if (name == "kite_drp" or name.startswith("kite_drp.")) and not Path(
            module.__file__
        ).resolve().is_relative_to(snapshot):
            raise RuntimeError(f"Mixed student source trees: {name}")
    return cli


def _verify_runtime(device: str) -> None:
    """Probe dependencies inside the same isolated interpreter used for fitting."""
    import pyarrow.parquet
    import torch

    from kite_drp.v2.teachers import resolve_device

    selected = resolve_device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported peer device: {selected}")
    if selected.type == "cuda" and (
        not torch.cuda.is_available() or (selected.index or 0) >= torch.cuda.device_count()
    ):
        raise RuntimeError(f"Requested peer device is not available: {selected}")
    print(
        f"[peer] isolated Python {sys.version.split()[0]}, torch {torch.__version__}, "
        f"pyarrow {pyarrow.__version__}, device {selected}, commit {PEER_COMMIT}",
        flush=True,
    )


def _verify_folds(cli: SimpleNamespace, peer, bundle, folds, hashes: dict[str, str]) -> None:
    """Validate real axes and any completed reproductions. No optimizer or selector runs."""
    rows = np.concatenate([f.test_idx for f in folds])
    if not np.array_equal(np.sort(rows), np.arange(len(bundle.cell_ids))):
        raise ValueError("Peer split does not cover every test cell exactly once")
    for fold in folds:
        name = fold.fold_name
        cli.load_oof_fold_cache(
            peer.oof_dir / f"{name}.npz",
            fold,
            _train_only(bundle, fold.train_idx),
            expected_sha256=hashes[name],
        )
        for variant in VARIANTS:
            _, marker = _paths(peer.out_dir, variant, name)
            if marker.exists():
                load_peer_reference(
                    peer.out_dir,
                    variant,
                    name,
                    test_idx=fold.test_idx,
                    drug_ids=bundle.drug_ids,
                    oof_sha256=hashes[name],
                )


def _worker(args: argparse.Namespace) -> None:
    snapshot = Path.cwd()
    # A Colab launcher can invoke this file without installing the project.
    if sys.version_info < (3, 12):  # noqa: UP036
        raise RuntimeError("Peer reproduction requires Python 3.12 or newer")
    cli = _legacy(snapshot)
    _verify_runtime(args.device)
    hashes = _verify_assets(args, snapshot)
    print("[peer] verified pinned source, locked inputs and 24 Stage 3 SHA-256 values", flush=True)
    peer = cli._parse_args(
        [
            "--stage",
            "train",
            "--resume",
            "--protocols",
            "lco",
            "--seeds",
            "0",
            "--variants",
            *VARIANTS,
            "--k-values",
            "128",
            "--selector-method",
            "hybrid",
            "--device",
            args.device,
            "--processed-dir",
            str(args.data_dir),
            "--v2-data-dir",
            str(snapshot / _META),
            "--splits-dir",
            str(snapshot / _META),
            "--oof-dir",
            str(args.oof_dir),
            "--out-dir",
            str(args.out_dir),
        ]
    )
    assets = cli.load_stage3_assets(peer.processed_dir, peer.v2_data_dir, peer.v2_data_dir)
    folds = cli._select_folds(peer, assets.bundle)
    if tuple(f.fold_name for f in folds) != FOLDS:
        raise ValueError("Expected exactly the five locked p1_lco_s0 folds")
    if args.verify_only:
        _verify_folds(cli, peer, assets.bundle, folds, hashes)
        print("[peer] preflight passed for all five folds. No training requested.", flush=True)
        return
    for fold in folds:
        _run_fold(cli, peer, fold, assets.bundle, hashes[fold.fold_name])


def _worker_env() -> dict[str, str]:
    # The legacy process needs the runtime libraries, never Git or Drive tokens.
    keep = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "CUDA_VISIBLE_DEVICES",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUBLAS_WORKSPACE_CONFIG",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    }
    return {key: val for key, val in os.environ.items() if key.upper() in keep}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--verify-only", action="store_true", help="Verify isolated inputs without training"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    flags = ("data-dir", "v2-data-dir", "oof-dir", "out-dir")
    for flag in flags:
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    _check_paths(args)
    if args.worker:
        if not sys.flags.isolated or not sys.dont_write_bytecode:
            raise RuntimeError("Peer worker requires isolated Python (-I -B)")
        _worker(args)
        return
    if _input_path(args.oof_dir / "oof").is_dir():
        args.oof_dir = args.oof_dir / "oof"
    with tempfile.TemporaryDirectory(prefix="kite-peer-") as tmp:
        _materialize(Path(tmp))
        cmd = [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--worker",
            "--resume",
            "--device",
            args.device,
        ]
        if args.verify_only:
            cmd.append("--verify-only")
        for flag in flags:
            cmd.extend([f"--{flag}", str(getattr(args, flag.replace("-", "_")).resolve())])
        subprocess.run(cmd, check=True, env=_worker_env(), cwd=tmp)


if __name__ == "__main__":
    main()
