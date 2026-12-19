"""Run the locked Stage 4 experiment in a dedicated Colab runtime or Linux checkout.

Colab: python colab_stage4_bootstrap.py --resume
Linux: add --project /private/KITE-DRP-v2 --repo /path/to/pinned/checkout
Training inputs are read only. Only the dedicated stage4_cache folder is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ORIGIN = "https://github.com/TonyWu1201/KITE-DRP.git"
TRAINING_COMMIT = "9fba74fc79e67c188a83bb63d929d0ad51097e33"
STAGES = ("verify", "m0-cpu", "m0-s0", "m2", "m3", "all", "export")
CUDA_STAGES = {"m0-s0", "m2", "m3", "all"}
DATA = (
    "teacher_inputs.npz",
    "teacher_pairs.parquet",
    "drug_features.npz",
    "student_inputs/mut_burden.parquet",
    "student_inputs/panel_mutations_A.npz",
)
PACKAGES = (
    "numpy>=1.26",
    "pandas>=2.2",
    "scipy>=1.13",
    "scikit-learn>=1.5",
    "pyarrow>=17",
    "joblib>=1.3",
    "threadpoolctl>=3.2",
    "lightgbm>=4.5",
    "onnx>=1.23",
    "onnxruntime>=1.32",
)


def _command(args, *, cwd=None, env=None, capture=False, check=True, error_tail=None):
    argv = [str(x) for x in args]
    if error_tail is not None:
        # M2 runs for hours. Forward its stderr live and retain only the last nonempty line.
        with subprocess.Popen(
            argv, cwd=cwd, env=env, text=True, stderr=subprocess.PIPE, errors="replace"
        ) as process:
            try:
                for line in process.stderr:
                    sys.stderr.write(line)
                    if line.strip():
                        error_tail[:] = [line.strip()]
                return process.wait()
            except BaseException:
                process.kill()
                raise
    result = subprocess.run(
        argv,
        cwd=cwd,
        env=env,
        text=True,
        check=check,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.strip() if capture else result.returncode


def _now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _record(path: Path, fields: dict, start: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields.update(updated_at_utc=_now(), elapsed_s=round(time.monotonic() - start, 2))
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, prefix=".stage4-"
    ) as stream:
        temp = Path(stream.name)
        json.dump(fields, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _setup_colab():
    if sys.version_info < (3, 12):  # noqa: UP036 - standalone Colab launcher
        raise RuntimeError("Stage 4 requires a Python 3.12+ runtime")
    if not shutil.which("git-lfs"):
        _command(["apt-get", "-qq", "update"])
        _command(["apt-get", "-qq", "install", "-y", "git-lfs"])
    # Keep the runtime's CUDA-enabled PyTorch. Resolve wheels only for missing dependencies.
    _command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-q",
            "--only-binary=:all:",
            *PACKAGES,
        ]
    )


def _checkout(parent: Path, existing: Path | None, data_dir: Path | None = None) -> Path:
    """Use a clean, pin-checked tree. Never switch branches in an existing checkout."""
    if not re.fullmatch(r"[0-9a-f]{40}", TRAINING_COMMIT):
        raise ValueError("Missing training release ID")
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    repo = (existing or parent / "KITE-DRP").resolve()

    def git(*args, capture=False):
        return _command(["git", "-C", repo, *args], env=env, capture=capture)

    if not existing:
        repo.mkdir()
        git("init", "-q")
        git("remote", "add", "origin", ORIGIN)
        git("lfs", "install", "--local", "--skip-smudge")
        git("fetch", "--quiet", "--depth=1", "--no-tags", "origin", TRAINING_COMMIT)
        git("checkout", "-q", "--detach", "FETCH_HEAD")
    if git("rev-parse", "HEAD", capture=True) != TRAINING_COMMIT:
        raise ValueError("The training checkout differs from the pinned commit")
    if existing:
        if git(
            "status",
            "--porcelain",
            "--",
            "src",
            "scripts/v2",
            "configs/v2",
            "experiments/v2/stage3",
            capture=True,
        ):
            raise ValueError("Use a clean pinned checkout for the implementation and manifests")
    elif data_dir is None:
        includes = ",".join("data/processed/" + x for x in DATA)
        git("lfs", "pull", "--include=" + includes, "--exclude=", "origin")
    for item in DATA:
        path = (data_dir or repo / "data/processed") / item
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError("Git LFS input missing: " + item)
    return repo


def _paths(args, repo: Path, project: Path):
    stage3 = project / "stage3_cache"
    out = (args.out_dir or project / "stage4_cache").resolve()
    common = {
        "--out-dir": out,
        "--data-dir": (args.data_dir or repo / "data/processed").resolve(),
        "--v2-data-dir": (args.v2_data_dir or project / "data_v2").resolve(),
        "--oof-dir": (args.oof_dir or stage3 / "teachers/oof").resolve(),
    }
    fm = (args.fm_dir or stage3 / "fm").resolve()
    for source in [fm, *(v for k, v in common.items() if k != "--out-dir")]:
        if source.is_relative_to(out) or out.is_relative_to(source):
            raise ValueError("Overlapping output and input paths")
    return out, [x for pair in common.items() for x in pair], fm


def _receipt_hash(record: dict | list) -> str:
    """Mirror the locked runner's JSON digest in this standalone launcher."""
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _d1_budget_stop(out: Path, error_tail: list[str]) -> bool:
    """Recognize only this invocation's budget exception and sealed D1 evidence."""
    tiers = ("S0_Lite", "S1_128_Lite")
    failed = next(
        (
            t
            for t in tiers
            if error_tail == [f"ValueError: D1 model outside deployment limits: {t}"]
        ),
        None,
    )
    if failed is None or any(
        (out / name).exists()
        for name in ("d1_gate.json", "m2_gate.json", "m3_complete.json", "results/m2", "results/m3")
    ):
        return False
    try:
        protocol = json.loads((out / "protocol.json").read_bytes())
        if protocol["code"] != TRAINING_COMMIT:
            return False
        found = False
        for i in range(5):
            fold = f"p1_lco_s0_f{i}"
            path = out / "results/d1" / f"{fold}.json"
            if not path.is_file():
                continue
            if found:
                return False  # The locked runner cannot evaluate another fold after this stop.
            row = json.loads(path.read_bytes())
            if (
                row.pop("record_sha256", None) != _receipt_hash(row)
                or row["code"] != TRAINING_COMMIT
                or row["fold"] != fold
                or row["choices"] != {}
                or row["artifacts"] != {}
                or set(row["entries"]) != {"D1/" + t for t in tiers}
            ):
                return False
            contracts = {}
            for tier in tiers:
                label = "D1/" + tier
                entry = row["entries"][label]
                spec = protocol["protocol"]["diagnostics"][label]
                selector = "hvg" if tier == "S1_128_Lite" else "attr"
                slug = f"{tier}-{selector}-distill-{_receipt_hash(spec)[:14]}"
                if entry["spec"] != spec or entry["slug"] != slug:
                    return False
                raw = (out / "runs" / fold / slug / "metrics.json").read_bytes()
                meta = json.loads(raw)
                ok = entry["metrics"]["budget_passed"]
                if (
                    hashlib.sha256(raw).hexdigest() != entry["record_sha256"]
                    or meta.pop("record_sha256", None) != _receipt_hash(meta)
                    or meta["code"] != TRAINING_COMMIT
                    or meta["fold"] != fold
                    or meta["slug"] != slug
                    or meta["spec"] != spec
                    or not isinstance(ok, bool)
                    or meta["deployment"]["budget_passed"] is not ok
                    or meta["teacher_sha256"] != entry["teacher_sha256"]
                    or meta["artifacts"]["student.pred.npz"] != entry["pred_sha256"]
                    or meta["artifacts"][meta["checkpoint"]] != entry["student_sha256"]
                ):
                    return False
                contracts[label] = meta["contract"]
                if not ok and not found:
                    if tier != failed:
                        return False
                    found = True
            if row["contract"] != _receipt_hash(["d1", {}, contracts]):
                return False
        return found
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _run_stages(args, repo, project, start, fields, *, colab):
    out, paths, fm = _paths(args, repo, project)
    record = out / "runtime.json"
    env = {
        **os.environ,
        "PYTHONPATH": str(repo / "src"),
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
    }

    def script(name, *extra, check=True, error_tail=None):
        print(
            "[Stage 4]", name, *[str(x) for x in extra if str(x) in STAGES], "--resume", flush=True
        )
        return _command(
            [sys.executable, "-m", "scripts.v2." + name, "--resume", *paths, *extra],
            cwd=repo,
            env=env,
            check=check,
            error_tail=error_tail,
        )

    device = "cpu" if args.stage not in CUDA_STAGES else args.device
    flags = ["--device", device]
    training = ["--fm-dir", fm, *flags]
    if args.stage != "export":
        script("run_stage4_students", "--stage", "verify", *training)
        if args.stage in {"verify", "m0-s0", "m2", "all"}:
            script("reproduce_stage4_peer", "--verify-only", *flags)
    if args.stage == "verify":
        return 0, None
    code = 0
    if args.stage != "export":
        stages = ("m2", "m3") if args.stage == "all" else (args.stage,)
        fields["status"] = "running"
        try:
            for step in stages:
                fields["active_stage"] = step
                _record(record, fields, start)
                error_tail = [] if step == "m2" else None
                code = script(
                    "run_stage4_students",
                    "--stage",
                    step,
                    *training,
                    check=False,
                    error_tail=error_tail,
                )
                if code == 4 and step == "m2":
                    fields["status"] = "stopped_at_gate"
                    print("[STOP] M2 rejected production. Exporting diagnostic evidence only.")
                    break
                if code != 0:
                    if step == "m2" and _d1_budget_stop(out, error_tail):
                        fields["status"] = "stopped_at_d1_budget"
                        print(
                            "[STOP] D1 exceeded its deployment budget. Exporting partial evidence."
                        )
                        break
                    raise RuntimeError(f"{step} exited {code}. Resume with the same notebook.")
                if step == "m2":
                    gate = json.loads((out / "m2_gate.json").read_text(encoding="utf-8"))
                    if gate.get("passed") is not True:
                        raise RuntimeError("M2 pass receipt absent. M3 is locked.")
            else:
                fields["status"] = "training_complete"
        except BaseException:
            fields["status"] = "interrupted"
            fields["exit_code"] = code or 1
            _record(record, fields, start)
            raise
        # A request in this process is distinct from independent release confirmation.
        fields.update(exit_code=code, release_requested=colab)
        _record(record, fields, start)
        _record(out / "runtime_history" / f"{time.time_ns()}.json", fields, start)
    if args.stage in {"m0-cpu", "m0-s0"}:
        print("[M0] Artifacts are in", out)
        return code, None

    script("export_stage4")
    archive = out / "exports/stage4_evidence.zip"
    expected = archive.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0]
    with archive.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != expected:
        raise ValueError("Packaged evidence did not match its Drive SHA-256 receipt")
    print(f"[Drive] {archive}\nSHA-256 {sha}", flush=True)
    return code, archive


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=STAGES)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--project", type=Path, help="Linux only. Private KITE-DRP-v2 directory")
    parser.add_argument("--repo", type=Path, help="Linux only. Clean pinned checkout")
    for arg in ("data-dir", "v2-data-dir", "oof-dir", "out-dir", "fm-dir"):
        parser.add_argument("--" + arg, type=Path)
    return parser.parse_args(argv)


def _hardware(args, colab: bool):
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if args.stage in CUDA_STAGES:
        if colab and (args.device == "cpu" or not re.search(r"\b(L4|T4)\b", gpu or "")):
            raise RuntimeError("Select an L4 (preferred) or T4 GPU in this dedicated notebook")
        if args.device == "cuda" and not gpu:
            raise RuntimeError("CUDA unavailable")
    return {"gpu": gpu, "torch": str(torch.__version__), "python": sys.version.split()[0]}


def _colab_services():
    try:
        from google.colab import drive, files, runtime
    except ImportError:
        return None
    return drive, files, runtime


def main(argv=None):
    services = _colab_services()
    colab = services is not None
    start = time.monotonic()
    try:
        args = _parse(argv)
        fields = {
            "started_at_utc": _now(),
            "commit": TRAINING_COMMIT,
            "stage": args.stage,
            "release_requested": False,
            **_hardware(args, colab),
        }
        if services:
            if any(
                (
                    args.project,
                    args.repo,
                    args.data_dir,
                    args.v2_data_dir,
                    args.out_dir,
                    args.oof_dir,
                    args.fm_dir,
                )
            ):
                raise ValueError("The Colab workflow only uses the dedicated Drive paths")
            drive, files, _ = services
            print("[Stage 4]", fields["gpu"] or "CPU", "commit", TRAINING_COMMIT, flush=True)
            drive.mount("/content/drive")
            project = Path("/content/drive/MyDrive/KITE-DRP-v2")
        else:
            if args.project is None:
                raise ValueError("--project is required outside Colab")
            project = args.project.resolve()
        if not project.is_dir():
            raise FileNotFoundError(project)
        if services:
            _setup_colab()
        _command(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import torch, numpy, pandas, scipy, sklearn, pyarrow, lightgbm, onnx, "
                "onnxruntime, onnxruntime.quantization, joblib, threadpoolctl",
            ]
        )
        if args.stage in CUDA_STAGES:
            free = shutil.disk_usage(project).free / 1e9
            print(
                f"[storage] Filesystem reports {free:.1f} GB free. "
                "Allow 30 GB or more for all checkpoints. Drive quota may differ.",
                flush=True,
            )
        with tempfile.TemporaryDirectory(prefix="kite-s4-") as temp:
            repo = _checkout(Path(temp), args.repo, args.data_dir)
            code, archive = _run_stages(args, repo, project, start, fields, colab=colab)
            if services and archive:
                files.download(str(archive.with_suffix(".zip.sha256")))
                files.download(str(archive))
            return code
    finally:
        if services:
            print("[Colab] Requesting release of this runtime now.", flush=True)
            services[2].unassign()


if __name__ == "__main__":
    raise SystemExit(main())
