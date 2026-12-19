"""Stage 3 M1 acceptance tests. All model execution is local and CPU-only."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from kite_drp.v2.contracts import sha256_file, sha256_strings
from kite_drp.v2.teachers import atomic_output, data_bridge
from kite_drp.v2.teachers.bulk_rna_fm import (
    COHORTS,
    UNLABELED,
    BulkRNAMaskedAutoencoder,
    export_all_cohort_embeddings,
    infer_bulk_rna_embeddings,
    sample_robust_standardize,
    train_bulk_rna_fm,
)
from kite_drp.v2.teachers.data_bridge import (
    Stage3Assets,
    filter_cross_screen_for_train_groups,
    load_all_stage3_folds,
    load_stage3_assets,
)
from kite_drp.v2.teachers.drug_fm import MODEL_CANDIDATES, extract_drug_fm_embeddings

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"
LOCKS = ROOT / "configs/v2/stage2_meta"
MIRRORS = ROOT / "configs/v2/stage3_meta"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads() -> Iterator[None]:
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.fixture(scope="module")
def assets() -> Stage3Assets:
    return load_stage3_assets(PROCESSED, MIRRORS, LOCKS, require_augment=True, frozen_mirrors=True)


def test_real_folds_and_augment(assets: Stage3Assets) -> None:
    b = assets.bundle
    folds = load_all_stage3_folds(SPLITS, b)
    assert Counter((f.protocol, f.seed) for f in folds) == {
        ("p1_lco", 0): 5,
        ("p1_lco", 1): 5,
        ("p1_lco", 2): 5,
        ("p4_lto", 0): 9,
    }
    assert len({fold.fold_name for fold in folds}) == 24
    assert len(b.cell_ids) == 715 and len(b.drug_ids) == 286
    mapping = json.loads((MIRRORS / "gdsc2_canonical_groups.json").read_text(encoding="utf-8"))
    assert set(mapping) == set(b.cell_ids)
    groups = np.asarray([mapping[cell] for cell in b.cell_ids])
    assert sha256_strings(groups) == assets.holdout_lock["gdsc2_source_groups_hash"]
    # Check the original partition independently of the bridge's canonical names.
    pairs = b.pairs[["cell_line_uid", "source_group"]].drop_duplicates()
    assert not pairs.isna().any().any() and pairs["cell_line_uid"].is_unique
    raw = pairs.set_index("cell_line_uid").loc[b.cell_ids, "source_group"].tolist()
    assert len(set(raw)) == len(set(groups)) == len(set(zip(raw, groups, strict=True))) == 715
    np.testing.assert_array_equal(groups, assets.canonical_source_groups)
    assert not set(groups).intersection(assets.holdout_lock["holdout_source_groups"])
    for f in folds:
        tr, va, te = (set(groups[i]) for i in (f.train_idx, f.val_idx, f.test_idx))
        assert tr and va and te and not (tr & va or tr & te or va & te)
        assert len(tr | va | te) == (715 if f.protocol == "p1_lco" else 509)
        assert f.split_sha256 == sha256_file(SPLITS / f"{f.protocol}_s{f.seed}.json")
    for frame in (assets.ctrp_augment, assets.prism_augment):
        assert frame is not None
        (cells, drugs, y), audit = filter_cross_screen_for_train_groups(
            frame,
            groups[folds[0].train_idx],
            assets.holdout_lock,
            {c: i for i, c in enumerate(b.cell_ids)},
            {d: i for i, d in enumerate(b.drug_ids)},
        )
        assert 0 < len(y) == len(drugs) == len(cells) == audit["kept"]
        assert np.isfinite(y).all() and np.isin(cells, folds[0].train_idx).all()
    for row, indices in zip(b.drug_targets, assets.drug_target_gene_indices, strict=True):
        np.testing.assert_array_equal(np.flatnonzero(row), indices)


def test_fold_leakage(assets: Stage3Assets) -> None:
    b = replace(assets.bundle, cell_source_groups=["same"] * 715)
    with pytest.raises(ValueError, match="Leakage"):
        load_all_stage3_folds(SPLITS, b)


def test_cross_screen_filter() -> None:
    df = pd.DataFrame(
        {
            "window_valid": [True, False, True, True, True, True, True],
            "common_window_1_minus_auc": [0.25, 1, np.nan, np.inf, 0, 0, 0],
            "canonical_source_group": ["tr"] * 6 + ["val"],
            "cell_line_uid": list("aaaabaa"),
            "compound_uid": list("ddddded"),
        }
    )
    lock = {"holdout_source_groups": ["held"], "holdout_cell_ids": ["ext"]}
    (cells, drugs, y), audit = filter_cross_screen_for_train_groups(
        df, {"tr"}, lock, {"a": 2}, {"d": 7}
    )
    assert cells.tolist() == [2] and drugs.tolist() == [7] and y.tolist() == [0.25]
    assert list(audit.values()) == [7, 6, 4, 3, 2, 1]
    with pytest.raises(ValueError, match="holdout"):
        filter_cross_screen_for_train_groups(pd.DataFrame(), {"held"}, lock, {}, {})
    with pytest.raises(ValueError, match="holdout"):
        filter_cross_screen_for_train_groups(
            df.assign(cell_line_uid="ext"), {"tr"}, lock, {"ext": 0}, {"d": 1}
        )


def test_bridge_local_fallback_and_lock(
    assets: Stage3Assets,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = assets.bundle
    monkeypatch.setattr(data_bridge, "load_v2_bundle", lambda root: b)
    np.savez(
        tmp_path / "crispr_chronos.npz",
        cell_ids=b.cell_ids[::-1],
        crispr_scores=np.arange(715)[:, None],
        observed_mask=np.arange(715) == 0,
        gene_names=["g"],
    )
    joined = load_stage3_assets(PROCESSED, tmp_path, LOCKS, require_crispr=True)
    assert joined.crispr_scores[-1, 0] == 0 and joined.crispr_mask[-1]
    monkeypatch.setattr(data_bridge, "_META_ROOTS", ())
    with pytest.raises(FileNotFoundError, match="external_holdout"):
        load_stage3_assets(PROCESSED, tmp_path, tmp_path)
    pd.DataFrame(
        {
            "cell_line_uid": [assets.holdout_lock["holdout_cell_ids"][0]],
            "canonical_source_group": ["unexpected"],
        }
    ).to_parquet(tmp_path / "prism_train_augment.parquet")
    with pytest.raises(ValueError, match="holdout"):
        load_stage3_assets(PROCESSED, tmp_path, LOCKS)


@pytest.fixture
def drugs(tmp_path: Path) -> Path:
    path = tmp_path / "drug_features.npz"
    np.savez(
        path,
        compound_uid=list("abcd"),
        smiles=["CC", "CO", "N", ""],
        has_smiles=[True, True, True, False],
        morgan=np.eye(4),
        targets=[[0, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]],
        target_genes=list("XYZ"),
    )
    return path


def test_drug_mock_and_fallback(
    drugs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def encode(smiles: list[str]) -> np.ndarray:
        assert smiles == ["CC", "CO", "N"]
        return np.tile([3, 4], (3, 1))

    path = tmp_path / "drug_fm_embeddings.npz"
    summary = extract_drug_fm_embeddings(drugs, tmp_path, encoder_fn=encode, device="cpu")
    assert summary["backend"] == "encoder_fn"
    with np.load(path) as data:
        np.testing.assert_allclose(data["chemberta_norm"][0], [0.6, 0.8])
        assert data["target_gene_indptr"].tolist() == [0, 1, 3, 4, 4]
        assert data["target_gene_indices"].tolist() == [1, 0, 1, 2]
        np.testing.assert_allclose(data["dti_svd"].mean(0), 0, atol=1e-6)
        np.testing.assert_allclose(
            data["drug_fused"],
            np.column_stack(
                [
                    data["chemberta_norm"],
                    0.5 * data["morgan_norm"],
                    0.5 * data["dti_svd"],
                ]
            ),
        )
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="ChemBERTa"):
        extract_drug_fm_embeddings(drugs, tmp_path, device="cpu", allow_fallback=False)
    assert summary["sha256"] == sha256_file(path)
    outputs = []
    for _ in range(2):
        info = extract_drug_fm_embeddings(drugs, tmp_path, device="cpu")
        assert info == json.loads((tmp_path / "drug_fm_summary.json").read_text())
        assert info["backend"] == "smiles_ngram_svd" and info["fallback_reason"]
        assert info["sha256"] == sha256_file(path)
        with np.load(path) as data:
            assert data["drug_fused"].shape == (4, 128 + 4 + 64)
            assert np.isfinite(data["drug_fused"]).all()
            np.testing.assert_allclose(
                np.linalg.norm(data["chemberta_norm"], axis=1), [1, 1, 1, 0], atol=1e-6
            )
            outputs.append(data["drug_fused"])
    np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("pointers", [False, True])
def test_cloud_mirrors(
    assets: Stage3Assets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pointers: bool
) -> None:
    original = replace(assets.bundle, cell_source_groups=["raw"] * len(assets.bundle.cell_ids))
    monkeypatch.setattr(data_bridge, "load_v2_bundle", lambda root: original)
    if pointers:
        for name in ("gdsc2_master", "ctrpv2_train_augment", "prism_train_augment"):
            (tmp_path / f"{name}.parquet").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
            )
    cloud = load_stage3_assets(PROCESSED, tmp_path, tmp_path, require_augment=True)
    assert cloud.canonical_source_groups == assets.canonical_source_groups
    assert cloud.holdout_lock == assets.holdout_lock
    for mirror, filename in (
        (cloud.ctrp_augment, "ctrpv2_train_augment.csv.gz"),
        (cloud.prism_augment, "prism_train_augment.csv.gz"),
    ):
        local = pd.read_csv(MIRRORS / filename)
        assert mirror["window_valid"].dtype == bool
        pd.testing.assert_frame_equal(
            mirror, local[mirror.columns].reset_index(drop=True), check_dtype=False, atol=1e-6
        )
    sample = cloud.prism_augment.iloc[:5].copy()
    sample["window_valid"] = ["False", "0", "true", "1", "unknown"]
    sample.to_csv(tmp_path / "prism_train_augment.csv.gz", index=False)
    preferred = load_stage3_assets(PROCESSED, tmp_path, tmp_path)
    assert preferred.prism_augment["window_valid"].tolist() == [False, False, True, True, False]


def test_parquet_group_mapping_is_ordered_and_unambiguous(tmp_path: Path) -> None:
    master = tmp_path / "gdsc2_master.parquet"
    bundle = SimpleNamespace(cell_ids=["b", "a"])
    rows = pd.DataFrame({"cell_line_uid": ["a", "b"], "canonical_source_group": ["x", "y"]})
    rows.to_parquet(master)
    assert data_bridge._canonical_groups(master, bundle) == ["y", "x"]
    rows.loc[2] = ["a", "z"]
    rows.to_parquet(master)
    with pytest.raises(ValueError, match="ambiguous"):
        data_bridge._canonical_groups(master, bundle)


@pytest.mark.parametrize("offline", [False, True])
def test_hf_candidate_order_and_masked_pooling(
    offline: bool,
    drugs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def tokenizer(name: str, *, local_files_only: bool) -> object:
        assert local_files_only is offline
        calls.append(name)
        if name == MODEL_CANDIDATES[0]:
            raise OSError
        return lambda rows, **kwargs: {"attention_mask": torch.tensor([[1, 1, 0]] * len(rows))}

    def load_model(name: str, *, local_files_only: bool) -> torch.nn.Module:
        assert local_files_only is offline
        return Model()

    class Model(torch.nn.Module):
        def forward(self, attention_mask: torch.Tensor) -> SimpleNamespace:
            assert not self.training and not torch.is_grad_enabled()
            hidden = torch.tensor([[[6, 0], [0, 8], [100, 0]]]).repeat(len(attention_mask), 1, 1)
            return SimpleNamespace(last_hidden_state=hidden)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
            AutoModel=SimpleNamespace(from_pretrained=load_model),
        ),
    )
    options = {"local_files_only": True} if offline else {}
    info = extract_drug_fm_embeddings(drugs, tmp_path, device="cpu", batch_size=2, **options)
    assert tuple(calls) == MODEL_CANDIDATES and info["backend"] == calls[1]
    with np.load(tmp_path / "drug_fm_embeddings.npz") as data:
        np.testing.assert_allclose(data["chemberta_norm"][2], [0.6, 0.8])


def test_atomic_failure_preserves_prior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "old.pt"
    path.write_bytes(b"prior")

    def fail(src: Path, dst: Path) -> None:
        assert src.parent == dst.parent and src.read_bytes() == b"new"
        raise OSError("interrupted")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="interrupted"), atomic_output(path) as fh:
        fh.write(b"new")
    assert path.read_bytes() == b"prior" and list(tmp_path.iterdir()) == [path]


def test_impute_nonfinite_per_row() -> None:
    raw = np.array([[1, np.nan, 5, np.inf], [np.nan, -np.inf, np.nan, np.inf], [7, 8, 9, np.nan]])
    with pytest.raises(ValueError, match="Non-finite"):
        sample_robust_standardize(raw)
    filled = np.array([[1, 3, 5, 3], [0, 0, 0, 0], [7, 8, 9, 8]])
    np.testing.assert_allclose(
        sample_robust_standardize(raw, impute_nan=True), sample_robust_standardize(filled)
    )


def test_row_scaling_and_model() -> None:
    x = np.arange(48, dtype=np.float32).reshape(4, 12)
    x[1] = 0
    mask = np.arange(12) < 10
    scaled = sample_robust_standardize(x, mask)
    assert scaled.shape == (4, 10) and np.isfinite(scaled).all() and not scaled[1].any()
    np.testing.assert_allclose(sample_robust_standardize(x[:1] * 3 + 9, mask), scaled[:1])
    model = BulkRNAMaskedAutoencoder(10, n_hallmark=3).eval()
    batch = torch.from_numpy(scaled)
    recon, z, hidden, pred = model(batch, mask_ratio=0)
    assert recon.shape == batch.shape and z.shape == (4, 256)
    assert hidden.dtype == torch.bool and not hidden.any() and pred.shape == (4, 3)
    torch.testing.assert_close(z, model.encode(batch))


def test_unlabeled_only(tmp_path: Path) -> None:
    path = tmp_path / "clinical.npz"
    np.savez(
        path,
        ge=np.ones((2, 2)),
        patient_ids=["a", "b"],
        cancer_types=["A", "A"],
        ge_genes=["x", "y"],
        response=[0, 1],
    )
    with pytest.raises(ValueError, match="unlabeled"):
        train_bulk_rna_fm(path, tmp_path, device="cpu")


def test_training_export_and_resume(
    tmp_path: Path,
    assets: Stage3Assets,
    drugs: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts/v2"))
    import build_stage3_fm_assets as cli

    rng = np.random.default_rng(42)
    genes = [f"g{i}" for i in range(120)]
    ge = rng.normal(size=(80, 3)) @ rng.normal(size=(3, 120)) + np.linspace(-3, 3, 120)
    ge[:, -1] = 7
    ge = ge.astype(np.float16)
    local, drive, out = tmp_path / "v2", tmp_path / "drive", tmp_path / "out"
    local.mkdir()
    (drive / UNLABELED).parent.mkdir(parents=True)
    np.savez(
        drive / UNLABELED,
        patient_ids=[f"p{i}" for i in range(80)],
        cancer_types=["A"] * 40 + ["B"] * 39 + ["rare"],
        ge=ge,
        ge_genes=genes,
    )
    np.savez(
        local / "hallmark_pathways.npz",
        genes=genes,
        pathway_names=["P", "Q"],
        weights=np.eye(2, 120),
    )
    np.savez(tmp_path / "teacher_inputs.npz", ge=ge[:5])
    b = replace(assets.bundle, cell_ids=list("abcde"), ge=ge[:5], ge_genes=genes)
    monkeypatch.setattr(cli, "load_stage3_assets", lambda *args: replace(assets, bundle=b))
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert drugs.parent == tmp_path
    argv = [
        "--processed-dir",
        str(tmp_path),
        "--out-dir",
        str(out),
        "--v2-data-dir",
        str(drive),
        "--device",
        "cpu",
        "--epochs",
        "4",
        "--latent-dim",
        "16",
        "--batch-size",
        "16",
        "--resume",
    ]
    cli.main(argv)
    checkpoint = out / "bulk_rna_fm_encoder.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert state["active_gene_mask"].tolist() == [True] * 119 + [False]
    assert state["config"] == {"in_dim": 119, "latent_dim": 16, "n_hallmark": 2}
    assert len(state["val_idx"]) == 4 and 79 in state["train_idx"]
    assert len(set(state["train_idx"]) | set(state["val_idx"])) == 80
    history = state["history"]
    assert len(history) == 4 and history[-1]["train_mse"] < history[0]["train_mse"]
    assert min(h["val_mse"] for h in history) == history[state["best_epoch"] - 1]["val_mse"]
    expected = infer_bulk_rna_embeddings(checkpoint, ge[:5], device="cpu", batch_size=2)
    assert expected.shape == (5, 16) and np.isfinite(expected).all()
    with pytest.raises(ValueError, match="mask"):
        infer_bulk_rna_embeddings(checkpoint, ge[:, :-1], device="cpu")

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Rebuilt a validated artifact")

    monkeypatch.setattr(cli, "train_bulk_rna_fm", unexpected)
    monkeypatch.setattr(cli, "extract_drug_fm_embeddings", unexpected)
    for rel, key in COHORTS.values():
        path = drive / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ge=ge[4:1:-1], ge_genes=genes, **{key: ["id4", "id3", "id2"]})
    cli.main(argv)
    exported = out / "bulk_rna_cell_embs.npz"
    info = json.loads((out / "bulk_rna_fm_summary.json").read_text())
    assert info["sha256"] == sha256_file(exported)
    assert info["checkpoint_sha256"] == sha256_file(checkpoint)
    with np.load(exported) as data:
        assert data["gdsc2_ids"].tolist() == b.cell_ids
        np.testing.assert_allclose(data["gdsc2_embeddings"], expected, atol=2e-6)
        for name in COHORTS:
            assert data[f"{name}_ids"].tolist() == ["id4", "id3", "id2"]
            np.testing.assert_allclose(data[f"{name}_embeddings"], expected[4:1:-1], atol=2e-6)
    missing = ge[4:1:-1].copy()
    missing[0, 1] = np.nan
    missing[1] = np.inf
    np.savez(
        drive / "external_cell_inputs.npz",
        ge=missing,
        ge_genes=genes,
        cell_ids=["id4", "id3", "id2"],
    )
    cli.main(argv)
    with np.load(exported) as data:
        assert np.isfinite(data["external_embeddings"]).all()
    info = json.loads((out / "bulk_rna_fm_summary.json").read_text())
    exported.write_bytes(b"truncated")
    cli.main(argv)
    assert sha256_file(exported) == info["sha256"]
    monkeypatch.setattr(cli, "export_all_cohort_embeddings", unexpected)
    cli.main(argv)
    assert "Reusing bulk RNA embeddings" in capsys.readouterr().out
    with pytest.raises(ValueError, match="gene order"):
        export_all_cohort_embeddings(
            checkpoint, replace(b, ge_genes=genes[::-1]), out, v2_data_dir=drive, device="cpu"
        )
