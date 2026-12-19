"""CPU-only Stage 3 OOF isolation, persistence and orchestration checks."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from scripts.v2 import run_stage3_teachers as cli
from threadpoolctl import threadpool_limits

from kite_drp.v2.contracts import sha256_file, sha256_strings
from kite_drp.v2.distill.assets import read_teacher
from kite_drp.v2.student_inputs import V2DatasetBundle
from kite_drp.v2.teachers import oof_cache as cache
from kite_drp.v2.teachers import t_fm_priv
from kite_drp.v2.teachers.data_bridge import FoldSplit, Stage3Assets
from kite_drp.v2.teachers.t_fm_priv import NeuralTeacherConfig

N, D, G = 52, 6, 10
DRUG = np.random.default_rng(2).normal(size=(D, 8)).astype(np.float32)
BULK = np.random.default_rng(3).normal(size=(N, 7)).astype(np.float32)
# Paired source groups, non-contiguous and non-sorted train rows.
TRAIN, VAL, TEST = np.split(
    np.random.default_rng(4).permutation(N // 2).repeat(2) * 2 + np.arange(N) % 2,
    [40, 46],
)
FOLD = FoldSplit("p1_lco", 0, 0, TRAIN, VAL, TEST, "p1_lco_s0_f0", "split_hash")
CONFIG = cache.OOFRunConfig(
    neural_config=NeuralTeacherConfig(
        epochs=2, hidden_dim=16, latent_dim=5, interaction_rank=4, batch_size=32
    ),
    gbdt_backend="xgboost",
    gbdt_n_jobs=1,
    device="cpu",
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread() -> Iterator[None]:
    # Load the native OpenMP runtime before threadpoolctl enumerates it.
    import_module("xgboost")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(1):
            yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def assets() -> Stage3Assets:
    rng = np.random.default_rng(17)
    cells = [f"C{i}" for i in range(N)]
    groups = [f"S{i // 2}" for i in range(N)]
    drugs = [f"D{i}" for i in range(D)]
    genes = [f"G{i}" for i in range(G)]
    ge = rng.normal(size=(N, G)).astype(np.float32)
    cnv = rng.normal(size=(N, G)).astype(np.float32)
    y = (0.5 + 0.2 * np.tanh(ge[:, :D] + ge[:, :1])).astype(np.float32)
    y[TRAIN[::4], 0] = np.nan
    targets = np.eye(D, G, dtype=np.float32)
    bundle = V2DatasetBundle(
        cell_ids=cells,
        drug_ids=drugs,
        drug_names=dict(zip(drugs, drugs, strict=True)),
        ge=ge,
        cnv=cnv,
        panel_mu=(ge[:, :3] > 0).astype(np.float32),
        panel_cna=cnv[:, :3],
        mut_burden=ge[:, :1],
        lineage_onehot=np.eye(2, dtype=np.float32)[np.arange(N) % 2],
        lineage_names=["A", "B"],
        cell_lineages=["A", "B"] * (N // 2),
        cell_source_groups=groups,
        ge_genes=genes,
        panel_genes=genes[:3],
        drug_morgan=DRUG,
        drug_targets=targets,
        pairs=pd.DataFrame(),
        y_matrix=y,
        obs_mask=np.isfinite(y),
    )
    screen = pd.DataFrame(
        {
            "window_valid": True,
            "common_window_1_minus_auc": y[:, 1],
            "canonical_source_group": groups,
            "cell_line_uid": cells,
            "compound_uid": drugs[1],
        }
    )
    scores = rng.normal(size=(N, 4)).astype(np.float32)
    scores[::3] = np.nan
    lock = {
        "holdout_source_groups": ["external"],
        "holdout_cell_ids": ["other"],
        "holdout_source_groups_hash": sha256_strings(["external"]),
    }
    return Stage3Assets(
        bundle,
        groups,
        rng.random((3, G), dtype=np.float32),
        ["a", "b", "c"],
        scores,
        np.arange(N) % 3 != 0,
        genes[:4],
        screen,
        screen.copy(),
        lock,
        [""] * D,
        [np.flatnonzero(row) for row in targets],
    )


def _build(
    assets: Stage3Assets,
    out: Path,
    bulk: np.ndarray = BULK,
    config: cache.OOFRunConfig = CONFIG,
    **kwargs: Any,
) -> dict[str, Any]:
    return cache.build_or_load_fold_oof_cache(
        assets, FOLD, DRUG, bulk, "drug", "bulk", out, config=config, **kwargs
    )


def _npz(out: Path) -> Path:
    return out / "oof" / f"{FOLD.fold_name}.npz"


def test_eval_every(assets: Stage3Assets, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="eval_every"):
        NeuralTeacherConfig(eval_every=0)
    score = Mock(return_value=0.2)
    monkeypatch.setattr(t_fm_priv, "_validation_score", score)
    views = cache.build_inner_fold_views(assets, BULK, TRAIN, VAL)
    b = assets.bundle
    for epochs, patience, checks, best in [(2, 5, 1, 2), (7, 5, 3, 3), (12, 3, 2, 3)]:
        score.reset_mock()
        result = t_fm_priv.fit_predict_neural_fm_teacher(
            views,
            DRUG,
            b.y_matrix,
            b.obs_mask,
            TRAIN,
            VAL,
            [TEST],
            config=replace(CONFIG.neural_config, epochs=epochs, patience=patience),
            device="cpu",
        )
        assert score.call_count == checks and result["best_epoch"] == best


def test_procrustes_drug_anchors_only() -> None:
    rng = np.random.default_rng(10)
    ref = rng.normal(size=(25, 9))
    cur = ref @ np.linalg.qr(rng.normal(size=(9, 9)))[0]
    cells = [rng.normal(size=(n, 9)) for n in (18, 3, 4)]
    aligned, updated = cache.align_latent_procrustes(ref, cur, cells)
    np.testing.assert_allclose(aligned, ref, atol=1e-5)
    np.testing.assert_array_equal(aligned, cache.align_latent_procrustes(ref, cur, [])[0])
    for x, z in zip(cells, updated, strict=True):
        np.testing.assert_allclose(x @ cur.T, z @ aligned.T, atol=1e-5)


def test_simplex_uses_only_observed_normalized_errors() -> None:
    y = np.array([[1.0, 0.0], [np.nan, np.nan]])
    a = np.array([[2.0, 0.0], [1e9, np.nan]])
    b = np.array([[1.0, 1.0], [0.0, 0.0]])
    w = cache.fit_simplex_stacking_weights([a, b], y, np.isfinite(y), np.array([2.0, 1.0]), 0.0)
    np.testing.assert_allclose(w, [0.8, 0.2], atol=1e-6)
    with pytest.raises(ValueError, match="observed"):
        cache.fit_simplex_stacking_weights([a], y, np.zeros_like(y, bool), np.ones(2))


def test_elasticnet_fallback_ignores_eval_spread(
    assets: Stage3Assets, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Constant training predictions require a fallback even when held-out
    # predictions have high variance. Force the converse for the other columns.
    views = cache.build_inner_fold_views(assets, BULK, TRAIN, VAL)
    raw = np.zeros((len(TRAIN) + len(VAL), D), dtype=np.float32)
    raw[: len(TRAIN), 1:] = TRAIN[:, None]
    raw[len(TRAIN) :, 0] = VAL
    en = Mock(return_value=(raw, {}))
    monkeypatch.setattr(cache, "fit_predict_per_drug_elasticnet", en)
    monkeypatch.setattr(cache, "fit_predict_per_drug_lgbm", Mock(return_value=(raw, "stub")))
    predictions, _ = cache._tab_predictions(assets, views, TRAIN, VAL, CONFIG, 0)
    en.assert_called_once()
    assert en.call_args.kwargs["ridge_fallback_alpha"] is None
    np.testing.assert_array_equal(en.call_args.args[-1], np.r_[TRAIN, VAL])
    result = predictions["T_Tab_PerDrugElasticNet"]
    assert result[:, 0].std() > 0 and not np.array_equal(result[:, 0], VAL)
    np.testing.assert_array_equal(result[:, 1:], 0)


def test_outer_perturbation_is_bitwise_invariant(
    assets: Stage3Assets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = assets.bundle
    groups = np.asarray(assets.canonical_source_groups)
    elastic = Mock(wraps=cache.fit_predict_per_drug_elasticnet)
    monkeypatch.setattr(cache, "fit_predict_per_drug_elasticnet", elastic)
    neural = Mock(wraps=cache.fit_predict_neural_fm_teacher)
    monkeypatch.setattr(cache, "fit_predict_neural_fm_teacher", neural)
    monkeypatch.setattr(
        cache, "fit_predict_per_drug_lgbm", partial(cache.fit_predict_per_drug_lgbm, n_estimators=6)
    )
    base = _build(assets, tmp_path)
    assert neural.call_count == elastic.call_count == 5 + 10
    excluded = set()
    for i, call in enumerate(neural.call_args_list):
        train, stop, parts = call.args[4:]
        if i < 5:
            held, val, test = parts
            np.testing.assert_array_equal(val, VAL)
            np.testing.assert_array_equal(test, TEST)
        else:
            assert len(parts) == 2
            held = np.concatenate(parts)
            assert not set(groups[parts[0]]) & set(groups[parts[1]])
            excluded.add(frozenset(held))
        assert set(np.r_[train, stop, held]) == set(TRAIN)
        assert not set(groups[train]) & set(groups[stop])
        assert not set(groups[held]) & set(groups[np.r_[train, stop]])
        for screen in ("ctrpv2", "prism"):
            assert set(call.kwargs["cross_screen_data"][screen][0]) == set(train)
    assert len(excluded) == 10
    assert len(base["leakage_audit"]) == 6 and all(base["leakage_audit"].values())
    assert len(base["pillar_test_metrics"]) == 4
    for row in (base["super_test_metrics"], *base["pillar_test_metrics"].values()):
        assert row["centered_ref_source"] == "train_fold"
        assert np.isfinite(row["gaussian_nll"]) and 0 <= row["picp_90"] <= 1

    def perturb(x: np.ndarray) -> np.ndarray:
        changed = x.copy()
        changed[VAL] += 999.0
        changed[TEST] -= 999.0
        return changed

    other = replace(
        b,
        **{
            key: perturb(getattr(b, key))
            for key in (
                "ge",
                "cnv",
                "panel_mu",
                "panel_cna",
                "lineage_onehot",
                "mut_burden",
                "y_matrix",
            )
        },
    )
    assert assets.ctrp_augment is not None and assets.crispr_scores is not None
    screen = assets.ctrp_augment.copy()
    screen["common_window_1_minus_auc"] = perturb(b.y_matrix[:, 1])
    changed = replace(
        assets,
        bundle=other,
        crispr_scores=perturb(assets.crispr_scores),
        ctrp_augment=screen,
        prism_augment=screen,
    )
    altered = _build(changed, tmp_path / "changed", perturb(BULK))
    assert altered["super_test_metrics"]["global_rmse"] > 100
    with np.load(_npz(tmp_path)) as a, np.load(_npz(tmp_path / "changed")) as c:
        for key in (
            "oof_pred_super",
            "oof_std_super",
            "oof_cell_latent",
            "drug_lookup_table",
            "pillar_weights",
            "hallmark_train",
            "crispr_train",
            "crispr_mask_train",
        ):
            assert a[key].tobytes() == c[key].tobytes(), key
        assert not np.array_equal(a["val_pred_super"], c["val_pred_super"])
        for part, idx in (("oof", TRAIN), ("val", VAL), ("test", TEST)):
            assert a[f"{part}_pred_super"].shape == (len(idx), D)
            assert a[f"{part}_cell_latent"].shape == (len(idx), 5)
            assert (a[f"{part}_std_super"] > 0).all()
        np.testing.assert_array_equal(a["oof_coverage"], np.ones(len(TRAIN)))
        np.testing.assert_allclose(
            a["drug_ref_mean"], np.nanmean(b.y_matrix[TRAIN], axis=0, dtype=np.float64), atol=1e-7
        )
        np.testing.assert_allclose(a["hallmark_train"].mean(0), 0, atol=1e-6)
        assert a["crispr_train"].shape == a["crispr_mask_train"].shape == (len(TRAIN), 4)
        assert (a["crispr_train"][~a["crispr_mask_train"]] == 0).all()
        assert a["drug_lookup_table"].shape == (D, 5)
        assert (a["pillar_weights"] >= 0).all() and a["pillar_weights"].sum() == pytest.approx(1)


def test_strict_nested_zero_self_label_delta(
    assets: Stage3Assets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real tabular, neural, simplex and alignment paths, including source siblings."""
    monkeypatch.setattr(
        cache, "fit_predict_per_drug_lgbm", partial(cache.fit_predict_per_drug_lgbm, n_estimators=6)
    )
    assert CONFIG.strict_nested_stacking and CONFIG.save_pillar_oof
    b = assets.bundle
    _build(assets, tmp_path)
    groups = np.asarray(assets.canonical_source_groups)
    file = _npz(tmp_path)
    targets = read_teacher(file, sha256_file(file), assets, FOLD)
    assert targets["profile_mean"].shape == (len(TRAIN), D)
    assert not any(k.startswith(("test_", "val_")) for k in targets)
    with pytest.raises(ValueError, match="Teacher mode"):
        read_teacher(file, sha256_file(file), assets, FOLD, mode="t_fm")
    with np.load(_npz(tmp_path)) as base:
        ids = base["inner_fold_id"]
        assert base["strict_nested_stacking"].item() is True
        assert set(ids) == set(range(5))
        for prefix, rows in (("oof", TRAIN), ("val", VAL), ("test", TEST)):
            assert base[f"{prefix}_pred_pillars"].shape == (4, len(rows), D)
        for i, which in enumerate(("one_pair", "one_cell", "whole_source")):
            k = (i + 2) % 5
            row = TRAIN[np.flatnonzero(ids == k)[0]]
            y = b.y_matrix.copy()
            if which == "one_pair":
                y[row, 1] += 8
            elif which == "one_cell":
                y[row] += 8
            else:
                y[groups == groups[row]] += 8
            changed = replace(assets, bundle=replace(b, y_matrix=y))
            _build(changed, tmp_path / which)
            with np.load(_npz(tmp_path / which)) as other:
                # Positive control: the perturbation reached the outer training labels.
                assert not np.array_equal(base["drug_ref_mean"], other["drug_ref_mean"])
                for name in ("oof_pred_super", "oof_std_super", "oof_cell_latent"):
                    left, right = base[name][ids == k], other[name][ids == k]
                    delta = np.max(np.abs(left - right))
                    assert delta == 0.0 and left.tobytes() == right.tobytes(), (which, name)
                for name in (
                    "nested_pillar_weights",
                    "nested_drug_ref_std",
                    "nested_drug_ref_mean",
                ):
                    np.testing.assert_array_equal(base[name][k], other[name][k])
                np.testing.assert_array_equal(base["drug_lookup_table"], other["drug_lookup_table"])
                np.testing.assert_array_equal(
                    base["oof_pred_pillars"][:, ids == k], other["oof_pred_pillars"][:, ids == k]
                )
    legacy = replace(CONFIG, strict_nested_stacking=False, save_pillar_oof=False)
    with pytest.raises(ValueError, match="contract mismatch"):
        _build(assets, tmp_path, config=legacy)
    _build(assets, tmp_path / "legacy", config=legacy)
    file = _npz(tmp_path / "legacy")
    with pytest.raises(ValueError, match="Strict nested teacher"):
        read_teacher(file, sha256_file(file), assets, FOLD)
    assert read_teacher(file, sha256_file(file), assets, FOLD, strict=False)
    with np.load(_npz(tmp_path / "legacy")) as old:
        assert not old["strict_nested_stacking"] and "oof_pred_pillars" not in old
    with pytest.raises(ValueError, match="at least three"):
        replace(CONFIG, n_inner_folds=2)


def test_split_and_holdout_checks_precede_fitting(assets: Stage3Assets, tmp_path: Path) -> None:
    for key, value in (
        ("holdout_cell_ids", assets.bundle.cell_ids[TRAIN[0]]),
        ("holdout_source_groups", assets.canonical_source_groups[TRAIN[0]]),
    ):
        with pytest.raises(ValueError, match="external_holdout"):
            _build(replace(assets, holdout_lock={**assets.holdout_lock, key: [value]}), tmp_path)
    groups = assets.canonical_source_groups.copy()
    groups[VAL[0]] = groups[TEST[0]]
    with pytest.raises(ValueError, match="Leakage"):
        _build(replace(assets, canonical_source_groups=groups), tmp_path)
    with pytest.raises(ValueError, match="Leakage"):
        cache.build_or_load_fold_oof_cache(
            assets, replace(FOLD, val_idx=TRAIN[:5]), DRUG, BULK, "drug", "bulk", tmp_path
        )
    assert not list(tmp_path.iterdir())


def _predictions() -> tuple[cache.Arrays, cache.Arrays, list[int]]:
    values = np.full((N, D), 0.5, dtype=np.float32)
    pillars = {"T_Tab_MultiViewRidge": values - 0.1, "T_Neural_t_priv_full": values + 0.1}
    extra = {
        "neural_var": np.full_like(values, 0.04),
        "oof_coverage": np.ones(len(TRAIN), dtype=int),
        "cell_latent": BULK,
        "drug_lookup_table": DRUG[:, :7],
    }
    return pillars, extra, [1] * 5


def test_uncertainty_and_negative_audits(assets: Stage3Assets) -> None:
    pillars, extra, _ = _predictions()
    payload = cache._assemble_payload(assets, FOLD, pillars, extra)
    a, b = payload["pillar_weights"]
    for part in ("oof", "val", "test"):
        np.testing.assert_allclose(payload[f"{part}_pred_super"], a * 0.4 + b * 0.6)
        np.testing.assert_allclose(
            payload[f"{part}_std_super"] ** 2, 0.04 + a * b * 0.2**2, atol=1e-7
        )
    for key, value, match in (
        ("oof_std_super", 0.0, "Non-positive"),
        ("drug_lookup_table", np.inf, "Non-finite"),
        ("oof_coverage", 2, "exactly one"),
        ("pillar_weights", -0.01, "simplex"),
        ("drug_ref_mean", 123.0, "reference"),
    ):
        broken = payload[key].copy()
        broken.flat[0] = value
        with pytest.raises(ValueError, match=match):
            cache.audit_oof_cache_payload(assets, FOLD, {**payload, key: broken}, pillars, extra)


def test_atomic_export_resume_and_contract_rejection(
    assets: Stage3Assets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = replace(assets, hallmark_weights=None, crispr_scores=None, crispr_mask=None)

    def run(*args: Any) -> tuple[cache.Arrays, cache.Arrays, list[int]]:
        args[-1]["backend"] = "stub"
        pillars, extra, epochs = _predictions()
        b = assets.bundle
        ids = (np.arange(len(TRAIN)) // 2) % 5
        refs = [cache._drug_stats(b.y_matrix, b.obs_mask, TRAIN[ids != i]) for i in range(5)]
        extra.update(
            inner_fold_id=ids,
            nested_pillar_weights=np.full((5, 2), 0.5),
            nested_drug_ref_mean=np.stack([item[0] for item in refs]),
            nested_drug_ref_std=np.stack([item[1] for item in refs]),
        )
        return pillars, extra, epochs

    calls = Mock(side_effect=run)
    monkeypatch.setattr(cache, "_run_inner_folds", calls)
    npz = _npz(tmp_path)
    meta = tmp_path / "metrics" / f"{FOLD.fold_name}.json"
    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            _build(assets, tmp_path)
        assert not meta.exists() and not list(npz.parent.iterdir())
    snapshot = _build(assets, tmp_path)
    assert sha256_file(npz) == snapshot["oof_npz_sha256"]
    contract = json.loads(snapshot["run_contract_json"])
    assert contract["train_cells_hash"] == sha256_strings(np.asarray(assets.bundle.cell_ids)[TRAIN])
    assert contract["drug_ids_hash"] == sha256_strings(assets.bundle.drug_ids)
    assert contract["external_holdout_hash"] == assets.holdout_lock["holdout_source_groups_hash"]
    with np.load(npz) as data:
        assert data["run_contract_json"].item() == snapshot["run_contract_json"]
        for key in ("hallmark", "crispr", "crispr_mask"):
            for name, idx in (("train", TRAIN), ("val", VAL), ("test", TEST)):
                assert data[f"{key}_{name}"].shape == (len(idx), 0)
    # A lone NPZ is not a commit marker. Rebuild once, then insist on a true cache hit.
    meta.unlink()
    result = _build(assets, tmp_path)
    assert calls.call_count == 3
    calls.side_effect = AssertionError("unexpected retraining")
    assert _build(assets, tmp_path) == result
    with pytest.raises(ValueError, match="contract mismatch"):
        _build(assets, tmp_path, config=replace(CONFIG, seed_base=15))
    with pytest.raises(ValueError, match="contract mismatch"):
        cache.build_or_load_fold_oof_cache(assets, FOLD, DRUG, BULK, "new", "bulk", tmp_path)
    with pytest.raises(ValueError, match="contract mismatch"):
        cache.build_or_load_fold_oof_cache(
            assets, replace(FOLD, train_idx=TRAIN[::-1]), DRUG, BULK, "drug", "bulk", tmp_path
        )
    bad_signature = json.dumps({**contract, "seed": 99})
    cache.write_summary(meta, {**result, "run_contract_json": bad_signature})
    with pytest.raises(ValueError, match="contract mismatch"):
        _build(assets, tmp_path)
    cache.write_summary(meta, {**result, "leakage_audit_passed": False})
    with pytest.raises(ValueError, match="leakage audit"):
        _build(assets, tmp_path)
    cache.write_summary(meta, result)
    with cache.atomic_output(npz) as stream:
        np.savez(stream, run_contract_json=bad_signature, leakage_audit_passed=True)
    with pytest.raises(ValueError, match="SHA-256"):
        _build(assets, tmp_path)
    cache.write_summary(meta, {**result, "oof_npz_sha256": sha256_file(npz)})
    with pytest.raises(ValueError, match="contract mismatch"):
        _build(assets, tmp_path)


@pytest.mark.parametrize(
    ("full", "winner", "fallback"),
    [
        (0.397, "t_priv_full", False),
        (0.41, "t_priv_full", False),
        (0.3969, "t_priv_cross", True),
    ],
)
def test_r3_boundary_and_tiebreak(full: float, winner: str, fallback: bool) -> None:
    result = cache.select_ablation_winner(
        {
            "t_fm": {"super_scc": 0.4, "super_centered_ndcg5": 0.73},
            "t_priv_cross": {"super_scc": 0.4, "super_centered_ndcg5": 0.75},
            "t_priv_full": {"super_scc": full, "super_centered_ndcg5": 0.8},
        }
    )
    assert result["winner"] == winner and result["r3_fallback_triggered"] is fallback
    assert result["rationale"]


def test_cli_promotes_winner_and_skips_all_five(
    assets: Stage3Assets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real CLI, group splits, stack, audit, promotion and resume. Only replace
    # expensive estimators with deterministic forecasts on the tiny synthetic cohort.
    monkeypatch.setattr(cli, "load_stage3_assets", lambda *args: assets)
    b = assets.bundle
    for protocol, seeds, count in (("p1_lco", 3, 5), ("p4_lto", 1, 9)):
        for seed in range(seeds):
            parts = {
                part: [b.cell_ids[i] for i in idx]
                for part, idx in (("train", TRAIN), ("val", VAL), ("test", TEST))
            }
            cache.write_summary(
                tmp_path / f"{protocol}_s{seed}.json",
                {
                    "protocol": protocol,
                    "seed": seed,
                    "folds": [{"fold": i, **parts} for i in range(count)],
                },
            )
    with cache.atomic_output(tmp_path / "drug_fm_embeddings.npz") as stream:
        np.savez(stream, compound_uid=b.drug_ids, drug_fused=DRUG)
    with cache.atomic_output(tmp_path / "bulk_rna_cell_embs.npz") as stream:
        np.savez(stream, gdsc2_ids=b.cell_ids, gdsc2_embeddings=BULK)

    def tabular(
        _assets: Stage3Assets,
        views: cache.Arrays,
        train: np.ndarray,
        evaluate: np.ndarray,
        config: cache.OOFRunConfig,
        seed: int,
    ) -> tuple[cache.Arrays, str]:
        return {"T_Tab_MultiViewRidge": np.full((len(evaluate), D), 0.5)}, "stub"

    def neural(*args: Any, **kwargs: Any) -> dict[str, Any]:
        parts = args[6]
        # Validation favors t_fm, while test favors the privileged modes.
        sign = 1 if kwargs["mode"] == "t_fm" else -1
        mu = [
            0.5 + 0.05 * sign * (1 if i < 2 else -1) * b.ge[idx, :D] for i, idx in enumerate(parts)
        ]
        return {
            "eval_mu": mu,
            "eval_std": [np.full_like(p, 0.2) for p in mu],
            "eval_latent": [BULK[idx] for idx in parts],
            "drug_lookup": DRUG[:, :7],
            "best_epoch": 1,
        }

    tab_calls = Mock(side_effect=tabular)
    neural_calls = Mock(side_effect=neural)
    monkeypatch.setattr(cache, "_tab_predictions", tab_calls)
    monkeypatch.setattr(cache, "fit_predict_neural_fm_teacher", neural_calls)
    monkeypatch.setattr(cli, "fit_predict_per_drug_catboost", Mock(side_effect=ImportError("off")))
    root = str(tmp_path)
    options = [
        "--out-dir",
        root,
        "--fm-dir",
        root,
        "--splits-dir",
        root,
        "--n-inner-folds",
        "3",
        "--device",
        "cpu",
        "--resume",
    ]
    cli.main(["--stage", "s0-ablation", "--probe-catboost", *options])
    assert tab_calls.call_count == 5 * 6 and neural_calls.call_count == 5 * 3 * 6
    decision = json.loads((tmp_path / "s0_ablation_decision.json").read_text())
    assert decision["winner"] == "t_fm" and decision["r3_fallback_triggered"]
    assert decision["selection_split"] == "val" and not decision["catboost_probe"]["available"]
    assert len(decision["ablation_results"]) == 3
    for i in range(5):
        for subdir, suffix in (("oof", "npz"), ("metrics", "json")):
            path = Path(subdir) / f"p1_lco_s0_f{i}.{suffix}"
            assert sha256_file(tmp_path / path) == sha256_file(
                tmp_path / "ablation" / "t_fm" / path
            )
    tab_calls.reset_mock()
    neural_calls.reset_mock()
    cli.main(["--stage", "full-24", *options])
    assert tab_calls.call_count == neural_calls.call_count == 19 * 6
    summary = json.loads((tmp_path / "stage3_teacher_summary.json").read_text())
    assert summary["leakage_audit_summary"] == "24/24" and summary["neural_mode"] == "t_fm"
    assert set(summary["gbdt_backends"].values()) == {"stub"}
    manifest = summary["oof_sha256_manifest"]
    assert len(manifest) == 24
    assert all(sha256_file(tmp_path / path) == digest for path, digest in manifest.items())
    for protocol, count in (("p1_lco", 15), ("p4_lto", 9)):
        group = summary["protocols"][protocol]
        assert group["n_folds"] == count
        assert group["super_test_metrics"]["per_drug_scc"]["n"] == count
        assert group["pillar_test_metrics"]["T_Neural_t_fm"]["gaussian_nll"]["n"] == count
        assert sum(w["mean"] for w in group["pillar_weights"].values()) == pytest.approx(1)
        assert group["pillar_weights"]["T_Neural_t_fm"]["sd"] >= 0
    with pytest.raises(ValueError, match="contract mismatch"):
        cli.main(["--stage", "full-24", "--neural-mode", "t_priv_full", *options])
