"""Stage 4 OOF-PKD loss, data adapter, calibration and fold-trainer tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from kite_drp.v2.distill.calibration import (
    apply_calibration,
    apply_missing_bucket_scales,
    fit_missing_bucket_scales,
    split_conformal_scale,
)
from kite_drp.v2.distill.data import (
    OFFFoldCache,
    build_fold_block_inputs,
    load_oof_fold_cache,
    oof_targets_at,
    split_internal_calibration,
)
from kite_drp.v2.distill.losses import (
    DistillLossConfig,
    PKDTargets,
    biological_aux_loss,
    cluster_concentration_penalty,
    compute_pkd_losses,
    linear_cka_loss,
    listwise_ranking_loss,
    relational_response_loss,
    response_distillation_loss,
    supervised_loss,
)
from kite_drp.v2.distill.runner import (
    VariantSpec,
    generate_self_kd_targets,
    prepare_blocks_for_variant,
    select_attribution_panels_for_fold,
    select_sentinel_panels_for_fold,
    train_and_evaluate_fold,
)
from kite_drp.v2.distill.trainer import (
    TrainConfig,
    load_student_checkpoint,
    predict_student,
    save_student_checkpoint,
    train_student_fold,
)
from kite_drp.v2.models.sentinel import ConcreteTopKSelector
from kite_drp.v2.models.student import StudentConfig, StudentNet
from kite_drp.v2.student_inputs import V2DatasetBundle
from kite_drp.v2.teachers.data_bridge import FoldSplit

N, D, G = 40, 5, 6
TRAIN = np.arange(0, 28, dtype=np.int64)
VAL = np.arange(28, 34, dtype=np.int64)
TEST = np.arange(34, 40, dtype=np.int64)


def _make_bundle() -> V2DatasetBundle:
    rng = np.random.default_rng(101)
    groups = [f"S{i // 2}" for i in range(N)]
    cells = [f"C{i}" for i in range(N)]
    drugs = [f"D{i}" for i in range(D)]
    genes = [f"G{i}" for i in range(G)]
    ge = rng.normal(size=(N, G)).astype(np.float32)
    cnv = rng.normal(size=(N, G)).astype(np.float32)
    drugs_base = np.linspace(0.35, 0.65, D, dtype=np.float32)
    y = drugs_base[None, :] + 0.15 * np.tanh(ge[:, :D] * 0.6)
    y = (y + rng.normal(scale=0.015, size=y.shape)).astype(np.float32)
    y[TRAIN[::5], 0] = np.nan
    return V2DatasetBundle(
        cell_ids=cells,
        drug_ids=drugs,
        drug_names=dict(zip(drugs, drugs, strict=True)),
        ge=ge,
        cnv=cnv,
        panel_mu=rng.binomial(1, 0.35, size=(N, 3)).astype(np.float32),
        panel_cna=cnv[:, :3],
        mut_burden=rng.random((N, 1), dtype=np.float32),
        lineage_onehot=np.eye(2, dtype=np.float32)[np.arange(N) % 2],
        lineage_names=["A", "B"],
        cell_lineages=["A", "B"] * (N // 2),
        cell_source_groups=groups,
        ge_genes=genes,
        panel_genes=genes[:3],
        drug_morgan=rng.normal(size=(D, 8)).astype(np.float32),
        drug_targets=np.zeros((D, G), dtype=np.float32),
        pairs=pd.DataFrame(),
        y_matrix=y,
        obs_mask=np.isfinite(y),
    )


def _fold() -> FoldSplit:
    return FoldSplit("p1_lco", 0, 0, TRAIN, VAL, TEST, "p1_lco_s0_f0", "unit_test_split")


def _write_cache(
    path: Path,
    bundle: V2DatasetBundle,
    *,
    audit_passed: bool = True,
    wrong_cells: bool = False,
    latent_dim: int = 9,
    pathway_dim: int = 4,
    crispr_dim: int = 6,
    seed: int = 23,
) -> None:
    rng = np.random.default_rng(seed)
    y = np.nan_to_num(bundle.y_matrix, nan=0.5)

    def pred(part: str, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = (y[idx] + rng.normal(scale=0.01, size=(len(idx), D))).astype(np.float32)
        std = rng.uniform(0.03, 0.08, size=(len(idx), D)).astype(np.float32)
        return mu, std

    arrays: dict[str, np.ndarray] = {
        "train_idx": TRAIN,
        "val_idx": VAL,
        "test_idx": TEST,
        "train_cell_ids": np.asarray(bundle.cell_ids)[TRAIN],
        "val_cell_ids": np.asarray(bundle.cell_ids)[VAL],
        "test_cell_ids": np.asarray(bundle.cell_ids)[TEST],
        "drug_ids": np.asarray(bundle.drug_ids),
        "drug_ref_mean": np.asarray(
            [np.nanmean(bundle.y_matrix[TRAIN, d]) for d in range(D)], dtype=np.float32
        ),
        "drug_ref_std": np.asarray(
            [np.nanstd(bundle.y_matrix[TRAIN, d]) for d in range(D)], dtype=np.float32
        ),
        "drug_lookup_table": rng.normal(size=(D, 12)).astype(np.float32),
        "oof_coverage": np.ones(len(TRAIN), dtype=np.int32),
        "run_contract_json": np.asarray(json.dumps({"protocol": "p1_lco", "seed": 0, "fold": 0})),
        "leakage_audit_passed": np.asarray(audit_passed),
    }
    arrays["drug_ref_std"] = np.maximum(arrays["drug_ref_std"], 1e-3)
    if wrong_cells:
        arrays["train_cell_ids"] = np.asarray(bundle.cell_ids)[TRAIN[::-1]]
    for part, idx in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        mu, std = pred(part, idx)
        prefix = "oof" if part == "train" else part
        arrays[f"{prefix}_pred_super"] = mu
        arrays[f"{prefix}_std_super"] = std
        arrays[f"{prefix}_cell_latent"] = rng.normal(size=(len(idx), latent_dim)).astype(np.float32)
        arrays[f"hallmark_{part}"] = rng.normal(size=(len(idx), pathway_dim)).astype(np.float32)
        arrays[f"crispr_{part}"] = rng.normal(size=(len(idx), crispr_dim)).astype(np.float32)
        mask = rng.random((len(idx), crispr_dim)) > 0.2
        arrays[f"crispr_mask_{part}"] = mask
    np.savez_compressed(path, **arrays)


def _tiny_student_config(rna_dim: int = 4) -> StudentConfig:
    return StudentConfig(
        mut_dim=3,
        cna_dim=3,
        tmb_dim=1,
        lineage_dim=2,
        rna_dim=rna_dim,
        block_rank=4,
        hidden_dim=16,
        depth=1,
        dropout=0.0,
        n_drugs=D,
        drug_dim=6,
        n_pathways=4,
        crispr_dim=6,
        crispr_hidden=6,
        sigma_rank=3,
        new_drug_input_dim=5,
        new_drug_hidden=6,
    )


def _fast_train_config(**overrides: object) -> TrainConfig:
    base: dict[str, object] = {
        "epochs": 2,
        "batch_size": 8,
        "patience": 3,
        "eval_every": 1,
        "lr": 2e-3,
        "weight_decay": 1e-4,
        "warmup_epochs": 0,
        "ramp_epochs": 1,
        "seed": 7,
        "device": "cpu",
    }
    base.update(overrides)
    return TrainConfig(**base)  # type: ignore[arg-type]


@pytest.fixture()
def fold_cache(tmp_path: Path) -> tuple[OFFFoldCache, V2DatasetBundle, Path]:
    bundle = _make_bundle()
    path = tmp_path / "p1_lco_s0_f0.npz"
    _write_cache(path, bundle)
    cache = load_oof_fold_cache(path, _fold(), bundle)
    return cache, bundle, path


def test_loss_identities_weighting_and_masking() -> None:
    torch.manual_seed(1)
    cfg = DistillLossConfig(nll_weight=0.0)
    mu = torch.rand(4, 5)
    sigma = torch.full((4, 5), 0.1)
    mask = torch.ones(4, 5, dtype=torch.bool)
    assert supervised_loss(mu, sigma, mu, mask, cfg).item() == pytest.approx(0.0, abs=1e-6)

    teacher = torch.rand(4, 5)
    tstd = torch.rand(4, 5) * 0.05 + 0.02
    assert response_distillation_loss(teacher, teacher, tstd, cfg).item() == pytest.approx(
        0.0, abs=1e-7
    )
    changed = response_distillation_loss(teacher + 0.1, teacher, tstd, cfg)
    assert changed.item() > 0

    mean = torch.full((5,), 0.5)
    std = torch.full((5,), 0.2)
    assert listwise_ranking_loss(teacher, teacher, mask, mean, std, cfg).item() == pytest.approx(
        0.0, abs=1e-6
    )
    shifted = listwise_ranking_loss(teacher + 0.3, teacher + 0.3, mask, mean, std, cfg)
    assert shifted.item() == pytest.approx(0.0, abs=1e-6)
    assert relational_response_loss(teacher, teacher, mean, std).item() == pytest.approx(
        0.0, abs=1e-6
    )

    repr_a = torch.randn(8, 6)
    assert linear_cka_loss(repr_a, repr_a).item() == pytest.approx(0.0, abs=1e-5)
    assert linear_cka_loss(repr_a, torch.randn(8, 4)).item() > 0.0

    target = torch.randn(4, 4)
    pred = torch.randn(4, 4, requires_grad=True)
    mask_bio = torch.tensor([True, False, True, False])[:, None].expand(4, 4).clone()
    loss_a = biological_aux_loss(
        pred, None, target, mask_bio, None, None, DistillLossConfig(bio_pathway_weight=1.0)
    )
    target_changed = target.clone()
    target_changed[~mask_bio] = 999.0
    loss_b = biological_aux_loss(
        pred, None, target_changed, mask_bio, None, None, DistillLossConfig(bio_pathway_weight=1.0)
    )
    assert torch.allclose(loss_a, loss_b)
    loss_a.backward()
    assert pred.grad is not None and pred.grad.abs().sum() > 0

    groups = torch.tensor([0, 0, 1, 1])
    uniform = torch.full((4,), 0.25)
    concentrated = torch.tensor([0.45, 0.45, 0.05, 0.05])
    assert cluster_concentration_penalty(uniform, groups).item() == pytest.approx(0.0, abs=1e-6)
    assert cluster_concentration_penalty(concentrated, groups).item() > 0


def test_pkd_aggregator_gradients_and_kd_suppression() -> None:
    torch.manual_seed(2)
    Gg = 6
    cfg = _tiny_student_config(rna_dim=Gg)
    selector = ConcreteTopKSelector(Gg, 2, temperature=1.0)
    model = StudentNet(cfg, rna_gate=selector)
    align = nn.Linear(cfg.hidden_dim, 5)
    x = torch.randn(8, cfg.total_input_dim)
    avail = torch.ones(8, cfg.n_blocks)
    miss = torch.zeros(8, cfg.n_blocks)
    out = model(x, avail, miss)
    aligned = align(out["cell_latent"])
    targets = PKDTargets(
        y_true=torch.rand(8, D),
        obs_mask=torch.ones(8, D, dtype=torch.bool),
        teacher_mu=torch.rand(8, D),
        teacher_std=torch.full((8, D), 0.05),
        teacher_latent=torch.randn(8, 5),
        aligned_student_latent=aligned,
        drug_mean=torch.full((D,), 0.5),
        drug_std=torch.full((D,), 0.2),
        hallmark=torch.randn(8, 4),
        crispr=torch.randn(8, 6),
        crispr_mask=torch.ones(8, 6, dtype=torch.bool),
        gene_groups=torch.tensor([0, 0, 1, 1, 2, 2]),
    )
    controls = DistillLossConfig()
    components = compute_pkd_losses(out, targets, controls, ramp=1.0)
    assert torch.isfinite(components["total"])
    components["total"].backward()
    assert selector.logits.grad is not None and selector.logits.grad.abs().sum() > 0
    assert model.pathway_head.weight.grad is not None

    ignored = compute_pkd_losses(out, targets, controls, ramp=1.0, suppress_kd=True)
    assert ignored["resp"].item() == 0.0
    assert ignored["rank"].item() == 0.0
    assert ignored["bio"].item() == 0.0
    assert torch.allclose(ignored["total"], ignored["sup"])


def test_conformal_and_missing_bucket_calibration() -> None:
    rng = np.random.default_rng(4)
    n, d = 200, 6
    sigma = np.full((n, d), 0.1)
    mu = rng.normal(size=(n, d))
    y = mu + rng.normal(scale=sigma)
    scale = split_conformal_scale(y, mu, sigma, coverage=0.9)
    assert scale > 0.5
    calibrated = apply_calibration(sigma, scale)
    within = np.abs(y - mu) <= 1.6448536 * calibrated
    assert within.mean() >= 0.9
    missing = np.repeat([0, 1, 2], repeats=[100, 60, 40])
    scales = fit_missing_bucket_scales(y, mu, sigma, missing, coverage=0.9)
    assert len(scales) == 3 and np.all(np.diff(scales) >= -1e-12)
    assert apply_missing_bucket_scales(sigma, missing, scales).shape == sigma.shape


def test_oof_cache_loader_fail_closed_and_targets(
    fold_cache: tuple[OFFFoldCache, V2DatasetBundle, Path], tmp_path: Path
) -> None:
    cache, bundle, path = fold_cache
    assert cache.fold_name == "p1_lco_s0_f0"
    assert cache.oof_pred_super.shape == (len(TRAIN), D)
    pos = oof_targets_at(cache, TRAIN[:5])
    assert pos["teacher_mu"].shape == (5, D)
    with pytest.raises(ValueError):
        load_oof_fold_cache(path, _fold(), bundle, expected_sha256="0" * 64)
    bad_audit = tmp_path / "bad_audit.npz"
    _write_cache(bad_audit, bundle, audit_passed=False)
    with pytest.raises(ValueError, match="audit"):
        load_oof_fold_cache(bad_audit, _fold(), bundle)
    bad_cells = tmp_path / "bad_cells.npz"
    _write_cache(bad_cells, bundle, wrong_cells=True)
    with pytest.raises(ValueError, match="train_cell_ids"):
        load_oof_fold_cache(bad_cells, _fold(), bundle)


def test_internal_split_is_group_disjoint() -> None:
    bundle = _make_bundle()
    fit, cal = split_internal_calibration(
        TRAIN, bundle.cell_source_groups, cal_fraction=0.2, seed=3
    )
    assert len(set(fit.tolist()) & set(cal.tolist())) == 0
    assert set(fit.tolist()) <= set(TRAIN.tolist())
    fit_groups = {bundle.cell_source_groups[i] for i in fit.tolist()}
    cal_groups = {bundle.cell_source_groups[i] for i in cal.tolist()}
    assert len(fit_groups & cal_groups) == 0


def test_end_to_end_tiny_distillation_and_checkpoint(
    fold_cache: tuple[OFFFoldCache, V2DatasetBundle, Path], tmp_path: Path
) -> None:
    cache, bundle, _ = fold_cache
    blocks = build_fold_block_inputs(bundle, TRAIN, rna_gene_indices=[0, 1, 3, 5])
    fit_idx, cal_idx = split_internal_calibration(
        TRAIN, bundle.cell_source_groups, cal_fraction=0.2, seed=3
    )
    fit_targets = oof_targets_at(cache, fit_idx)
    cfg = _tiny_student_config()
    result = train_student_fold(
        student_config=cfg,
        blocks=blocks,
        fit_idx=fit_idx,
        cal_idx=cal_idx,
        y_matrix=bundle.y_matrix,
        obs_mask=bundle.obs_mask,
        drug_ref_mean=cache.drug_ref_mean,
        drug_ref_std=cache.drug_ref_std,
        fit_targets=fit_targets,
        loss_config=DistillLossConfig(nll_weight=0.01),
        train_config=_fast_train_config(modality_dropout=False),
        init_teacher_lookup=cache.drug_lookup_table,
    )
    assert result.parameter_count > 0
    assert np.isfinite(result.best_cal_score)
    assert 0.05 <= result.calibration_scale <= 100.0
    assert result.history and "train_sup" in result.history[-1]
    pred = predict_student(result.model, blocks, np.r_[cal_idx, VAL, TEST], device="cpu")
    assert pred["mu"].shape == (len(cal_idx) + len(VAL) + len(TEST), D)
    assert np.isfinite(pred["sigma"]).all() and (pred["sigma"] > 0).all()
    assert pred["pathway"].shape[1] == 4 and pred["crispr"].shape[1] == 6

    ckpt = tmp_path / "student.pt"
    save_student_checkpoint(
        ckpt,
        result.model,
        student_config=cfg,
        calibration_scale=result.calibration_scale,
        train_config=_fast_train_config(),
    )
    loaded, payload = load_student_checkpoint(ckpt, device="cpu")
    assert payload["calibration_scale"] == pytest.approx(result.calibration_scale)
    pred2 = predict_student(loaded, blocks, TEST, device="cpu")
    np.testing.assert_allclose(pred2["mu"], pred["mu"][-len(TEST) :], atol=1e-6)


def test_selector_surrogate_trains_and_cannot_be_exported(
    fold_cache: tuple[OFFFoldCache, V2DatasetBundle, Path], tmp_path: Path
) -> None:
    cache, bundle, _ = fold_cache
    blocks = build_fold_block_inputs(bundle, TRAIN, rna_gene_indices=list(range(G)))
    fit_idx, cal_idx = split_internal_calibration(
        TRAIN, bundle.cell_source_groups, cal_fraction=0.2, seed=3
    )
    selector = ConcreteTopKSelector(G, 2, temperature=1.0)
    cfg = _tiny_student_config(rna_dim=G)
    result = train_student_fold(
        student_config=cfg,
        blocks=blocks,
        fit_idx=fit_idx,
        cal_idx=cal_idx,
        y_matrix=bundle.y_matrix,
        obs_mask=bundle.obs_mask,
        drug_ref_mean=cache.drug_ref_mean,
        drug_ref_std=cache.drug_ref_std,
        fit_targets=oof_targets_at(cache, fit_idx),
        loss_config=DistillLossConfig(nll_weight=0.01),
        train_config=_fast_train_config(warmup_epochs=0, ramp_epochs=1),
        init_teacher_lookup=cache.drug_lookup_table,
        rna_gate=selector,
        gene_groups=np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int64),
    )
    assert result.model.rna_gate is not None
    selector_after = result.model.rna_gate
    assert float(selector_after.logits.detach().abs().sum()) > 0.0
    with pytest.raises(ValueError, match="selector"):
        save_student_checkpoint(
            tmp_path / "bad.pt",
            result.model,
            student_config=cfg,
            calibration_scale=1.0,
        )


def test_runner_any_modal_views_and_self_kd_and_sentinel(
    fold_cache: tuple[OFFFoldCache, V2DatasetBundle, Path],
) -> None:
    cache, bundle, _ = fold_cache
    panel = np.asarray([0, 1, 3, 5], dtype=np.int64)
    variant = VariantSpec("Tiny_AnyModal", "lite", "sentinel", 4, modality_dropout=True)
    blocks = prepare_blocks_for_variant(bundle, TRAIN, variant, panel)
    tiny_cfg = _tiny_student_config(rna_dim=4)
    result = train_and_evaluate_fold(
        fold=_fold(),
        cache=cache,
        bundle=bundle,
        variant=variant,
        blocks=blocks,
        train_config=_fast_train_config(epochs=1, patience=2),
        loss_config=DistillLossConfig(nll_weight=0.01),
        control="none",
        cal_fraction=0.2,
        evaluate_views=True,
        student_config_override=tiny_cfg,
    )
    assert result["parameter_count"] == sum(p.numel() for p in result["result"].model.parameters())
    assert set(result["missing_views"]) == {
        "complete",
        "no_rna",
        "no_dna_panel",
        "rna_only",
        "all_missing",
    }
    views = result["missing_views"]
    assert views["complete"]["mean_missing_blocks"] == 0.0
    assert views["all_missing"]["mean_missing_blocks"] == 5.0
    assert views["all_missing"]["mean_sigma"] > views["complete"]["mean_sigma"]
    assert result["predictions"]["test"]["mu"].shape == (len(TEST), D)

    # Scattered teacher rows must not crash the shuffled-teacher negative control.
    shuffled = train_and_evaluate_fold(
        fold=_fold(),
        cache=cache,
        bundle=bundle,
        variant=VariantSpec("Tiny_NoRNA", "lite", "none"),
        blocks=prepare_blocks_for_variant(
            bundle, TRAIN, VariantSpec("Tiny_NoRNA", "lite", "none"), None
        ),
        train_config=_fast_train_config(epochs=1, patience=2),
        loss_config=DistillLossConfig(nll_weight=0.0),
        control="shuffled",
        cal_fraction=0.2,
        evaluate_views=False,
        student_config_override=_tiny_student_config(rna_dim=0),
    )
    assert shuffled["control"] == "shuffled"
    assert shuffled["predictions"]["test"]["mu"].shape == (len(TEST), D)

    # Self-KD helper returns complete cell-aligned pseudo-targets using only outer train.
    self_targets, folds_used = generate_self_kd_targets(
        student_config=_tiny_student_config(rna_dim=0),
        blocks=prepare_blocks_for_variant(
            bundle, TRAIN, VariantSpec("Tiny_NoRNA", "lite", "none"), None
        ),
        train_idx=TRAIN,
        groups=bundle.cell_source_groups,
        y_matrix=bundle.y_matrix,
        obs_mask=bundle.obs_mask,
        drug_ref_mean=cache.drug_ref_mean,
        drug_ref_std=cache.drug_ref_std,
        train_config=_fast_train_config(epochs=1, patience=2, seed=5),
        loss_config=DistillLossConfig(),
        self_kd_folds=2,
    )
    assert len(folds_used) == 2
    assert self_targets["teacher_mu"].shape == (len(TRAIN), D)
    assert np.isfinite(self_targets["teacher_mu"]).all()
    assert self_targets["teacher_std"].shape == (len(TRAIN), D)

    # End-to-end sentinel selection on synthetic wide expression (tiny model override).
    selected = select_sentinel_panels_for_fold(
        fold=_fold(),
        cache=cache,
        bundle=bundle,
        k_values=(2, 3),
        selector_tier="lite",
        train_config=_fast_train_config(epochs=1, patience=2, warmup_epochs=0, ramp_epochs=1),
        loss_config=DistillLossConfig(nll_weight=0.01),
        selector_seeds=1,
        gene_groups=np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int64),
        cal_fraction=0.2,
        student_config_override=_tiny_student_config(rna_dim=G),
    )
    assert set(selected["panels"]) == {"2", "3"}
    for k, entry in selected["panels"].items():
        assert len(entry["indices"]) == int(k)
        assert len(set(entry["indices"])) == int(k)
        assert entry["seed_mean_jaccard"] == pytest.approx(1.0)
        assert len(entry["genes"]) == int(k)

    # R4 backup: teacher-guided dual-ridge attribution with group subsamples and diversity.
    attributed = select_attribution_panels_for_fold(
        fold=_fold(),
        cache=cache,
        bundle=bundle,
        k_values=(2, 3),
        ridge_lambda_factor=5.0,
        n_subsamples=3,
        subsample_fraction=0.7,
        seed=11,
        max_abs_corr=0.99,
    )
    assert set(attributed["panels"]) == {"2", "3"}
    for k, entry in attributed["panels"].items():
        assert len(entry["indices"]) == int(k)
        assert len(set(entry["indices"])) == int(k)
        assert all(0.0 <= f <= 1.0 for f in entry["selection_frequency"].values())
        assert entry["runs"][0]["method"] == "attribution_ridge"

    hybrid = select_attribution_panels_for_fold(
        fold=_fold(),
        cache=cache,
        bundle=bundle,
        k_values=(2,),
        ridge_lambda_factor=5.0,
        n_subsamples=2,
        subsample_fraction=0.7,
        seed=13,
        hvg_pool_multiplier=2.0,
        min_hvg_pool=4,
    )
    h_entry = hybrid["panels"]["2"]
    assert h_entry["runs"][0]["method"] == "hybrid_hvg_attribution"
    assert h_entry["runs"][0]["hvg_pool_size"] == 4
    assert len(h_entry["indices"]) == 2
