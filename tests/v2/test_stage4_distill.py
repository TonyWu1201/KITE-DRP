"""Small CPU fixtures prove isolation. They are never experimental performance estimates."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from kite_drp.v2.distill.assets import digest, publish, restore, score_matrix
from kite_drp.v2.distill.imputation import fit_classical_imputation
from kite_drp.v2.distill.losses import BatchLoss, recipe
from kite_drp.v2.distill.trainer import (
    VIEWS,
    FitConfig,
    fit_or_restore,
    fit_student,
    fold_features,
    predict,
    self_kd,
)
from kite_drp.v2.models.sentinel import select_sentinel
from kite_drp.v2.models.student import StudentConfig, StudentNet
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.student_inputs import V2DatasetBundle

TRAIN = np.arange(40)
STOP = np.arange(40, 52)
CAL = np.arange(52, 64)
TEST = np.arange(64, 80)
DEVICE = torch.device("cpu")
CONFIG = StudentConfig(
    mut_dim=5,
    cna_dim=5,
    lin_dim=4,
    rna_dim=6,
    n_drugs=12,
    n_hallmark=3,
    n_crispr=4,
    latent_dim=8,
    d=20,
    layers=1,
)
FIT = FitConfig(epochs=3, eval_every=1, loss="bio", batch_size=16, ema=True)


@pytest.fixture
def bundle():
    rng = np.random.default_rng(49)
    n, g, d = 80, 30, CONFIG.n_drugs
    ge = rng.normal(size=(n, g)).astype("f")
    cnv = rng.normal(size=(n, g)).astype("f")
    y = (0.5 + 0.2 * np.tanh(ge[:, :d] + ge[:, 0:1])).astype("f")
    y[::7, 0] = np.nan
    return V2DatasetBundle(
        cell_ids=[f"cell{i}" for i in range(n)],
        drug_ids=[f"d{i}" for i in range(d)],
        drug_names={},
        ge=ge,
        cnv=cnv,
        panel_mu=(ge[:, :5] > 0).astype("f"),
        panel_cna=cnv[:, :5],
        mut_burden=ge[:, :1],
        lineage_onehot=np.eye(4, dtype="f")[np.arange(n) % 4],
        lineage_names=list("abcd"),
        cell_lineages=["a"] * n,
        cell_source_groups=[f"s{i // 2}" for i in range(n)],
        ge_genes=[f"g{i}" for i in range(g)],
        panel_genes=[f"g{i}" for i in range(5)],
        drug_morgan=np.ones((d, 2)),
        drug_targets=np.ones((d, g)),
        pairs=pd.DataFrame(),
        y_matrix=y,
        obs_mask=np.isfinite(y),
    )


@pytest.fixture
def targets(bundle):
    rng = np.random.default_rng(2)
    mu, sd = _drug_stats(bundle.y_matrix, bundle.obs_mask, TRAIN)
    n, d = len(TRAIN), CONFIG.n_drugs
    return {
        "oof_pred_super": rng.uniform(0.1, 0.8, (n, d)).astype("f"),
        "oof_std_super": rng.uniform(0.02, 0.2, (n, d)).astype("f"),
        "profile_mean": np.broadcast_to(mu, (n, d)),
        "profile_std": np.broadcast_to(sd, (n, d)),
        "oof_cell_latent": rng.normal(size=(n, 8)),
        "hallmark_train": rng.normal(size=(n, 3)),
        "crispr_train": rng.normal(size=(n, 4)),
        "crispr_mask_train": rng.random((n, 4)) > 0.4,
        "drug_ref_mean": mu,
        "drug_ref_std": sd,
        "drug_lookup_table": rng.normal(size=(d, 8)),
    }


@pytest.mark.parametrize(
    "name",
    [
        "scratch",
        "response",
        "variance",
        "rank",
        "profile",
        "cka",
        "both",
        "hallmark",
        "bio",
        "s0_anchor",
        "bio_profile",
    ],
)
def test_losses_observed_pairs_only(bundle, targets, name):
    model = StudentNet(CONFIG)
    x = torch.randn(len(TRAIN), CONFIG.input_dim)
    outputs = model(x)
    rows = torch.arange(len(TRAIN))
    y = bundle.y_matrix[TRAIN].copy()
    mask = bundle.obs_mask[TRAIN]

    def evaluate():
        fn = BatchLoss(y, mask, targets["drug_ref_std"], targets, recipe(name), DEVICE)
        return fn(outputs, rows, 1.0)

    loss = evaluate()
    assert torch.isfinite(loss)
    y[~mask] = 1000
    assert torch.equal(loss, evaluate())
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert (model.align_projector.weight.grad is not None) == bool(recipe(name).cka)
    assert (model.crispr_head.weight.grad is not None) == bool(
        recipe(name).crispr_ratio and recipe(name).bio
    )


def test_joint_teacher_permutation(bundle, targets):
    tr = BatchLoss(
        bundle.y_matrix[TRAIN],
        bundle.obs_mask[TRAIN],
        targets["drug_ref_std"],
        targets,
        recipe("bio"),
        DEVICE,
        shuffle_seed=99,
    )
    perm = np.random.default_rng(99).permutation(len(TRAIN))
    for key, value in tr.teacher.items():
        np.testing.assert_array_equal(value.numpy(), targets[key][perm].astype("f"))
    np.testing.assert_array_equal(tr.y.numpy(), bundle.y_matrix[TRAIN])


def test_seed_resume_and_reject_damage(tmp_path: Path, bundle, targets):
    feats = fold_features(bundle, TRAIN, np.arange(6))

    def fit(key="a"):
        return fit_or_restore(
            bundle,
            feats,
            TRAIN,
            STOP,
            CONFIG,
            FIT,
            targets,
            path=tmp_path,
            contract=key,
            seed=7,
            device=DEVICE,
        )

    initial = fit()
    again = fit()
    assert set(initial) == {"single", "ema"}
    for name, item in initial.items():
        np.testing.assert_array_equal(
            predict(item.model, feats, TEST)["mu"], predict(again[name].model, feats, TEST)["mu"]
        )
    with pytest.raises(ValueError, match="contract"):
        fit("b")
    (tmp_path / "single.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        fit()
    with pytest.raises(ValueError, match="Leakage"):
        fit_student(bundle, feats, TRAIN, TRAIN[-3:], CONFIG, FIT, targets, seed=1, device=DEVICE)


def test_lto_unknown_lineage_is_not_an_untrained_signal(bundle):
    original = bundle.lineage_onehot.copy()
    fit = TRAIN[TRAIN % 4 != 3]
    features = fold_features(bundle, fit, np.arange(6))
    assert features.scaler["lineage_seen"].tolist() == [True, True, True, False]
    left = int(features.scaler["block_sizes"][:3].sum())
    assert not features.x[:, left + 3].any()
    assert not features.available[3::4, 3].any()
    assert features.available[fit, 3].all()
    np.testing.assert_array_equal(bundle.lineage_onehot, original)


def test_anymodal_nested_training(bundle, targets):
    f = fold_features(bundle, TRAIN, np.arange(6))
    fit = fit_student(
        bundle,
        f,
        TRAIN,
        STOP,
        CONFIG,
        replace(FIT, anymodal=True, svd_init=True),
        targets,
        seed=6,
        device=DEVICE,
    )["single"]
    pred = [predict(fit.model, f, TEST, flags) for flags in VIEWS.values()]
    assert all(np.isfinite(item["mu"]).all() for item in pred)
    assert (pred[1]["sigma"] > pred[0]["sigma"]).all()
    assert (pred[4]["sigma"] > pred[3]["sigma"]).all()
    assert np.all(pred[4]["mu"] == pred[4]["mu"][0])


def test_self_kd_group_isolation(bundle):
    args = (TRAIN, np.arange(6), CONFIG, replace(FIT, epochs=1))
    base = self_kd(bundle, *args, seed=32, device=DEVICE)
    y = bundle.y_matrix.copy()
    y[:2] += 1.0
    altered = self_kd(replace(bundle, y_matrix=y), *args, seed=32, device=DEVICE)
    for key in base:
        np.testing.assert_array_equal(base[key][:2], altered[key][:2])
    assert not np.array_equal(base["profile_mean"], altered["profile_mean"])


def test_test_perturbation_all_fitted_state_unchanged(bundle, targets):
    from kite_drp.v2.distill.calibration import fit_calibration

    def fitted(b):
        panel = select_sentinel(
            b.ge,
            TRAIN,
            6,
            "attr",
            ge_genes=b.ge_genes,
            oof_pred_super=targets["oof_pred_super"],
            drug_ref_mean=targets["profile_mean"],
            drug_ref_std=targets["profile_std"],
        )
        feats = fold_features(b, TRAIN, panel.indices)
        runs = fit_student(b, feats, TRAIN, STOP, CONFIG, FIT, targets, seed=896, device=DEVICE)
        best = max(runs.values(), key=lambda item: item.val["per_drug_scc"])
        pred = predict(best.model, feats, CAL)
        cal = fit_calibration(
            b.y_matrix[CAL],
            b.obs_mask[CAL],
            pred["mu"],
            pred["sigma"],
            np.asarray(b.cell_source_groups)[CAL],
        )
        low = np.column_stack((feats.x[:, :-6], b.ge[:, panel.indices]))
        imputer = fit_classical_imputation(
            low, b.ge, b.y_matrix, b.obs_mask, TRAIN, observed_gene_idx=panel.indices
        )
        state = {k: v.detach().numpy().tobytes() for k, v in best.model.state_dict().items()}
        return (
            panel.to_dict(),
            {k: v.tobytes() for k, v in feats.scaler.items()},
            best.kind,
            best.epoch,
            best.val,
            state,
            cal.to_dict(),
            {k: np.asarray(v).tobytes() for k, v in imputer.state_dict().items()},
        )

    def poison(x):
        y = x.copy()
        y[TEST] += 999
        return y

    perturbed = replace(
        bundle,
        **{
            key: poison(getattr(bundle, key))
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
    assert fitted(bundle) == fitted(perturbed)


def test_scoring_and_atomic_metadata(bundle, tmp_path):
    b = bundle
    refs = _drug_stats(b.y_matrix, b.obs_mask, TRAIN)
    pred = np.full_like(b.y_matrix[TEST], 0.4)
    stats = score_matrix(b.y_matrix[TEST], b.obs_mask[TEST], pred, refs, pred)
    assert "within_drug_err_unc_spearman" in stats
    assert all(prefix + "_centered_ndcg5" in stats for prefix in ("mean", "z"))
    assert stats["n_constant_pred_drugs"] == CONFIG.n_drugs
    marker = tmp_path / "record.json"
    key = digest({"demo": 1})
    publish(marker, {"contract": key, "stats": stats}, [])
    assert restore(marker, key)["stats"] == stats
    marker.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Damaged"):
        restore(marker)


@pytest.mark.parametrize(
    ("variant", "condition"),
    [
        ("S0_Lite", "distill"),
        ("S0_Lite", "self_kd"),
        ("S0_Lite", "imputation"),
        ("S1_32_Lite", "scratch"),
        ("S1_32_Lite", "shuffled"),
        ("S3_AnyModal_Lite", "distill"),
    ],
)
def test_fold_runner_saves_raw_calibrated_and_resumes(
    bundle, targets, tmp_path, variant, condition, monkeypatch
):
    from types import SimpleNamespace

    from kite_drp.v2.distill.assets import Experiment
    from kite_drp.v2.distill.protocol import Run
    from kite_drp.v2.distill.runner import FoldRun, run_one, test_scores
    from kite_drp.v2.teachers.data_bridge import FoldSplit

    rng = np.random.default_rng(14)
    b = replace(
        bundle, ge=rng.normal(size=(80, 144)).astype("f"), ge_genes=[f"g{i}" for i in range(144)]
    )
    fold = FoldSplit("p1_lco", 0, 1, TRAIN, np.r_[STOP, CAL], TEST, "p1_lco_s0_f1", "split")
    exp = Experiment(
        SimpleNamespace(bundle=b, canonical_source_groups=b.cell_source_groups),
        [fold],
        {"inputs": "toy"},
        tmp_path / "unused.json",
        "toy",
    )
    ctx = FoldRun(exp, fold, tmp_path, DEVICE, {"strict": targets}, {"strict": "toy"})
    run = Run(
        variant,
        condition=condition,
        loss="scratch" if condition == "scratch" else "response",
        epochs=1,
        seeds=2 if variant == "S3_AnyModal_Lite" else 1,
        ema=variant == "S3_AnyModal_Lite",
    )
    meta = run_one(ctx, run)
    assert "test" not in meta and meta["train_count"] == len(TRAIN)
    assert meta == run_one(ctx, run)
    path = ctx.root / run.slug / "student.pred.npz"
    with np.load(path) as arrays:
        scored = test_scores(ctx, meta, arrays)
        assert not set(arrays["stop_idx"]) & set(arrays["cal_idx"])
        assert set(np.r_[arrays["stop_idx"], arrays["cal_idx"]]) == set(np.r_[CAL, STOP])
        assert scored["primary"]["n_drugs_eval"] == 12
        if condition != "imputation":
            assert arrays["test_sigma_cal"].shape == arrays["test_sigma"].shape
            assert "picp_90_raw" in scored["primary"]
        if run.ema:
            assert set(scored["averaging"]) == {"ensemble", "ema", "seed0"}
            assert set(scored["views"]) == set(VIEWS)
            assert scored["views"]["V4"]["n_constant_pred_drugs"] == 12
    path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        run_one(ctx, run)
