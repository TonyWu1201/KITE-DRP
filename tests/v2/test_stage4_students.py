"""CPU student contracts. Synthetic rows test mechanics, never predictive performance."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.models import StudentConfig, StudentNet
from kite_drp.v2.models.deploy import audit_deployment
from kite_drp.v2.models.student import new_drug_features

SMALL = StudentConfig(
    mut_dim=3,
    cna_dim=4,
    lin_dim=2,
    rna_dim=5,
    d=16,
    layers=1,
    n_drugs=8,
    n_hallmark=4,
    n_crispr=7,
    latent_dim=6,
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("interaction", ["bilinear64", "bilinear128", "gated128"])
def test_student_heads_and_gradients(interaction: str) -> None:
    cfg = replace(SMALL, interaction=interaction)
    ref = np.linspace(0, 1, cfg.n_drugs, dtype=np.float32)
    model = StudentNet(cfg, ref)
    assert torch.equal(model.core.drug_head.bias, torch.from_numpy(ref))
    x = torch.randn(6, cfg.input_dim, requires_grad=True)
    pred = model(x)
    expected = {
        "mu": cfg.n_drugs,
        "sigma": cfg.n_drugs,
        "h": cfg.width,
        "z": cfg.drug_dim,
        "hallmark": cfg.n_hallmark,
        "crispr": cfg.n_crispr,
        "aligned": cfg.latent_dim,
    }
    assert {key: t.shape for key, t in pred.items()} == {
        key: (6, width) for key, width in expected.items()
    }
    assert (pred["sigma"] > 0).all()
    pred["mu"].square().mean().backward()
    # Soft pathway injection participates in the deployed response. None of
    # the train-only heads can influence it, including the optional LDO head.
    assert model.core.hallmark.weight.grad.abs().sum() > 0
    assert model.rna_weight.grad.abs().sum() > 0
    assert model.rna_weight.shape == (64, cfg.rna_dim)
    assert x.grad[:, -cfg.rna_dim :].abs().sum() > 0
    for branch in [model.crispr_head, model.align_projector, model.new_drug]:
        assert all(t.grad is None for t in branch.parameters())
    if interaction == "gated128":
        assert model.core.residual.weight.grad.abs().sum() > 0
    else:
        assert not hasattr(model.core, "residual")


def test_fold_specific_drug_initialization_and_validation() -> None:
    table = np.random.default_rng(6).normal(size=(SMALL.n_drugs, SMALL.latent_dim))
    copy = table.copy()
    w = StudentNet(SMALL, drug_lookup_table=table).core.drug_head.weight.detach().numpy()
    np.testing.assert_array_equal(table, copy)
    centered = table - table.mean(0)
    target = centered @ centered.T
    np.testing.assert_allclose(w @ w.T / np.sum(w**2), target / np.trace(target), atol=1e-6)
    assert np.sqrt(np.mean(w**2)) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="training mean"):
        StudentNet(SMALL, np.full(SMALL.n_drugs, np.nan))
    for bad in [table[:-1], np.full_like(table, np.inf), np.ones_like(table)]:
        with pytest.raises(ValueError, match="lookup"):
            StudentNet(SMALL, drug_lookup_table=bad)
    for kwargs in [{"rna_dim": -1}, {"d": 0}, {"interaction": "bad"}, {"capacity": "big"}]:
        with pytest.raises(ValueError):
            replace(SMALL, **kwargs)


def test_s0_ignores_dummy_rna_flag_and_validates_shapes() -> None:
    cfg = replace(SMALL, rna_dim=0)
    model = StudentNet(cfg).eval()
    x = torch.randn(3, cfg.input_dim)
    a = torch.ones(3, 5)
    a[:, -1] = 0
    expected, actual = model(x), model(x, a)
    for key in expected:
        assert torch.equal(expected[key], actual[key])
    with pytest.raises(ValueError, match="S0"):
        _ = model.rna_weight
    with pytest.raises(ValueError, match="packed"):
        model(x[:, :-1])
    with pytest.raises(ValueError, match="availability"):
        model(x, a[:, :-1])
    with pytest.raises(ValueError, match="feature mask"):
        model(x, a, x[:, :-1])


def test_monotone_sigma_on_every_nested_mask_pair() -> None:
    model = StudentNet(SMALL)
    x = torch.randn(1, SMALL.input_dim).repeat(32, 1)
    masks = torch.tensor(list(product((0, 1), repeat=5)), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    # Exercise the learned coefficients and preserve monotonicity after updates.
    for _ in range(2):
        scale = model(x, masks)["sigma"]
        opt.zero_grad()
        (scale - torch.rand_like(scale)).square().mean().backward()
        opt.step()
    sigma = model.eval()(x, masks)["sigma"]
    more_missing = (masks[:, None] <= masks[None, :]).all(2)
    more_missing.fill_diagonal_(False)
    assert ((sigma[:, None] - sigma[None, :])[more_missing] > 0).all()
    cut = torch.arange(SMALL.input_dim + 1)[:, None]
    partial = torch.arange(SMALL.input_dim)[None, :] >= cut
    sigma = model(x[: len(partial)], feature_mask=partial)["sigma"]
    assert ((sigma[1:] - sigma[:-1]) >= 0).all()


def test_masked_inputs_unknown_lineage_and_null_prior() -> None:
    model = StudentNet(SMALL).eval()
    x = torch.randn(4, SMALL.input_dim, requires_grad=True)
    a = torch.ones(4, 5)
    a[:, 4] = 0
    f = torch.ones_like(x)
    f[:, 0] = 0
    changed = x.detach().clone()
    changed[:, -SMALL.rna_dim :] = 1e20
    changed[:, 0] = float("nan")
    base = model(x, a, f)
    altered = model(changed, a, f)
    for key in base:
        assert torch.equal(base[key], altered[key])
    (base["mu"] + base["sigma"]).sum().backward()
    assert torch.count_nonzero(x.grad[:, 0]) == 0
    assert torch.count_nonzero(x.grad[:, -SMALL.rna_dim :]) == 0

    lineage = sum(SMALL.block_dims[:3])
    unknown = x.detach().clone()
    unknown[:, lineage : lineage + SMALL.lin_dim] = 0
    known_flag = model(unknown)
    explicit_a = torch.ones_like(a)
    explicit_a[:, 3] = 0
    unknown_flag = model(x, explicit_a)
    for key in known_flag:
        assert torch.equal(known_flag[key], unknown_flag[key])
    null = model(x, torch.zeros_like(a))
    nonfinite = model(torch.full_like(x, float("nan")))
    for key in null:
        assert torch.isfinite(null[key]).all()
        assert torch.equal(null[key], nonfinite[key])
        torch.testing.assert_close(null[key], null[key][:1].expand_as(null[key]))


@pytest.mark.parametrize("capacity", ["lite", "standard"])
@pytest.mark.parametrize("rna", [0, 32, 64, 128, 256, 944])
def test_deployment_contracts(capacity: str, rna: int) -> None:
    cfg = StudentConfig(capacity=capacity, rna_dim=rna)
    model = StudentNet(cfg).eval()
    deployed = model.export_deploy_model()
    count = sum(t.numel() for t in deployed.parameters())
    assert count == model.count_deploy_params() <= cfg.deploy_limits[0]
    assert not any(isinstance(layer, nn.Dropout) for layer in deployed.modules())
    assert not any(p.requires_grad for p in deployed.parameters())
    assert all(p.requires_grad for p in model.parameters())
    assert all(
        forbidden not in name
        for name in deployed.state_dict()
        for forbidden in ("teacher", "projector", "crispr", "new_drug", "selector")
    )
    x = torch.randn(3, cfg.input_dim)
    a, f = torch.ones(3, 5), torch.ones_like(x)
    a[0, :] = 0
    f[1, :100] = 0
    expected = model(x, a, f)
    for key, result in zip(("mu", "sigma", "hallmark"), deployed(x, a, f), strict=True):
        assert torch.equal(result, expected[key])


def test_countsketch_dti_train_only_and_optional_new_drug_head() -> None:
    rng = np.random.default_rng(19)
    morgan = rng.integers(0, 2, size=(7, 128))
    targets = rng.normal(size=(7, 48))
    train = np.array([0, 3, 5, 6])
    features = new_drug_features(morgan, targets, train)
    assert features.shape == (7, 288)
    altered = targets.copy()
    altered[1] *= 1e6
    other = new_drug_features(morgan, altered, train)
    np.testing.assert_array_equal(features[train], other[train])
    np.testing.assert_array_equal(features[:, :256], other[:, :256])
    assert np.any(features[1, 256:] != other[1, 256:])
    model = StudentNet(SMALL)
    y = model.predict_new_drugs(torch.randn(3, SMALL.input_dim), torch.from_numpy(features))
    assert y.shape == (3, len(morgan))
    y.mean().backward()
    assert all(t.grad is not None for t in model.new_drug.parameters())
    assert model.core.drug_head.weight.grad is None
    with pytest.raises(ValueError, match="training drug"):
        new_drug_features(morgan, targets, np.array([-1]))


@pytest.mark.parametrize(
    "capacity,rna", [("lite", 0), ("lite", 128), ("lite", 944), ("standard", 944)]
)
def test_onnx_static_and_actual_int8(tmp_path: Path, capacity: str, rna: int) -> None:
    torch.manual_seed(20261219)
    cfg = StudentConfig(capacity=capacity, rna_dim=rna)
    model = StudentNet(cfg, torch.full((cfg.n_drugs,), 0.3))
    x = torch.randn(6, cfg.input_dim)
    a = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
            [1, 0, 0, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
        ]
    )
    f = torch.ones_like(x)
    f[5, :220] = 0
    x[5, :220] = float("nan")
    audit = audit_deployment(model, x.numpy(), a, f, out_dir=tmp_path)
    assert model.training and not model.core.scale.frozen
    assert audit["opset"] == 17
    assert audit["n_calibration"] == 6
    assert audit["deploy_params"] == model.count_deploy_params()
    assert audit["fp32_max_abs_error"] < 1e-5
    assert 0 < audit["int8_bytes"] <= cfg.deploy_limits[1]
    assert audit["budget_passed"]
    assert json.loads((tmp_path / "deployment.json").read_text(encoding="utf-8")) == audit
    for dtype in ("fp32", "int8"):
        path = tmp_path / f"student.{dtype}.onnx"
        assert path.stat().st_size == audit[f"{dtype}_bytes"]
        assert sha256_file(path) == audit[f"{dtype}_sha256"]
    with pytest.raises(ValueError, match="calibration"):
        audit_deployment(model, x[:0])
