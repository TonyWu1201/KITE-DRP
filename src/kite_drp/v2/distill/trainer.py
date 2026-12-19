"""Fold-local, validation-only student training. Test rows are scored by the runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from kite_drp.v2.contracts import assert_disjoint_sets
from kite_drp.v2.distill.assets import digest, publish, restore
from kite_drp.v2.distill.losses import BatchLoss, recipe
from kite_drp.v2.metrics import MatrixValidationScorer
from kite_drp.v2.models.student import StudentConfig, StudentNet
from kite_drp.v2.phase0_probe import _drug_stats
from kite_drp.v2.student_inputs import V2DatasetBundle
from kite_drp.v2.teachers import atomic_output

# MUT, CNA, TMB, LIN, RNA. LIN is clinical context, not a molecular assay.
VIEWS = {
    "V0": (1, 1, 1, 1, 1),
    "V1": (1, 1, 1, 1, 0),
    "V2": (1, 0, 0, 1, 0),
    "V3": (0, 0, 0, 1, 1),
    "V4": (0, 0, 0, 0, 0),
}
CALIBRATION_VIEWS = {**VIEWS, "missing_two": (1, 0, 1, 1, 0)}
TRAIN_VIEWS = (
    *CALIBRATION_VIEWS.values(),
    (0, 1, 1, 1, 1),
    (0, 0, 1, 1, 1),
    (1, 1, 1, 0, 1),
    (1, 1, 1, 0, 0),
    (0, 0, 0, 0, 1),
    (1, 0, 1, 0, 0),
)


def missing_count(flags: tuple[int, ...]) -> int:
    return 4 - sum(flags[i] for i in (0, 1, 2, 4))


@dataclass(frozen=True)
class Features:
    x: np.ndarray
    available: np.ndarray
    mask: np.ndarray
    scaler: dict[str, np.ndarray]


def fold_features(b: V2DatasetBundle, train: np.ndarray, genes: np.ndarray) -> Features:
    """Fit all moments and clipping bounds only on the fold's observed training features."""
    if len(np.unique(train)) != len(train) or len(train) < 2:
        raise ValueError("Invalid training set")
    if (
        genes.ndim != 1
        or len(np.unique(genes)) != len(genes)
        or np.any(genes < 0)
        or np.any(genes >= b.ge.shape[1])
    ):
        raise ValueError("Invalid RNA panel")
    # A category never observed by this model has an untrained column.
    # Route it through the unknown-lineage fallback, including LTO and Self-KD.
    lin = b.lineage_onehot
    seen = (np.isfinite(lin[train]) & (lin[train] != 0)).any(axis=0)
    lineage = np.where(seen, lin, 0.0)
    blocks = (b.panel_mu, b.panel_cna, b.mut_burden, lineage, b.ge[:, genes])
    bounds = np.nanquantile(b.panel_cna[train], (0.01, 0.99))
    if not np.isfinite(bounds).all():
        raise ValueError("Missing all training CNA values")
    xs, masks, means, scales, avail = [], [], [], [], []
    for i, block in enumerate(blocks):
        raw = np.asarray(block, dtype=np.float32)
        valid = np.isfinite(raw)
        if i == 1:
            raw = raw.clip(*bounds).astype(np.float32)
        if i in (1, 2, 4):
            tr = np.where(valid[train], raw[train], 0.0).astype(np.float64)
            count = valid[train].sum(axis=0)
            mean = tr.sum(0) / count.clip(1)
            resid = np.where(valid[train], tr - mean, 0.0)
            sd = np.sqrt((resid**2).sum(0) / (count - 1).clip(1))
            transformed = np.divide(
                raw - mean, sd, out=np.zeros_like(raw), where=valid & (sd > 1e-6)
            )
            valid &= count > 0
        else:
            mean, sd = np.zeros(raw.shape[1]), np.ones(raw.shape[1])
            transformed = np.where(valid, raw, 0.0)
        xs.append(transformed)
        masks.append(valid)
        means.append(mean)
        scales.append(sd)
        flag = valid.any(axis=1)
        if i == 3:
            flag &= np.abs(transformed).sum(1) > 0
        avail.append(flag)
    scaler = {
        "lineage_seen": seen,
        "mean": np.concatenate(means),
        "sd": np.concatenate(scales),
        "cna_bounds": bounds,
        "rna_indices": genes.copy(),
        "block_sizes": np.array([x.shape[1] for x in blocks]),
    }
    return Features(
        np.column_stack(xs).astype(np.float32),
        np.column_stack(avail).astype(np.float32),
        np.column_stack(masks).astype(np.float32),
        scaler,
    )


@dataclass(frozen=True)
class FitConfig:
    epochs: int = 220
    patience: int = 30
    batch_size: int = 64
    eval_every: int = 3
    lr: float = 0.0015
    weight_decay: float = 0.02
    ramp_epochs: int = 10
    ema: bool = False
    decay: float = 0.99
    loss: str = "response"
    anymodal: bool = False
    svd_init: bool = False
    scc_weight: float = 1.0

    def __post_init__(self) -> None:
        if min(self.epochs, self.patience, self.batch_size, self.eval_every, self.ramp_epochs) < 1:
            raise ValueError("Invalid training schedule")
        if not 0 <= self.scc_weight <= 1 or not 0 <= self.decay < 1 or self.lr <= 0:
            raise ValueError("Invalid selection weight, decay or learning rate")
        recipe(self.loss)


@dataclass
class Fitted:
    model: StudentNet
    epoch: int
    val: dict[str, float]
    seed: int
    kind: str


def _inputs(
    feats: Features, idx: np.ndarray, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    return tuple(
        torch.as_tensor(x[idx], device=device) for x in (feats.x, feats.available, feats.mask)
    )


@torch.no_grad()
def predict(
    model: StudentNet, feats: Features, idx: np.ndarray, view: tuple[int, ...] = VIEWS["V0"]
) -> dict[str, np.ndarray]:
    model.eval()
    dev = next(model.parameters()).device
    x, a, mask = _inputs(feats, idx, dev)
    out = model(x, a * a.new_tensor(view), mask)
    result = {k: out[k].float().cpu().numpy() for k in ("mu", "sigma", "hallmark", "crispr")}
    if any(not np.isfinite(v).all() for v in result.values()) or (result["sigma"] <= 0).any():
        raise ValueError("Non-finite student output or invalid predicted scale")
    return result


def _masked_step(
    model: StudentNet,
    x: Tensor,
    availability: Tensor,
    mask: Tensor,
    views: Tensor,
) -> tuple[dict[str, Tensor], Tensor]:
    """Sample random blocks and paired nested views, including a true empty patient."""
    n = len(x)
    device = x.device
    sampled = views[torch.randint(len(views), (n,), device=device)]
    random = (torch.rand(n, 5, device=device) > 0.35).float()
    p = torch.rand(n, 1, device=device)
    flags = torch.where(p < 0.45, 1.0, torch.where(p < 0.8, sampled, random))
    flags *= availability
    # Remove exactly one present block when possible. Ignore already empty rows.
    drop = (torch.rand_like(flags) + 2 * flags).argmax(1, keepdim=True)
    more = flags.scatter(1, drop, 0.0)
    out = model(x, flags, mask)
    sigma_more = model(x, more, mask)["sigma"]
    valid = (more.sum(1) < flags.sum(1)).float()
    violation = torch.relu(out["sigma"] + 0.001 - sigma_more).mean(1)
    return out, (valid * violation).sum() / valid.sum().clamp_min(1)


def fit_student(
    b: V2DatasetBundle,
    features: Features,
    train: np.ndarray,
    stop: np.ndarray,
    model_cfg: StudentConfig,
    cfg: FitConfig,
    teacher: dict[str, np.ndarray] | None,
    *,
    seed: int,
    device: torch.device,
    shuffle: bool = False,
) -> dict[str, Fitted]:
    """Fit 100% of train. Neither calibration nor test indices are arguments."""
    groups = np.asarray(b.cell_source_groups)
    assert_disjoint_sets("training", groups[train], "early stopping", groups[stop])
    if features.x.shape[1] != model_cfg.input_dim:
        raise ValueError("Features do not match student architecture")
    if cfg.svd_init and teacher is None:
        raise ValueError("SVD initialization requires a teacher lookup")
    torch.manual_seed(seed)
    means, sd = _drug_stats(b.y_matrix, b.obs_mask, train)
    table = teacher["drug_lookup_table"] if cfg.svd_init else None
    model = StudentNet(model_cfg, means, table).to(device)
    loss = BatchLoss(
        b.y_matrix[train],
        b.obs_mask[train],
        sd,
        teacher,
        recipe(cfg.loss),
        device,
        shuffle_seed=seed + 99991 if shuffle else None,
    )
    x, avail, mask = _inputs(features, train, device)
    val_inputs = _inputs(features, stop, device)
    scorer = MatrixValidationScorer(
        b.y_matrix[stop],
        b.obs_mask[stop],
        means,
        sd,
        min_cells_per_drug=10 if len(stop) >= 10 else 2,
        min_drugs_per_cell=10 if len(means) >= 10 else 2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    views = x.new_tensor(TRAIN_VIEWS)
    models = {"single": model}
    if cfg.ema:
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.decay))
        models["ema"] = ema.module
    best = {}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for rows in torch.randperm(len(train), device=device).split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            inp = (x[rows], avail[rows], mask[rows])
            if cfg.anymodal:
                out, hinge = _masked_step(model, *inp, views)
            else:
                out, hinge = model(*inp), 0.0
            value = loss(out, rows, min(1.0, epoch / cfg.ramp_epochs)) + 0.1 * hinge
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            if cfg.ema:
                ema.update_parameters(model)
        scheduler.step()
        if epoch % cfg.eval_every and epoch != cfg.epochs:
            continue
        for kind, candidate in models.items():
            candidate.eval()
            with torch.no_grad():
                pred = candidate(*val_inputs)["mu"].cpu().numpy()
            result = scorer(pred)
            score = (
                cfg.scc_weight * result["per_drug_scc"]
                + (1 - cfg.scc_weight) * result["z_centered_ndcg5"]
            )
            if not np.isfinite(score):
                raise ValueError("Validation has no eligible groups or non-finite scores")
            if kind not in best or score > best[kind][0]:
                state = {k: v.detach().clone() for k, v in candidate.state_dict().items()}
                best[kind] = (score, epoch, result, state)
        if all(epoch - record[1] >= cfg.patience for record in best.values()):
            break
    result = {}
    for kind, candidate in models.items():
        _, ep, valid, state = best[kind]
        candidate.load_state_dict(state)
        result[kind] = Fitted(candidate.eval(), ep, valid, seed, kind)
    return result


def fit_or_restore(
    b: V2DatasetBundle,
    features: Features,
    train: np.ndarray,
    stop: np.ndarray,
    model_cfg: StudentConfig,
    cfg: FitConfig,
    teacher: dict[str, np.ndarray] | None,
    *,
    path: Path,
    contract: str,
    seed: int,
    device: torch.device,
    shuffle: bool = False,
) -> dict[str, Fitted]:
    """Resume at complete student seeds. No unverified pickle is ever loaded."""
    key = digest(
        [
            contract,
            seed,
            asdict(model_cfg),
            asdict(cfg),
            shuffle,
            train.tolist(),
            stop.tolist(),
            features.scaler["rna_indices"].tolist(),
        ]
    )
    marker = path / "completed.json"
    if marker.exists():
        meta = restore(marker, key)
        runs = {}
        for kind, row in meta["runs"].items():
            config = StudentConfig(**meta["model"])
            net = StudentNet(config)
            state = torch.load(path / f"{kind}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            runs[kind] = Fitted(net.to(device).eval(), row["epoch"], row["val"], seed, kind)
        return runs
    runs = fit_student(
        b, features, train, stop, model_cfg, cfg, teacher, seed=seed, device=device, shuffle=shuffle
    )
    files = []
    for kind, item in runs.items():
        file = path / f"{kind}.pt"
        with atomic_output(file) as stream:
            torch.save({k: v.detach().cpu() for k, v in item.model.state_dict().items()}, stream)
        files.append(file)
    publish(
        marker,
        {
            "contract": key,
            "seed": seed,
            "model": asdict(model_cfg),
            "training": asdict(cfg),
            "shuffle": shuffle,
            "runs": {k: {"epoch": r.epoch, "val": r.val} for k, r in runs.items()},
        },
        files,
    )
    return runs


def self_kd(
    b: V2DatasetBundle,
    train: np.ndarray,
    genes: np.ndarray,
    model_cfg: StudentConfig,
    cfg: FitConfig,
    *,
    seed: int,
    device: torch.device,
    n_folds: int = 5,
    path: Path | None = None,
    contract: str = "",
) -> dict[str, np.ndarray]:
    """Same measured panel, grouped cross-fitting. Refit scalers and stops per inner split."""
    groups = np.asarray(b.cell_source_groups)
    coverage = np.zeros(len(train), dtype=int)
    targets = {
        k: np.zeros_like(b.y_matrix[train])
        for k in ("oof_pred_super", "oof_std_super", "profile_mean", "profile_std")
    }
    inner_cfg = replace(cfg, loss="scratch", ema=False, svd_init=False)
    for i, (remaining, held) in enumerate(GroupKFold(n_folds).split(train, groups=groups[train])):
        candidates = train[remaining]
        sub, stop = next(
            GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + i).split(
                candidates, groups=groups[candidates]
            )
        )
        fit, val = candidates[sub], candidates[stop]
        feats = fold_features(b, fit, genes)
        args = (b, feats, fit, val, model_cfg, inner_cfg, None)
        if path is None:
            result = fit_student(*args, seed=seed + i, device=device)
        else:
            result = fit_or_restore(
                *args, path=path / f"inner_{i}", contract=contract, seed=seed + i, device=device
            )
        pred = predict(result["single"].model, feats, train[held])
        targets["oof_pred_super"][held] = pred["mu"]
        targets["oof_std_super"][held] = pred["sigma"]
        m, s = _drug_stats(b.y_matrix, b.obs_mask, fit)
        targets["profile_mean"][held] = m
        targets["profile_std"][held] = s
        coverage[held] += 1
    if not np.all(coverage == 1):
        raise ValueError("Self-KD requires exactly one held-out prediction per row")
    return targets
