"""Fit, select and checkpoint one outer fold. Test scoring is a separate operation."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from kite_drp.v2.distill.assets import (
    Experiment,
    digest,
    publish,
    restore,
    score_matrix,
    write_arrays,
)
from kite_drp.v2.distill.calibration import fit_calibration, validation_groups
from kite_drp.v2.distill.imputation import fit_classical_imputation
from kite_drp.v2.distill.losses import BatchLoss, recipe
from kite_drp.v2.distill.protocol import SEEDS, Run
from kite_drp.v2.distill.trainer import (
    CALIBRATION_VIEWS,
    VIEWS,
    Features,
    FitConfig,
    Fitted,
    fit_or_restore,
    fold_features,
    missing_count,
    predict,
    self_kd,
)
from kite_drp.v2.metrics import regression_calibration_metrics
from kite_drp.v2.models.deploy import audit_deployment
from kite_drp.v2.models.sentinel import SentinelConfig, reference_indices, select_sentinel
from kite_drp.v2.models.student import StudentConfig
from kite_drp.v2.teachers import write_summary
from kite_drp.v2.teachers.data_bridge import FoldSplit

type Arrays = dict[str, np.ndarray]


@dataclass(frozen=True)
class FoldRun:
    experiment: Experiment
    fold: FoldSplit
    out: Path
    device: torch.device
    teachers: dict[str, Arrays]
    hashes: dict[str, str]
    selector_config: SentinelConfig = SentinelConfig()

    @property
    def root(self):
        return self.out / "runs" / self.fold.fold_name

    def model(self, run: Run) -> StudentConfig:
        b = self.experiment.assets.bundle
        teacher = self.teachers[run.teacher]
        return StudentConfig(
            rna_dim=run.k,
            capacity=run.capacity,
            interaction=run.interaction,
            d=run.width,
            layers=run.depth,
            n_drugs=len(b.drug_ids),
            mut_dim=b.panel_mu.shape[1],
            cna_dim=b.panel_cna.shape[1],
            tmb_dim=b.mut_burden.shape[1],
            lin_dim=b.lineage_onehot.shape[1],
            n_hallmark=teacher["hallmark_train"].shape[1],
            n_crispr=teacher["crispr_train"].shape[1],
            latent_dim=teacher["oof_cell_latent"].shape[1],
        )

    def signature(self, run: Run) -> str:
        return digest(
            {
                "code": self.experiment.code,
                "inputs": self.experiment.signatures,
                "teacher": self.hashes[run.teacher],
                "fold": self.fold.fold_name,
                "split": self.fold.split_sha256,
                "config": asdict(run),
                "selector": asdict(self.selector_config),
                "student_seeds": SEEDS[: run.seeds],
            }
        )

    def panel(self, run: Run) -> dict:
        if not run.k:
            return {"method": "dna", "indices": [], "genes": []}
        b = self.experiment.assets.bundle
        if run.tier == "S2_L1000":
            idx = reference_indices(b.ge_genes, self.experiment.panels, "l1000")
            if len(idx) != run.k:
                raise ValueError("L1000 budget mismatch")
            return {
                "method": "l1000",
                "indices": idx.tolist(),
                "genes": [b.ge_genes[i] for i in idx],
            }
        train = self.fold.train_idx
        signal = self.teachers[run.teacher]
        proxy = run.selector in ("surrogate", "stg")
        key = digest(
            [
                self.experiment.code,
                self.experiment.signatures,
                self.fold.fold_name,
                self.hashes[run.teacher],
                run.selector,
                run.k,
                run.panel_seed,
                asdict(self.selector_config),
                asdict(run) if proxy else None,
            ]
        )
        path = self.root / "panels" / f"{run.selector}_{run.k}_{key[:16]}.json"
        if path.is_file():
            return restore(path, key)["panel"]
        loss = dna = None
        if proxy:
            dna = fold_features(b, train, np.array([], dtype=int)).x
            loss = BatchLoss(
                b.y_matrix[train],
                b.obs_mask[train],
                signal["drug_ref_std"],
                signal,
                recipe(run.loss),
                self.device,
            )
        panel = select_sentinel(
            b.ge,
            train,
            run.k,
            run.selector,
            ge_genes=b.ge_genes,
            panels=self.experiment.panels,
            oof_pred_super=signal["oof_pred_super"],
            drug_ref_mean=signal["profile_mean"],
            drug_ref_std=signal["profile_std"],
            dna=dna,
            source_groups=b.cell_source_groups,
            proxy_loss=loss,
            proxy_drug_mean=signal["drug_ref_mean"],
            student_config=self.model(run),
            config=self.selector_config,
            seed=run.panel_seed,
            device=self.device,
        ).to_dict()
        publish(path, {"contract": key, "panel": panel}, [])
        return panel


def _calibrate(item: Fitted, b, feats: Features, cal: np.ndarray, anymodal: bool):
    views = list(CALIBRATION_VIEWS.values()) if anymodal else [VIEWS["V0"]]
    idx = np.tile(cal, len(views))
    pred = [predict(item.model, feats, cal, v) for v in views]
    return fit_calibration(
        b.y_matrix[idx],
        b.obs_mask[idx],
        np.vstack([p["mu"] for p in pred]),
        np.vstack([p["sigma"] for p in pred]),
        np.asarray(b.cell_source_groups)[idx],
        missing_counts=np.repeat([missing_count(v) for v in views], len(cal)),
    )


def _neural(
    ctx: FoldRun,
    run: Run,
    features: Features,
    genes: np.ndarray,
    folder: Path,
    contract: str,
    stop: np.ndarray,
    cal: np.ndarray,
) -> tuple[dict, Arrays, list[Path]]:
    b = ctx.experiment.assets.bundle
    f = ctx.fold
    train = f.train_idx
    cfg = FitConfig(
        loss=run.loss,
        epochs=run.epochs,
        ema=run.ema,
        svd_init=run.init == "svd",
        anymodal=run.tier == "S3_AnyModal",
    )
    net = ctx.model(run)
    targets = ctx.teachers[run.teacher] if run.condition != "scratch" else None
    if run.condition == "self_kd":
        targets = self_kd(
            b,
            train,
            genes,
            net,
            cfg,
            seed=119,
            device=ctx.device,
            path=folder / "self_kd",
            contract=contract,
        )
    candidates = []
    files = []
    for seed in SEEDS[: run.seeds]:
        sub = folder / f"seed_{seed}"
        options = fit_or_restore(
            b,
            features,
            train,
            stop,
            net,
            cfg,
            targets,
            path=sub,
            contract=contract,
            seed=seed,
            device=ctx.device,
            shuffle=run.condition == "shuffled",
        )
        candidates.extend(options.values())
        files.extend([sub / "completed.json", *(sub / f"{name}.pt" for name in options)])
    best = max(
        candidates, key=lambda item: (item.val["per_drug_scc"], item.val["z_centered_ndcg5"])
    )
    calibration = _calibrate(best, b, features, cal, cfg.anymodal)
    write_summary(folder / "calibration.json", calibration.to_dict())
    files.append(folder / "calibration.json")
    record = {
        "student": asdict(net),
        "training": asdict(cfg),
        "selection": "validation_only",
        "validation": best.val,
        "selected_seed": best.seed,
        "selected_kind": best.kind,
        "selected_epoch": best.epoch,
        "checkpoint": f"seed_{best.seed}/{best.kind}.pt",
        "replicates": [
            {"seed": r.seed, "kind": r.kind, "epoch": r.epoch, "validation": r.val}
            for r in candidates
        ],
    }
    # Pareto scans include intentionally over-budget candidates. Never promote them.
    if run.width is None and run.condition == "distill":
        audit = audit_deployment(
            best.model,
            features.x[train],
            features.available[train],
            features.mask[train],
            max_samples=16,
        )
    else:
        params = best.model.count_deploy_params()
        audit = {"deploy_params": params, "est_int8_mb": params / 1e6, "budget_passed": None}
    record["deployment"] = audit
    arrays = {}
    for part, idx in (("val", f.val_idx), ("test", f.test_idx)):
        out = predict(best.model, features, idx)
        for k, v in out.items():
            arrays[f"{part}_{k}"] = v
        arrays[f"{part}_sigma_cal"] = calibration.apply(out["sigma"]).astype("f")
        if cfg.anymodal:
            for label, flags in VIEWS.items():
                p = predict(best.model, features, idx, flags)
                key = f"{part}_{label}_"
                arrays[key + "mu"] = p["mu"]
                arrays[key + "sigma"] = p["sigma"]
                arrays[key + "sigma_cal"] = calibration.apply(
                    p["sigma"], missing_count(flags)
                ).astype("f")
        # Ensemble predictions never inherit the single-weight budget.
        singles = [r for r in candidates if r.kind == "single"]
        if len(singles) > 1:
            members = [predict(r.model, features, idx) for r in singles]
            mu = np.mean([p["mu"] for p in members], axis=0)
            var = np.mean([p["sigma"] ** 2 + (p["mu"] - mu) ** 2 for p in members], axis=0)
            arrays[part + "_ensemble_mu"] = mu
            arrays[part + "_ensemble_sigma"] = np.sqrt(var)
            arrays[part + "_seed0_mu"] = members[0]["mu"]
        if run.ema:
            ema = next(r for r in candidates if r.kind == "ema")
            arrays[part + "_ema_mu"] = predict(ema.model, features, idx)["mu"]
    if run.ema:
        refs = ctx.teachers[run.teacher]
        positions = np.flatnonzero(np.isin(f.val_idx, stop))
        record["validation_by_average"] = {
            k: score_matrix(
                b.y_matrix[f.val_idx[positions]],
                b.obs_mask[f.val_idx[positions]],
                arrays["val_" + k + "_mu"][positions],
                (refs["drug_ref_mean"], refs["drug_ref_std"]),
            )
            for k in ("seed0", "ema", "ensemble")
            if "val_" + k + "_mu" in arrays
        }
    return record, arrays, files


def run_one(ctx: FoldRun, run: Run) -> dict:
    start = perf_counter()
    folder = ctx.root / run.slug
    marker = folder / "metrics.json"
    key = ctx.signature(run)
    if marker.exists():
        return restore(marker, key)
    b, f = ctx.experiment.assets.bundle, ctx.fold
    stop, cal = validation_groups(
        f.val_idx,
        ctx.experiment.assets.canonical_source_groups,
        seed=1543 + f.fold_id + 100 * f.seed,
    )
    panel = ctx.panel(run)
    genes = np.asarray(panel["indices"], dtype=np.int64)
    features = fold_features(b, f.train_idx, genes)
    if run.condition == "imputation":
        low = features.x
        if len(genes):
            low = np.column_stack((low[:, : -len(genes)], b.ge[:, genes]))
        imputer = fit_classical_imputation(
            low, b.ge, b.y_matrix, b.obs_mask, f.train_idx, observed_gene_idx=genes
        )
        arrays = {
            "val_mu": imputer.predict(low[f.val_idx]),
            "test_mu": imputer.predict(low[f.test_idx]),
        }
        state = {
            k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
            for k, v in imputer.state_dict().items()
        }
        meta = {"two_stage_ridge": True, "imputation_state_sha256": state, "deployment": {}}
        files = []
    else:
        meta, arrays, files = _neural(ctx, run, features, genes, folder, key, stop, cal)
    write_summary(folder / "panel.json", panel)
    write_arrays(folder / "scaler.npz", **features.scaler)
    arrays.update(
        val_idx=f.val_idx,
        test_idx=f.test_idx,
        stop_idx=stop,
        cal_idx=cal,
        drug_ids=np.asarray(b.drug_ids),
    )
    write_arrays(folder / "student.pred.npz", **arrays)
    files.extend([folder / "student.pred.npz", folder / "scaler.npz", folder / "panel.json"])
    record = publish(
        marker,
        {
            "contract": key,
            "code": ctx.experiment.code,
            "fold": f.fold_name,
            "protocol": f.protocol,
            "spec": asdict(run),
            "slug": run.slug,
            "input_hash": digest(ctx.experiment.signatures),
            "teacher_sha256": ctx.hashes[run.teacher],
            "split_sha256": f.split_sha256,
            "train_count": len(f.train_idx),
            "stop_count": len(stop),
            "cal_count": len(cal),
            "elapsed_s": perf_counter() - start,
            **meta,
        },
        files,
    )
    print(f"[fit] {f.fold_name} {run.slug} {record['elapsed_s']:.1f}s", flush=True)
    return record


def test_scores(ctx: FoldRun, meta: dict, arrays) -> dict:
    """Evaluate already frozen predictions. No training or selection functions are called."""
    b = ctx.experiment.assets.bundle
    idx = ctx.fold.test_idx
    if not np.array_equal(arrays["test_idx"], idx) or not np.array_equal(
        arrays["drug_ids"], b.drug_ids
    ):
        raise ValueError("Prediction ID order mismatch")
    t = ctx.teachers[meta["spec"]["teacher"]]
    refs = (t["drug_ref_mean"], t["drug_ref_std"])
    y, obs = b.y_matrix[idx], b.obs_mask[idx]

    def measure(prefix):
        mu = arrays[prefix + "mu"]
        if prefix + "sigma_cal" not in arrays:
            return score_matrix(y, obs, mu, refs)
        raw, cal = arrays[prefix + "sigma"], arrays[prefix + "sigma_cal"]
        summary = score_matrix(y, obs, mu, refs, cal)
        uncal = regression_calibration_metrics(
            np.where(obs, y, np.nan), mu, raw, min_cells_per_drug=10 if len(y) >= 10 else 2
        )
        summary.update({f"{key}_raw": v for key, v in uncal.items()})
        summary.update(mean_sigma_raw=float(raw.mean()), mean_sigma_cal=float(cal.mean()))
        return summary

    return {
        "primary": {**measure("test_"), **meta["deployment"]},
        "views": {v: measure("test_" + v + "_") for v in VIEWS if f"test_{v}_mu" in arrays},
        "averaging": {
            k: measure("test_" + k + "_")
            for k in ("seed0", "ensemble", "ema")
            if f"test_{k}_mu" in arrays
        },
    }
