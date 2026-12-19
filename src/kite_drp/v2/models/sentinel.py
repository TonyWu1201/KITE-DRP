"""Training-fold RNA panels, independent selection diagnostics and enrichment."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from scipy.linalg import solve
from scipy.stats import fisher_exact
from sklearn.model_selection import GroupKFold

from kite_drp.v2.metrics import benjamini_hochberg_fdr

if TYPE_CHECKING:
    from kite_drp.v2.models.student import StudentConfig


type ReferencePanels = Mapping[str, Any] | str | Path
type ProxyLoss = Callable[[dict[str, torch.Tensor], torch.Tensor, float], torch.Tensor]

_NAMES = {
    "distill-attr-mrmr": "attr",
    "student-matched-surrogate-mrmr": "surrogate",
    "stabilized-stg-2k": "stg",
    "random-k": "random",
    "hvg-k": "hvg",
    "l1000-sub-k": "l1000",
    "cosmic-oncokb-k": "cosmic",
    "cosmic-k": "cosmic",
    "oncokb": "cosmic",
}


@dataclass(frozen=True)
class SentinelConfig:
    """Fixed selector hyperparameters. No fit or stopping decision uses validation data."""

    pool_size: int = 2000
    min_expression: float = 0.1
    min_fraction: float = 0.05
    redundancy: float = 0.3
    ridge_alpha: float = 200.0
    epochs: int = 40
    batch_size: int = 64
    n_seeds: int = 3
    n_folds: int = 5
    lr: float = 1e-3
    group_l1: float = 1e-3
    stg_penalty: float = 0.1
    corr_penalty: float = 0.01
    candidate_pool: str = "all"

    def __post_init__(self) -> None:
        if not (1 <= self.pool_size <= 2000 and 0 <= self.min_fraction <= 1):
            raise ValueError("Invalid expression filter or candidate pool (limit 2000)")
        if self.n_seeds < 1 or self.n_folds < 2 or self.batch_size < 2 or self.epochs < 1:
            raise ValueError("Invalid proxy training schedule")
        if self.candidate_pool not in {"all", "l1000", "cosmic", "oncokb"}:
            raise ValueError("Invalid candidate_pool")
        if (
            not all(math.isfinite(v) for v in asdict(self).values() if isinstance(v, float))
            or min(self.lr, self.ridge_alpha) <= 0
            or min(self.redundancy, self.group_l1, self.stg_penalty, self.corr_penalty) < 0
        ):
            raise ValueError("Invalid selector regularization, learning rate or threshold")


@dataclass(frozen=True)
class SentinelPanel:
    """Sorted assay order plus the selector's ranking and provenance.

    scores and gate_frequency use the same order as indices and genes. run_indices
    holds each independent proxy's top K, in the original global GE coordinate system.
    """

    method: str
    indices: np.ndarray
    ranked_indices: np.ndarray
    genes: list[str]
    scores: np.ndarray
    pool_size: int
    pool_indices: np.ndarray | None
    seed: int
    config: SentinelConfig
    run_indices: np.ndarray | None = None
    gate_frequency: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            name: value.tolist() if isinstance(value, np.ndarray) else value
            for name, value in asdict(self).items()
        }


def reference_indices(ge_genes: Sequence[str], panels: ReferencePanels, name: str) -> np.ndarray:
    """Resolve the actual Stage 2 reference_gene_panels.json schema in GE order."""
    key = _NAMES.get(name.lower(), name.lower())
    if key not in {"l1000", "cosmic"}:
        raise ValueError(f"Unsupported reference panel: {name}")
    # The locked Stage 2 cancer prior is OncoKB. Never substitute HVG or MSK.
    source = "oncokb" if key == "cosmic" else "l1000"
    doc = (
        json.loads(Path(panels).read_text(encoding="utf-8"))
        if isinstance(panels, (str, Path))
        else panels
    )
    entry = doc.get(source, {})
    raw = entry.get("genes") if isinstance(entry, Mapping) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Missing or empty {source} reference panel")
    names = {str(g).strip().upper() for g in raw}
    genes = [str(g).strip().upper() for g in ge_genes]
    idx = np.array([i for i, gene in enumerate(genes) if gene in names], dtype=np.int64)
    if not len(idx) or entry.get("n_in_ge", len(idx)) != len(idx):
        raise ValueError(f"{source} panel coverage does not match the GE axis")
    return idx


def _valid_indices(idx: np.ndarray, n: int, name: str, minimum: int = 1) -> np.ndarray:
    idx = np.asarray(idx)
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or len(idx) < minimum
        or np.any(idx < 0)
        or np.any(idx >= n)
        or len(np.unique(idx)) != len(idx)
    ):
        raise ValueError(f"Invalid or duplicate {name}")
    return idx.astype(np.int64)


def _scale(values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ValueError("Non-finite feature importance")
    return (values - values.min()) / max(float(np.ptp(values)), 1e-12)


def _absolute_correlation(z: np.ndarray) -> np.ndarray:
    corr = np.abs(z.T @ z / (len(z) - 1)).clip(0, 1).astype(np.float32)
    np.fill_diagonal(corr, 0)
    return corr


def _mrmr(scores: np.ndarray, corr: np.ndarray, k: int, redundancy: float) -> np.ndarray:
    """Greedy MMR with stable ties, deferring exactly collinear duplicates."""
    relevance = _scale(scores)
    penalty = np.zeros_like(relevance)
    selected = np.empty(k, dtype=np.int64)
    for i in range(k):
        score = relevance - redundancy * penalty
        # A finite penalty alone may spend two slots on exactly the same signal.
        # Exhaust distinct candidates before using equivalent probes to fill K.
        equivalent = penalty >= 1 - 1e-6
        if redundancy > 0 and np.any(~equivalent & np.isfinite(score)):
            score[equivalent] = -np.inf
        winner = int(np.argmax(score))
        selected[i] = winner
        relevance[winner] = -np.inf
        np.maximum(penalty, corr[winner], out=penalty)
    return selected


def _profile(
    pred: np.ndarray | None, mean: np.ndarray | None, sd: np.ndarray | None, n: int
) -> np.ndarray:
    if pred is None or mean is None or sd is None:
        raise ValueError("Distillation selection requires aligned OOF predictions and drug refs")
    pred, mean, sd = (np.asarray(a, dtype=np.float64) for a in (pred, mean, sd))
    if pred.ndim != 2 or pred.shape[0] != n or not pred.shape[1]:
        raise ValueError("OOF predictions must contain only train_idx rows in the same order")
    allowed = {(pred.shape[1],), (1, pred.shape[1]), pred.shape}
    if (
        mean.shape not in allowed
        or sd.shape not in allowed
        or not all(np.isfinite(a).all() for a in (pred, mean, sd))
        or np.any(sd <= 0)
    ):
        raise ValueError("Invalid OOF drug statistics")
    return (pred - mean) / sd


def _attr(z: np.ndarray, profile: np.ndarray, alpha: float) -> np.ndarray:
    """Weighted output norm of the multi-output teacher-profile Ridge coefficients."""
    centered = profile - profile.mean(axis=0)
    signal = centered.std(axis=0, ddof=1)
    if signal.max() < 1e-10:
        raise ValueError("No individual variation in the OOF teacher profiles")
    kernel = z @ z.T
    kernel[np.diag_indices_from(kernel)] += alpha
    coef = z.T @ solve(kernel, centered, assume_a="pos", check_finite=False)
    return np.sqrt(coef**2 @ (signal / signal.sum()))


def _attribution(
    model: torch.nn.Module,
    x: torch.Tensor,
    rows: torch.Tensor,
    proxy_loss: ProxyLoss,
    width: int,
) -> np.ndarray:
    """Pool absolute input-times-gradient and RNA column weight norms."""
    model.eval()
    features = x.detach().requires_grad_(True)
    loss = proxy_loss(model(features), rows, 1.0)
    gradient = torch.autograd.grad(loss, features)[0]
    importance = (gradient[:, -width:] * features[:, -width:]).abs().mean(dim=0)
    weights = model.rna_weight.detach().norm(dim=0)
    return 0.5 * (_scale(importance.detach().cpu().numpy()) + _scale(weights.cpu().numpy()))


def _relaxed_gate(
    logits: torch.Tensor, tau: float, corr: torch.Tensor, budget: int, config: SentinelConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard-concrete gate with expected budget and expression redundancy penalties."""
    u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
    gate = (1.2 * torch.sigmoid((logits + torch.logit(u)) / tau) - 0.1).clamp(0, 1)
    p = torch.sigmoid(logits - tau * math.log(0.1 / 1.1))
    mass = p.sum().clamp_min(1e-6)
    penalty = config.stg_penalty * (p.mean() - budget / p.numel()).square()
    penalty += config.corr_penalty * (p @ (corr @ p)) / mass.square()
    return gate, penalty


def _fit_proxy(
    ge: np.ndarray,
    dna: np.ndarray,
    profile: np.ndarray,
    fit_rows: np.ndarray,
    drug_mean: np.ndarray,
    student_config: StudentConfig,
    proxy_loss: ProxyLoss,
    config: SentinelConfig,
    seed: int,
    k: int,
    stg: bool,
    device: torch.device,
) -> np.ndarray:
    """Fit one disposable wide StudentNet without looking at any held-out losses."""
    from kite_drp.v2.models.student import StudentNet

    z = ge[fit_rows].astype(np.float64)
    z = (z - z.mean(axis=0)) / z.std(axis=0, ddof=1).clip(min=1e-6)
    width = z.shape[1]
    rows = torch.as_tensor(fit_rows, dtype=torch.long, device=device)
    x = torch.as_tensor(np.column_stack((dna[fit_rows], z)), dtype=torch.float32, device=device)
    # Avoid contaminating downstream student training RNGs with selector training.
    with torch.random.fork_rng(devices=[] if device.type == "cpu" else None):
        if device.type == "cpu":
            torch.random.default_generator.manual_seed(seed)
        else:
            torch.manual_seed(seed)
        model = StudentNet(replace(student_config, rna_dim=width), drug_ref_mean=drug_mean)
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
        if stg:
            prior = _scale(_attr(z, profile[fit_rows], config.ridge_alpha))
            start = min(max(k / width, 0.05), 0.95)
            initial = math.log(start / (1 - start)) + 2 * (prior - prior.mean())
            logits = torch.nn.Parameter(torch.tensor(initial, dtype=torch.float32, device=device))
            optimizer.add_param_group({"params": [logits], "lr": 20 * config.lr, "weight_decay": 0})
            corr = torch.as_tensor(_absolute_correlation(z), device=device)
        n_batches = min(math.ceil(len(x) / config.batch_size), max(1, len(x) // 2))
        for epoch in range(config.epochs):
            phase = epoch / max(config.epochs - 1, 1)
            tau = 0.1 + 0.45 * (1 + math.cos(math.pi * phase))
            ramp = min(1.0, (epoch + 1) / 10)
            order = torch.randperm(len(x), device=device)
            for batch in torch.tensor_split(order, n_batches):
                xb = x[batch]
                if stg:
                    gate, penalty = _relaxed_gate(logits, tau, corr, k, config)
                    xb = torch.cat((xb[:, :-width], xb[:, -width:] * gate), dim=1)
                else:
                    penalty = config.group_l1 * model.rna_weight.norm(dim=0).mean()
                loss = proxy_loss(model(xb), rows[batch], ramp) + penalty
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite proxy training loss")
        if stg:
            return logits.detach().cpu().numpy()
        return _attribution(model, x, rows, proxy_loss, width)


def _proxies(
    ge: np.ndarray,
    dna: np.ndarray,
    profile: np.ndarray,
    groups: np.ndarray | None,
    drug_mean: np.ndarray,
    student_config: StudentConfig,
    proxy_loss: ProxyLoss,
    config: SentinelConfig,
    seed: int,
    k: int,
    stg: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    folds = [np.arange(len(ge))]
    if stg:
        if (
            groups is None
            or groups.shape != (len(ge),)
            or any(g is None or not str(g).strip() for g in groups)
        ):
            raise ValueError("STG requires canonical source_groups")
        split = GroupKFold(n_splits=config.n_folds)
        folds = [train for train, _ in split.split(ge, groups=groups)]
        if min(map(len, folds)) < 2:
            raise ValueError("STG requires at least two fitting cells per inner fold")
    scores = np.stack(
        [
            _fit_proxy(
                ge,
                dna,
                profile,
                fold,
                drug_mean,
                student_config,
                proxy_loss,
                config,
                seed + i * config.n_seeds + j,
                k,
                stg,
                device,
            )
            for i, fold in enumerate(folds)
            for j in range(config.n_seeds)
        ]
    )
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite proxy attribution or gate scores")
    order = np.argsort(-scores, axis=1, kind="stable")
    top = order[:, :k]
    if not stg:
        return scores.mean(axis=0), top, None
    # One extra top-K vote always dominates the fractional Borda tiebreaker.
    ranks = np.argsort(order, axis=1)
    counts = (ranks < k).sum(axis=0)
    borda = (ge.shape[1] - 1 - ranks.mean(axis=0)) / ge.shape[1]
    return (counts + borda) / len(scores), top, counts / len(scores)


def select_sentinel(
    ge: np.ndarray,
    train_idx: np.ndarray,
    k: int,
    method: str,
    *,
    ge_genes: Sequence[str] | None = None,
    panels: ReferencePanels | None = None,
    oof_pred_super: np.ndarray | None = None,
    drug_ref_mean: np.ndarray | None = None,
    drug_ref_std: np.ndarray | None = None,
    dna: np.ndarray | None = None,
    source_groups: Sequence[str] | None = None,
    proxy_loss: ProxyLoss | None = None,
    proxy_drug_mean: np.ndarray | None = None,
    student_config: StudentConfig | None = None,
    config: SentinelConfig = SentinelConfig(),
    seed: int = 0,
    device: str | torch.device = "auto",
) -> SentinelPanel:
    """Freeze an RNA panel using only training cells.

    GE, DNA and source groups use global rows. OOF arrays and the indices passed to
    proxy_loss(outputs, rows, ramp) use *local* rows in the exact train_idx order.
    DNA is the fold-preprocessed S0 matrix. drug_ref_mean/std may be per-row
    nested statistics. Use proxy_drug_mean for the full training-fold intercept.
    The callback must be the same PKD objective used by the compact student.
    One random panel is drawn per seed.
    """
    method = _NAMES.get(method.lower(), method.lower())
    if method not in _NAMES.values():
        raise ValueError(f"Unknown sentinel method: {method}")
    if ge.ndim != 2 or not isinstance(k, (int, np.integer)) or not 1 <= k <= ge.shape[1]:
        raise ValueError("Invalid GE matrix or K")
    if ge_genes is not None and len(ge_genes) != ge.shape[1]:
        raise ValueError("GE gene order has the wrong length")
    train = _valid_indices(train_idx, len(ge), "train_idx", minimum=2)
    values = ge[train]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite training expression")
    learned = method in {"attr", "surrogate", "stg"}
    # Keep Stage 1's original float32 tie ordering for the HVG baseline.
    variance = values.var(axis=0, ddof=1, dtype=np.float64 if learned else None)
    prior = config.candidate_pool if learned else method
    if prior in {"l1000", "cosmic", "oncokb"}:
        if ge_genes is None or panels is None:
            raise ValueError(f"{prior} requires ge_genes and reference panels")
        pool = reference_indices(ge_genes, panels, prior)
    else:
        pool = np.arange(ge.shape[1])
    if learned:
        expressed = (values >= config.min_expression).mean(axis=0) >= config.min_fraction
        eligible = pool[(variance[pool] > 1e-12) & expressed[pool]]
        order = np.argsort(-variance[eligible], kind="stable")
        pool = eligible[order[: config.pool_size]]
    if len(pool) < k:
        raise ValueError(f"{method} needs K={k} eligible genes, found {len(pool)}")

    runs = frequency = None
    if not learned:
        # Uniform independent priorities make Random-K nested across budgets.
        scores = (
            np.random.default_rng(seed).random(len(pool)) if method == "random" else variance[pool]
        )
    else:
        profile = _profile(oof_pred_super, drug_ref_mean, drug_ref_std, len(train))
        features = values[:, pool]
        if method != "stg":
            z = features.astype(np.float64)
            z = (z - z.mean(axis=0)) / z.std(axis=0, ddof=1)
        if method == "attr":
            scores = _attr(z, profile, config.ridge_alpha)
        else:
            if proxy_loss is None or student_config is None or dna is None:
                raise ValueError(f"{method} requires proxy_loss, student_config and DNA")
            if dna.ndim != 2 or len(dna) != len(ge) or not np.isfinite(dna[train]).all():
                raise ValueError("Invalid training DNA features")
            if source_groups is not None and len(source_groups) != len(ge):
                raise ValueError("Expected one canonical source group per global cell")
            groups = None if source_groups is None else np.asarray(source_groups)[train]
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if profile.shape[1] != student_config.n_drugs:
                raise ValueError("OOF teacher and proxy drug dimensions differ")
            if proxy_drug_mean is None:
                refs = np.asarray(drug_ref_mean, dtype=np.float32)
                proxy_drug_mean = refs.reshape(-1, profile.shape[1]).mean(axis=0)
            scores, runs, frequency = _proxies(
                features,
                dna[train],
                profile,
                groups,
                proxy_drug_mean,
                student_config,
                proxy_loss,
                config,
                seed,
                k,
                method == "stg",
                torch.device(device),
            )
    if method in {"attr", "surrogate"}:
        selected = _mrmr(scores, _absolute_correlation(z), k, config.redundancy)
    else:
        selected = np.argsort(-scores, kind="stable")[:k]
    ranked = pool[selected]
    positions = selected[np.argsort(ranked)]
    indices = pool[positions]
    return SentinelPanel(
        method=method,
        indices=indices,
        ranked_indices=ranked,
        genes=[str(ge_genes[i] if ge_genes is not None else i) for i in indices],
        scores=scores[positions],
        pool_size=len(pool),
        pool_indices=pool if learned or len(pool) != ge.shape[1] else None,
        seed=int(seed),
        config=config,
        run_indices=pool[runs] if runs is not None else None,
        gate_frequency=frequency[positions] if frequency is not None else None,
    )


type PanelRows = Sequence[SentinelPanel | Sequence[int] | np.ndarray]


def _sets(panels: PanelRows) -> list[set[int]]:
    if not len(panels):
        raise ValueError("No panels provided")
    result = []
    for panel in panels:
        idx = panel.indices if isinstance(panel, SentinelPanel) else np.asarray(panel)
        result.append(set(_valid_indices(idx, np.iinfo(np.int64).max, "panel indices").tolist()))
    return result


def pairwise_jaccard(panels: PanelRows) -> np.ndarray:
    """Pairwise Jaccard in input order, including genuine zero overlaps."""
    sets = _sets(panels)
    return np.asarray([[len(a & b) / len(a | b) for b in sets] for a in sets])


def panel_summary(panels: PanelRows, ge_genes: Sequence[str], k: int) -> dict[str, Any]:
    """Summarize equally budgeted panels; the consensus is for reporting only."""
    sets = _sets(panels)
    if any(len(panel) != k or max(panel) >= len(ge_genes) for panel in sets):
        raise ValueError("Mismatched panel budgets or GE indices")
    matrix = pairwise_jaccard(panels)
    pairs = matrix[np.triu_indices(len(sets), k=1)]
    counts = Counter(index for panel in sets for index in panel)
    ranked = sorted(counts, key=lambda g: (-counts[g], g))
    return {
        "k": int(k),
        "n_panels": len(sets),
        "jaccard": matrix.tolist(),
        "mean_jaccard": float(pairs.mean()) if pairs.size else None,
        "min_jaccard": float(pairs.min()) if pairs.size else None,
        "zero_jaccard_pairs": int(np.count_nonzero(pairs == 0)),
        "core_indices": ranked[:k],
        "core_genes": [str(ge_genes[i]) for i in ranked[:k]],
        "frequencies": {str(ge_genes[i]): counts[i] / len(sets) for i in ranked},
    }


def hallmark_enrichment(
    indices: Sequence[int] | np.ndarray,
    weights: np.ndarray,
    names: Sequence[str],
    *,
    universe: Sequence[int] | np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """One-sided Fisher over-representation and BH over all supplied pathways.

    Supply the actual candidate pool for selection-conditional enrichment.
    Without a universe, the reported background is the full measured GE axis.
    """
    if weights.ndim != 2 or len(names) != len(weights) or not np.isfinite(weights).all():
        raise ValueError("Invalid pathway weight matrix or names")
    n = weights.shape[1]
    genes = _valid_indices(np.asarray(indices), n, "panel indices")
    background = (
        np.arange(n) if universe is None else _valid_indices(np.asarray(universe), n, "universe")
    )
    if not np.isin(genes, background).all():
        raise ValueError("Panel contains genes outside the enrichment universe")
    results: list[dict[str, Any]] = []
    for name, w in zip(names, weights, strict=True):
        hits = genes[w[genes] != 0]
        a = len(hits)
        b = len(genes) - a
        pathway_size = int(np.count_nonzero(w[background]))
        c = pathway_size - a
        d = len(background) - a - b - c
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        results.append(
            {
                "pathway": str(name),
                "overlap": a,
                "overlap_indices": hits.tolist(),
                "panel_size": len(genes),
                "pathway_size": pathway_size,
                "universe_size": len(background),
                "odds_ratio": float(odds) if math.isfinite(odds) else None,
                "p": float(p),
            }
        )
    q_values = benjamini_hochberg_fdr([row["p"] for row in results])
    for row, q in zip(results, q_values, strict=True):
        row["q"] = float(q)
    return sorted(results, key=lambda row: (row["q"], row["p"], row["pathway"]))
