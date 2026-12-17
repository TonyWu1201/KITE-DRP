"""Differentiable Top-K sentinel gene gates and same-budget baseline panels."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConcreteTopKSelector(nn.Module):
    """Exact-K straight-through Gumbel-Top-K gate shared across all cells in a batch.

    Forward gates are exact K-hot (scaled by K), while gradients flow through a dense
    temperature-softmax relaxation. During training Gumbel noise explores panels; in
    eval mode the deterministic top-K logits are used.
    """

    def __init__(self, n_genes: int, k: int, *, temperature: float = 1.0) -> None:
        super().__init__()
        if k < 1:
            raise ValueError("k must be >= 1")
        if k > n_genes:
            raise ValueError(f"k={k} exceeds n_genes={n_genes}")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.n_genes = int(n_genes)
        self.k = int(k)
        self.temperature = float(temperature)
        self.logits = nn.Parameter(torch.zeros(n_genes))

    def forward(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if x.ndim != 2 or x.shape[1] != self.n_genes:
            raise ValueError(f"Expected (B, {self.n_genes}) gene input, got {tuple(x.shape)}")
        logits = self.logits
        probs = F.softmax(logits / self.temperature, dim=-1)
        soft = probs * float(self.k)
        if self.training:
            noise = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(noise))
            perturbed = logits / self.temperature + gumbel
        else:
            perturbed = logits / self.temperature
        _, selected = torch.topk(perturbed, self.k, dim=-1, largest=True, sorted=True)
        onehot = torch.zeros_like(logits)
        onehot.scatter_(0, selected, 1.0)
        weights = onehot - soft.detach() + soft
        info = {
            "logits": logits,
            "probs": probs,
            "hard": onehot,
            "weights": weights,
            "selected_idx": selected,
        }
        return x * weights[None, :], info

    @torch.no_grad()
    def hard_gate(self) -> Tensor:
        """Return the exact K-hot gate (values 0/1) from deterministic logits."""
        _, selected = torch.topk(self.logits, self.k, dim=-1, largest=True, sorted=False)
        gate = torch.zeros_like(self.logits)
        gate.scatter_(0, selected, 1.0)
        return gate

    @torch.no_grad()
    def selected_indices(self) -> np.ndarray:
        """Sorted gene indices for stable input ordering after selection."""
        return np.sort(self.selected_indices_ranked())

    @torch.no_grad()
    def selected_indices_ranked(self) -> np.ndarray:
        _, selected = torch.topk(self.logits, self.k, dim=-1, largest=True, sorted=True)
        return selected.detach().cpu().numpy().astype(np.int64)


def jaccard_index(a: Iterable[int], b: Iterable[int]) -> float:
    """Jaccard overlap of two panel sets (defined as 1.0 for two empty sets)."""
    sa, sb = {int(i) for i in a}, {int(i) for i in b}
    union = sa | sb
    return 1.0 if not union else float(len(sa & sb)) / float(len(union))


def panel_stability_metrics(panels: Sequence[Iterable[int]]) -> dict[str, float]:
    """Mean pairwise Jaccard and per-gene selection frequencies for K panels."""
    sets = [sorted({int(i) for i in panel}) for panel in panels]
    if not sets:
        return {"mean_jaccard": float("nan"), "min_jaccard": float("nan")}
    pairs = [
        jaccard_index(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))
    ]
    return {
        "mean_jaccard": float(np.mean(pairs)) if pairs else 1.0,
        "min_jaccard": float(np.min(pairs)) if pairs else 1.0,
    }


def aggregate_seed_panels(
    logits_list: Sequence[np.ndarray | Tensor],
    k: int,
    *,
    temperature: float = 1.0,
) -> dict[str, object]:
    """Aggregate selector seeds by mean softmax probability and report Jaccard stability."""
    if not logits_list:
        raise ValueError("Need at least one selector logits vector")
    probs_list: list[np.ndarray] = []
    topk_panels: list[np.ndarray] = []
    for raw in logits_list:
        logits = np.asarray(
            raw.detach().cpu() if isinstance(raw, Tensor) else raw, dtype=np.float64
        )
        if logits.ndim != 1:
            raise ValueError("selector logits must be 1D")
        shifted = (logits - logits.max()) / float(temperature)
        p = np.exp(shifted)
        p /= p.sum()
        probs_list.append(p)
        topk_panels.append(np.argsort(-logits, kind="mergesort")[:k])
    mean_probs = np.mean(np.stack(probs_list, axis=0), axis=0)
    selected_ranked = np.argsort(-mean_probs, kind="mergesort")[:k].astype(np.int64)
    frequency = np.mean(
        [np.isin(np.arange(len(mean_probs)), panel).astype(np.float64) for panel in topk_panels],
        axis=0,
    )
    stability = panel_stability_metrics(topk_panels)
    return {
        "indices": np.sort(selected_ranked).tolist(),
        "ranked_indices": selected_ranked.tolist(),
        "selection_frequency": frequency,
        "mean_probs": mean_probs,
        "seed_mean_jaccard": stability["mean_jaccard"],
        "seed_min_jaccard": stability["min_jaccard"],
    }


def select_hvg_panel(ge: np.ndarray, train_idx: np.ndarray, k: int) -> np.ndarray:
    """Top-K highest-variance genes computed strictly on train_idx."""
    if k < 1:
        return np.asarray([], dtype=np.int64)
    if k > ge.shape[1]:
        raise ValueError("k exceeds number of genes")
    variance = np.asarray(ge[train_idx], dtype=np.float64).var(axis=0, ddof=1)
    ranked = np.argsort(-variance, kind="mergesort")[:k]
    return np.sort(ranked.astype(np.int64))


def select_random_panel(n_genes: int, k: int, *, seed: int) -> np.ndarray:
    if k < 1 or k > n_genes:
        raise ValueError("k must be in [1, n_genes]")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_genes, size=k, replace=False).astype(np.int64))


def attribution_scores_multi_subsample(
    ge_z: np.ndarray,
    teacher_targets: np.ndarray,
    *,
    groups: np.ndarray | list[str] | None = None,
    ridge_lambda_factor: float = 10.0,
    n_subsamples: int = 5,
    subsample_fraction: float = 0.8,
    seed: int = 0,
    topk_for_stability: int | None = None,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Teacher-guided dual-ridge gene attribution averaged over group subsamples.

    ``ge_z`` is (n_train, n_genes) fold-standardized expression and ``teacher_targets``
    is the dense (n_train, n_drugs) OOF teacher matrix. Each subsample solves a dual
    ridge from all genes to per-drug standardized teacher profiles; gene importance is
    the L2 norm of its multi-output coefficient vector. Returns mean scores plus the
    pairwise top-K Jaccard stability across subsamples.
    """
    Z = np.asarray(ge_z, dtype=np.float64)
    T = np.asarray(teacher_targets, dtype=np.float64)
    if Z.ndim != 2 or T.ndim != 2 or Z.shape[0] != T.shape[0]:
        raise ValueError("ge_z and teacher_targets must be 2D with equal row count")
    if ridge_lambda_factor <= 0 or n_subsamples < 1 or not 0.2 <= subsample_fraction <= 1.0:
        raise ValueError("Invalid attribution hyperparameters")
    n, n_genes = Z.shape
    rng = np.random.default_rng(seed)
    group_arr = None if groups is None else np.asarray(groups, dtype=object)
    score_accum = np.zeros(n_genes, dtype=np.float64)
    panels: list[np.ndarray] = []
    for _ in range(n_subsamples):
        if group_arr is not None:
            unique = np.unique(group_arr)
            n_keep = max(2, int(round(len(unique) * subsample_fraction)))
            kept = rng.choice(unique, size=min(n_keep, len(unique)), replace=False)
            rows = np.flatnonzero(np.isin(group_arr, kept))
        else:
            rows = rng.choice(n, size=max(2, int(round(n * subsample_fraction))), replace=False)
        z_sub = Z[rows]
        t_sub = T[rows]
        mean = t_sub.mean(axis=0, keepdims=True)
        std = t_sub.std(axis=0, keepdims=True)
        good = std > 1e-6
        if not bool(good.any()):
            continue
        t_z = np.zeros_like(t_sub)
        t_z[:, good.ravel()] = (t_sub[:, good.ravel()] - mean[:, good.ravel()]) / std[
            :, good.ravel()
        ]
        n_sub = len(rows)
        gram = z_sub @ z_sub.T
        lam = float(ridge_lambda_factor) * float(n_sub)
        try:
            dual = np.linalg.solve(gram + lam * np.eye(n_sub), t_z)
        except np.linalg.LinAlgError:
            dual = np.linalg.lstsq(gram + lam * np.eye(n_sub), t_z, rcond=None)[0]
        coef = z_sub.T @ dual  # (n_genes, n_drugs)
        score = np.sqrt(np.mean(coef * coef, axis=1))
        score_accum += score
        if topk_for_stability is not None and 1 <= topk_for_stability <= n_genes:
            panels.append(np.argsort(-score, kind="mergesort")[:topk_for_stability])
    scores = score_accum / float(max(1, n_subsamples))
    stability = (
        panel_stability_metrics(panels)
        if panels
        else {"mean_jaccard": float("nan"), "min_jaccard": float("nan")}
    )
    frequency = np.zeros(n_genes, dtype=np.float64)
    if panels:
        for panel in panels:
            frequency[panel] += 1.0
        frequency /= float(len(panels))
    return scores, stability["mean_jaccard"], stability["min_jaccard"], frequency


def greedy_diverse_topk(
    scores: np.ndarray,
    ge_z: np.ndarray,
    k: int,
    *,
    max_abs_corr: float = 0.9,
    candidate_multiplier: int = 12,
) -> np.ndarray:
    """Select K genes by score, greedily skipping genes highly correlated with picks."""
    scores = np.asarray(scores, dtype=np.float64)
    Z = np.asarray(ge_z, dtype=np.float64)
    n_genes = len(scores)
    if Z.ndim != 2 or Z.shape[1] != n_genes:
        raise ValueError("ge_z columns must match scores")
    if not 1 <= k <= n_genes:
        raise ValueError("k out of range")
    order = np.argsort(-scores, kind="mergesort")
    candidate_count = min(n_genes, max(int(candidate_multiplier) * k, 512))
    candidates = order[:candidate_count]
    # Standardize columns on the fitting rows for correlation pruning.
    norms = np.linalg.norm(Z, axis=0)
    safe = np.where(norms > 1e-8, norms, 1.0)
    Z_norm = Z / safe[None, :]
    selected: list[int] = []
    for gene in candidates.tolist():
        if not selected:
            selected.append(gene)
            continue
        corr = np.abs(Z_norm[:, gene] @ Z_norm[:, selected])
        if float(corr.max()) <= max_abs_corr:
            selected.append(gene)
        if len(selected) == k:
            break
    if len(selected) < k:
        chosen = set(selected)
        for gene in order.tolist():
            if gene not in chosen:
                selected.append(gene)
                chosen.add(gene)
            if len(selected) == k:
                break
    return np.sort(np.asarray(selected, dtype=np.int64))


def select_prior_panel(
    prior_indices: Iterable[int],
    n_genes: int,
    k: int,
    *,
    ge: np.ndarray | None = None,
    train_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Keep up to K unique prior genes, filling shortfalls by fold-internal HVG order.

    If the prior has more than K genes, the highest train-fold variance genes are kept;
    this makes L1000-K / OncoKB-K valid same-budget controls rather than unfair large panels.
    """
    prior = sorted({int(i) for i in prior_indices if 0 <= int(i) < n_genes})
    if len(prior) >= k:
        if ge is None or train_idx is None:
            return np.sort(np.asarray(prior[:k], dtype=np.int64))
        var = np.asarray(ge[train_idx], dtype=np.float64).var(axis=0, ddof=1)
        keep = sorted(prior, key=lambda i: (-float(var[i]), i))[:k]
        return np.sort(np.asarray(keep, dtype=np.int64))
    chosen = set(prior)
    if ge is not None and train_idx is not None:
        var = np.asarray(ge[train_idx], dtype=np.float64).var(axis=0, ddof=1)
        order = np.argsort(-var, kind="mergesort")
    else:
        order = np.arange(n_genes)
    for idx in order:
        if len(chosen) >= k:
            break
        chosen.add(int(idx))
    if len(chosen) < k:
        raise ValueError(f"Only {len(chosen)} genes available for k={k}")
    return np.sort(np.asarray(sorted(chosen)[:k], dtype=np.int64))
