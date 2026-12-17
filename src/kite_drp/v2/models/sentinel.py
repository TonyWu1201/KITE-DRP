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
