"""Versioned, fixed Stage 4 contrasts. No result-dependent expansion of the search space."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from kite_drp.v2.distill.assets import digest

TIERS = {
    "S0": 0,
    "S1_32": 32,
    "S1_64": 64,
    "S1_128": 128,
    "S2_256": 256,
    "S2_L1000": 944,
    "S3_AnyModal": 128,
}
CORE = ("S0_Lite", "S1_64_Lite", "S1_128_Lite", "S2_L1000_Standard")
CONTROLS = ("scratch", "self_kd", "shuffled", "imputation")
METHODS = ("attr", "surrogate", "stg", "hvg", "random", "l1000", "cosmic")
RECIPES = ("scratch", "response", "variance", "rank", "profile", "cka", "both", "hallmark", "bio")
HEADS = ("bilinear64", "bilinear128", "gated128")
D1_FLOORS = {"S0_Lite": (0.2179, 0.2354), "S1_128_Lite": (0.2599, 0.2907)}
SEEDS = (42, 137, 997)


@dataclass(frozen=True)
class Run:
    variant: str
    selector: str = "attr"
    condition: str = "distill"
    loss: str = "response"
    interaction: str = "gated128"
    teacher: str = "strict"
    init: str = "random"
    epochs: int = 220
    ema: bool = False
    seeds: int = 3
    panel_seed: int = 0
    width: int | None = None
    depth: int | None = None

    @property
    def tier(self) -> str:
        return self.variant.rsplit("_", 1)[0]

    @property
    def capacity(self) -> str:
        return self.variant.rsplit("_", 1)[1].lower()

    @property
    def k(self) -> int:
        return TIERS[self.tier]

    @property
    def slug(self) -> str:
        return f"{self.variant}-{self.selector}-{self.condition}-{digest(asdict(self))[:14]}"

    def __post_init__(self):
        if self.tier not in TIERS or self.capacity not in ("lite", "standard"):
            raise ValueError("Unknown clinical tier")
        if self.teacher not in ("strict", "fm", "cached") or self.condition not in (
            *CONTROLS,
            "distill",
        ):
            raise ValueError("Invalid teacher/condition")
        if self.selector not in METHODS or self.interaction not in HEADS:
            raise ValueError("Invalid student configuration")
        if not 1 <= self.seeds <= len(SEEDS) or self.epochs < 1:
            raise ValueError("Invalid replicate count or duration")
        if self.init not in ("random", "svd"):
            raise ValueError("Invalid drug initialization")


def d1() -> dict[str, Run]:
    return {
        "D1/S0_Lite": Run("S0_Lite", loss="s0_anchor"),
        "D1/S1_128_Lite": Run("S1_128_Lite", selector="hvg"),
    }


def diagnostic_runs() -> dict[str, Run]:
    runs = d1()
    for tier in ("S1_128_Lite", "S2_L1000_Standard"):
        for head in HEADS:
            for epochs in (160, 240) if tier == "S2_L1000_Standard" else (220,):
                runs[f"D2/{tier}/{head}/{epochs}"] = Run(
                    tier,
                    selector="hvg" if tier == "S1_128_Lite" else "l1000",
                    interaction=head,
                    epochs=epochs,
                    ema=True,
                )
        runs[f"D2/{tier}/svd"] = replace(runs[f"D2/{tier}/gated128/{epochs}"], init="svd")
    for k in (64, 128):
        for method in METHODS:
            for seed in range(3 if method == "random" else 1):
                runs[f"D3/{method}/{k}/{seed}"] = Run(
                    f"S1_{k}_Lite", selector=method, seeds=1, panel_seed=seed
                )
    for tier in D1_FLOORS:
        for name in RECIPES:
            runs[f"D4/{tier}/{name}"] = Run(
                tier,
                loss=name,
                condition="scratch" if name == "scratch" else "distill",
                seeds=1,
                selector="hvg" if tier == "S1_128_Lite" else "attr",
            )
        # The panel, biological targets and student seeds stay fixed across teacher modes.
        for teacher in ("strict", "fm"):
            runs[f"D5/{tier}/{teacher}"] = replace(runs[f"D1/{tier}"], teacher=teacher, loss="bio")
    runs["D5/S1_128_Lite/strict_anchor"] = runs["D1/S1_128_Lite"]
    runs["D5/S1_128_Lite/cached"] = replace(runs["D1/S1_128_Lite"], teacher="cached")
    return runs


def production_runs(*, s0_fold: bool, choices: dict[str, str] | None = None) -> dict[str, Run]:
    """Only the current outer fold's validation choices may be passed here."""
    choices = choices or {}
    runs = {}
    for tier in TIERS:
        for capacity in ("Lite", "Standard"):
            if capacity == "Standard" and tier in ("S1_32", "S3_AnyModal"):
                continue
            variant = f"{tier}_{capacity}"
            loss = (
                choices.get("dna_loss", "s0_anchor")
                if tier == "S0"
                else choices.get("rna_loss", "profile")
            )
            runs[f"main/{variant}"] = Run(
                variant,
                selector="l1000" if tier == "S2_L1000" else "attr",
                interaction=choices.get("head", "gated128"),
                loss=loss,
                epochs=int(choices.get("std_epochs", "240")) if tier == "S2_L1000" else 220,
            )
    for variant in CORE:
        for condition in CONTROLS:
            runs[f"control/{condition}/{variant}"] = replace(
                runs[f"main/{variant}"],
                condition=condition,
                loss={"scratch": "scratch", "self_kd": "response"}.get(
                    condition, runs[f"main/{variant}"].loss
                ),
            )
    for k in (32, 64, 128, 256) if s0_fold else (64, 128):
        tier = f"S1_{k}" if k != 256 else "S2_256"
        main = runs[f"main/{tier}_Lite"]
        for method in ("attr", "hvg", "random", "l1000", "cosmic"):
            for seed in range(3 if method == "random" else 1):
                suffix = f"/{seed}" if method == "random" else ""
                runs[f"panel/{method}/{k}{suffix}"] = replace(
                    main, selector=method, panel_seed=seed
                )
    if s0_fold:
        for variant in D1_FLOORS:
            for width in (128, 192, 224, 288, 320):
                for depth in (1, 2, 3):
                    runs[f"pareto/{variant}/{width}/{depth}"] = replace(
                        runs[f"main/{variant}"], width=width, depth=depth, seeds=1
                    )
    return runs


def fold_screen() -> dict[str, Run]:
    """Prespecified validation selection, rerun independently on every production fold."""
    grid = diagnostic_runs()
    return {
        name: spec
        for name, spec in grid.items()
        if (name.startswith("D2/") and not name.endswith("/svd"))
        or (name.startswith("D4/") and spec.loss != "scratch")
    }


def choose_for_fold(rows: dict[str, dict]) -> dict[str, str]:
    """This function accepts only same-fold validation metrics, never held-out results."""
    if len({r["fold"] for r in rows.values()}) != 1 or set(rows) != set(fold_screen()):
        raise ValueError("Need one complete fold-local validation grid")
    if any(set(r) != {"fold", "validation", "deploy_ok"} for r in rows.values()):
        raise ValueError("Only validation metrics and deployment eligibility are allowed")

    def score(name):
        r = rows[name]
        s = r["validation"]
        return (
            0.6 * s["per_drug_scc"] + 0.4 * s["z_centered_ndcg5"]
            if r["deploy_ok"]
            else -float("inf")
        )

    def select(options):
        winner = max(options, key=options.get)
        if not options[winner] > -float("inf"):
            raise ValueError("No eligible validation candidate")
        return winner

    def loss_for(tier):
        return select(
            {tag.rsplit("/", 1)[1]: score(tag) for tag in rows if tag.startswith(f"D4/{tier}/")}
        )

    times = {h: {str(t): score(f"D2/S2_L1000_Standard/{h}/{t}") for t in (160, 240)} for h in HEADS}
    head = select({h: score(f"D2/S1_128_Lite/{h}/220") + max(times[h].values()) for h in HEADS})
    return {
        "head": head,
        "std_epochs": select(times[head]),
        "dna_loss": loss_for("S0_Lite"),
        "rna_loss": loss_for("S1_128_Lite"),
    }
