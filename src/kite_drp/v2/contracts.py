"""Artifact integrity, split/holdout isolation, and checkpoint compatibility contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_strings(items: Iterable[str]) -> str:
    payload = "\n".join(sorted({str(x) for x in items})).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RunContract:
    """Immutable provenance signature attached to every v2 cache/checkpoint."""

    protocol: str
    seed: int
    fold: int
    label_column: str
    train_cells_hash: str
    val_cells_hash: str
    test_cells_hash: str
    drug_ids_hash: str
    feature_spec_hash: str
    external_holdout_hash: str = ""
    code_version: str = "v2.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def verify_contract_match(expected: RunContract, loaded: Mapping[str, Any]) -> None:
    """Refuse to reuse a checkpoint/cache unless every provenance field matches."""
    exp_dict = expected.to_dict()
    mismatches: list[str] = []
    for key, exp_val in exp_dict.items():
        got_val = loaded.get(key)
        if got_val != exp_val:
            mismatches.append(f"{key}: expected={exp_val!r}, got={got_val!r}")
    if mismatches:
        raise ValueError(
            "Checkpoint/cache provenance contract mismatch — refusing to load:\n  "
            + "\n  ".join(mismatches)
        )


def assert_disjoint_sets(
    name_a: str,
    set_a: Iterable[str],
    name_b: str,
    set_b: Iterable[str],
) -> None:
    """Raise ValueError with exact overlap list if two entity sets intersect."""
    sa = {str(x) for x in set_a if x is not None and str(x) != ""}
    sb = {str(x) for x in set_b if x is not None and str(x) != ""}
    overlap = sorted(sa & sb)
    if overlap:
        sample = ", ".join(overlap[:10])
        raise ValueError(
            f"Leakage violation: {name_a} and {name_b} share {len(overlap)} entities "
            f"(examples: {sample})"
        )


def assert_holdout_untouched(
    train_cells: Iterable[str],
    train_groups: Iterable[str],
    holdout_lock: Mapping[str, Any],
) -> None:
    """Verify neither training cells nor their source groups overlap external holdout."""
    assert_disjoint_sets(
        "train_cells",
        train_cells,
        "external_holdout_cells",
        holdout_lock.get("holdout_cell_ids", []),
    )
    assert_disjoint_sets(
        "train_source_groups",
        train_groups,
        "external_holdout_source_groups",
        holdout_lock.get("holdout_source_groups", []),
    )
