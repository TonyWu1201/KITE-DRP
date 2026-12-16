"""Build or resume the offline Stage 3 drug and Pan-Cancer RNA assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.teachers.bulk_rna_fm import (
    COHORTS,
    UNLABELED,
    export_all_cohort_embeddings,
    train_bulk_rna_fm,
)
from kite_drp.v2.teachers.data_bridge import load_stage3_assets, resolve_v2_asset_path
from kite_drp.v2.teachers.drug_fm import MODEL_CANDIDATES, extract_drug_fm_embeddings


def _summary(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _valid(path: Path, digest: str | None) -> bool:
    return bool(digest) and path.is_file() and sha256_file(path) == digest


def main(argv: list[str] | None = None) -> None:
    """Resume each validated stage independently. Never pretrain from a clinical file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--v2-data-dir", type=Path)
    parser.add_argument("--local-v2-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/v2/stage3/fm"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-optional-scgpt",
        action="store_true",
        default=True,
        help="Reserved for compatibility. M1 always skips scGPT.",
    )
    args = parser.parse_args(argv)
    root, out = args.processed_dir, args.out_dir
    local = args.local_v2_dir or root / "v2"
    primary = args.v2_data_dir or local
    assets = load_stage3_assets(root, primary, local)
    drug_path = root / "drug_features.npz"
    drug = _summary(out / "drug_fm_summary.json") if args.resume else {}
    if (
        drug.get("backend") in (*MODEL_CANDIDATES, "smiles_ngram_svd")
        and drug.get("n_target_svd") == 64
        and drug.get("input_sha256") == sha256_file(drug_path)
        and _valid(out / "drug_fm_embeddings.npz", drug.get("sha256"))
    ):
        print(f"Reusing drug embeddings ({drug['backend']})")
    else:
        drug = extract_drug_fm_embeddings(
            drug_path, out, device=args.device, batch_size=args.batch_size
        )
        print(f"Built drug embeddings ({drug['backend']})")

    tcga = resolve_v2_asset_path(UNLABELED, primary, local)
    if tcga is None:
        raise FileNotFoundError(f"Missing unlabeled training pool: {UNLABELED}")
    hallmark = resolve_v2_asset_path("hallmark_pathways.npz", primary, local)
    training = {
        "tcga": sha256_file(tcga),
        "hallmark": sha256_file(hallmark) if hallmark else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "latent_dim": args.latent_dim,
    }
    provenance = {"training": training, "gdsc2": sha256_file(root / "teacher_inputs.npz")}
    for name, (relpath, _) in COHORTS.items():
        path = resolve_v2_asset_path(relpath, primary, local)
        if path is not None:
            provenance[name] = sha256_file(path)

    bulk = _summary(out / "bulk_rna_fm_summary.json") if args.resume else {}
    checkpoint = out / "bulk_rna_fm_encoder.pt"
    prior = bulk.get("provenance")
    if (
        isinstance(prior, dict)
        and prior.get("training") == training
        and _valid(checkpoint, bulk.get("checkpoint_sha256"))
    ):
        print("Reusing bulk RNA checkpoint")
        if prior == provenance and _valid(out / "bulk_rna_cell_embs.npz", bulk.get("sha256")):
            print("Reusing bulk RNA embeddings")
            return
    else:
        checkpoint = train_bulk_rna_fm(
            tcga,
            out,
            hallmark_path=hallmark,
            epochs=args.epochs,
            batch_size=args.batch_size,
            latent_dim=args.latent_dim,
            device=args.device,
        )
    summary = export_all_cohort_embeddings(
        checkpoint,
        assets.bundle,
        out,
        v2_data_dir=primary,
        local_v2_dir=local,
        batch_size=args.batch_size,
        device=args.device,
        provenance=provenance,
    )
    print(f"Exported bulk RNA embeddings: {summary['cohorts']}")


if __name__ == "__main__":
    main()
