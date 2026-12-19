"""Build GDSC2 v2 master labels and CTRPv2/PRISM common-window external screens locally."""

from __future__ import annotations

import json
import time

from kite_drp.v2.data.external_screens import build_and_lock_external_screens
from kite_drp.v2.data.labels import build_gdsc2_master_labels


def main() -> None:
    t0 = time.time()
    print("[WP2] Building GDSC2 v2 master labels and transitive-closure split audit...")
    gdsc_summary = build_gdsc2_master_labels()
    print(
        f"  GDSC2: {gdsc_summary['n_pairs']} pairs | {gdsc_summary['n_cells']} cells | "
        f"{gdsc_summary['n_drugs']} drugs | "
        f"{gdsc_summary['n_canonical_source_groups']} source groups"
    )
    for sp_name, info in gdsc_summary["split_audit"].items():
        print(
            f"  Split {sp_name}: folds={info['n_folds']} conflicts={info['total_group_conflicts']} "
            f"passed={info['passed']}"
        )

    print(
        "[WP2] Aligning CTRPv2 & PRISM common-concentration-window 1 - AUC and locking holdout..."
    )
    ext_lock = build_and_lock_external_screens()
    print(
        f"  CTRPv2: aug={ext_lock['ctrpv2']['train_augment']['n_pairs']} pairs "
        f"({ext_lock['ctrpv2']['train_augment']['n_cells']} cells) | "
        f"holdout={ext_lock['ctrpv2']['external_holdout']['n_pairs']} pairs "
        f"({ext_lock['ctrpv2']['external_holdout']['n_cells']} cells, "
        f"{ext_lock['ctrpv2']['external_holdout']['n_window_valid_pairs']} window-valid)"
    )
    print(
        f"  PRISM:  aug={ext_lock['prism']['train_augment']['n_pairs']} pairs "
        f"({ext_lock['prism']['train_augment']['n_cells']} cells) | "
        f"holdout={ext_lock['prism']['external_holdout']['n_pairs']} pairs "
        f"({ext_lock['prism']['external_holdout']['n_cells']} cells, "
        f"{ext_lock['prism']['external_holdout']['n_window_valid_pairs']} window-valid)"
    )
    print(
        f"  Locked union holdout: {ext_lock['n_holdout_cells_union']} cells "
        f"({ext_lock['n_holdout_source_groups_union']} source groups) "
        f"in {time.time() - t0:.1f}s"
    )
    print(json.dumps({"gdsc_ok": True, "holdout_hash": ext_lock["holdout_cells_hash"]}, indent=2))


if __name__ == "__main__":
    main()
