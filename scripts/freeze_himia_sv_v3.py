#!/usr/bin/env python3
"""Freeze the current HI-MIA v3 policy and mark its test set as consumed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import inventory_files, sha256_file

SCHEMA_VERSION = "himia_sv_v3_frozen_bundle_v1"

FROZEN_FILES = (
    "configs/himia_sv_full_multimic_v1.json",
    "configs/himia_sv_robust_v2.json",
    "configs/himia_sv_targeted_envelope_v3.json",
    "output/public_himia_sv_full_multimic_v1/locked_thresholds.json",
    "output/public_himia_sv_full_multimic_v1/summary.json",
    "output/public_himia_sv_robust_v2/dev_calibration.csv",
    "output/public_himia_sv_robust_v2/locked_thresholds.json",
    "output/public_himia_sv_robust_v2/summary.json",
    "output/public_himia_sv_targeted_envelope_v3/locked_policy.json",
    "output/public_himia_sv_targeted_envelope_v3/summary.json",
    "output/public_himia_sv_targeted_envelope_v3/gray_zone_routes.csv",
    "output/public_himia_sv_targeted_envelope_v3/decision_overrides.csv",
    "output/public_himia_sv_targeted_envelope_v3/validation_report.json",
    "scripts/run_himia_sv_full_multimic.py",
    "scripts/run_himia_sv_robust_v2.py",
    "scripts/run_himia_sv_targeted_envelope_v3.py",
    "scripts/validate_himia_sv_targeted_envelope_v3.py",
    "xh202615/himia_sv.py",
    "xh202615/himia_sv_full.py",
    "xh202615/himia_sv_robust.py",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "output/frozen_himia_sv_v3"
    )
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    files = inventory_files(REPO_ROOT, FROZEN_FILES)
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "status": "FROZEN",
        "policy_name": "HI-MIA distance-UCB gate with mic04/15 cross-microphone envelope",
        "selection_boundary": {
            "himia_test_status": "CONSUMED_FOR_ITERATIVE_EVALUATION",
            "allowed_future_use": "historical regression reporting only",
            "forbidden_future_use": [
                "candidate selection",
                "threshold adjustment",
                "microphone targeting",
                "promotion claim without a fresh holdout",
            ],
            "next_locked_holdout": "MAGICDATA speaker verification with RIRS conditions",
        },
        "data_policy": {
            "competition_data_used": False,
            "datasetA_training_allowed": False,
            "raw_public_mutation_allowed": False,
        },
        "acceptance_targets": {
            "confident_far_max": 0.01,
            "confident_frr_max": 0.01,
            "decided_coverage_min": 0.65,
            "routed_recovery_min": 0.25,
            "routed_recovery_error_max": 0.01,
        },
        "files": files,
    }
    bundle_path = output_dir / "frozen_bundle.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    seal = {
        "schema_version": "himia_sv_v3_freeze_seal_v1",
        "bundle": bundle_path.name,
        "bundle_sha256": sha256_file(bundle_path),
    }
    seal_path = output_dir / "freeze_seal.json"
    seal_path.write_text(json.dumps(seal, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"bundle": str(bundle_path), "seal": str(seal_path), "files": len(files)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
