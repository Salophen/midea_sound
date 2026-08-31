#!/usr/bin/env python3
"""Independently validate SV diagnosis, calibration and capability boundaries."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv_full import gate_decision


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    diagnosis_dir = REPO_ROOT / "output/sv_cross_domain_diagnosis_v1"
    diagnosis = json.loads((diagnosis_dir / "summary.json").read_text())
    if diagnosis["status"] != "DIAGNOSIS_COMPLETE_NOT_PROMOTION_EVIDENCE":
        raise ValueError("diagnosis status mismatch")
    if diagnosis["promotion_status"] != "BLOCKED_FRESH_HOLDOUT_REQUIRED":
        raise ValueError("diagnosis must not grant promotion")
    for name, metadata in diagnosis["artifacts"].items():
        if sha256_file(diagnosis_dir / name) != metadata["sha256"]:
            raise ValueError(f"diagnosis artifact hash mismatch: {name}")

    enriched = _rows(diagnosis_dir / "external_scores_enriched.csv")
    false_accepts = _rows(diagnosis_dir / "false_accept_attribution.csv")
    required = {
        "sample_id", "condition", "label", "decision", "global_similarity",
        "window_max", "window_mean", "window_median", "window_p25", "window_std",
        "valid_window_ratio", "speech_duration", "vad_coverage", "snr_proxy_db",
        "overlap_score", "rir_path", "noise_path", "threshold", "final_error_type",
    }
    if len(enriched) != 4800 or len(false_accepts) != 263:
        raise ValueError("diagnosis row counts mismatch")
    if not required <= set(false_accepts[0]):
        raise ValueError("false-accept attribution schema is incomplete")
    expected_fa = {
        row["sample_id"] for row in enriched
        if row["label"] == "nontarget" and row["decision"] == "accept"
    }
    if {row["sample_id"] for row in false_accepts} != expected_fa:
        raise ValueError("false-accept table is not the exact error subset")
    conditions = set(json.loads((REPO_ROOT / "configs/sv_cross_domain_diagnosis_v1.json").read_text())["conditions"])
    if {row["condition"] for row in enriched} != conditions:
        raise ValueError("diagnosis condition set mismatch")
    if any(sum(row["condition"] == condition for row in enriched) != 800 for condition in conditions):
        raise ValueError("each external condition must contain 800 rows")

    expected_ablation = {
        "global_only", "window_max", "window_mean", "window_median",
        "window_topk_robust_mean", "global_plus_window",
    }
    if set(diagnosis["ablation"]) != expected_ablation:
        raise ValueError("aggregation ablation set mismatch")
    if any(
        candidate["splits"]["public_test"]["all_condition_gates_pass"]
        for candidate in diagnosis["ablation"].values()
    ):
        raise ValueError("no aggregation candidate should be marked as passing")
    if diagnosis["threshold_tradeoff"]["any_six_condition_binary_threshold_pass"] is not False:
        raise ValueError("threshold Pareto conclusion mismatch")

    calibration_dir = REPO_ROOT / "output/sv_lightweight_calibration_v1"
    calibration = json.loads((calibration_dir / "summary.json").read_text())
    if calibration["status"] != "DEVELOPMENT_ONLY_NOT_PROMOTED":
        raise ValueError("calibration status mismatch")
    if calibration["secondary_resolver_unlock_allowed"] is not False:
        raise ValueError("calibration illegally unlocks the secondary resolver")
    if calibration["results"]["validation"]["all_condition_gates_pass"] is not False:
        raise ValueError("failed validation was not preserved")
    for name, metadata in calibration["artifacts"].items():
        path = (
            diagnosis_dir / "domain_features.csv"
            if name == "source_domain_features.csv"
            else calibration_dir / name
        )
        if sha256_file(path) != metadata["sha256"]:
            raise ValueError(f"calibration artifact hash mismatch: {name}")
    scores = _rows(calibration_dir / "scores.csv")
    if len(scores) != 1440 or {row["split"] for row in scores} != {"public_validation", "public_test"}:
        raise ValueError("calibration scores must exclude the training split")
    for row in scores:
        expected = gate_decision(
            float(row["owner_probability"]),
            low=float(row["low_threshold"]),
            high=float(row["high_threshold"]),
        )
        if row["decision"] != expected:
            raise ValueError(f"calibration decision mismatch: {row['row_id']}")

    fresh = json.loads((REPO_ROOT / "output/sv_fresh_holdout_audit_v1/audit_report.json").read_text())
    if fresh["status"] != "BLOCKED_FRESH_HOLDOUT_DATA_INSUFFICIENT":
        raise ValueError("fresh-holdout blocker was not preserved")
    if fresh["policy"]["fresh_manifest_generated"] is not False:
        raise ValueError("a fake fresh manifest was generated")
    if fresh["required_independence"] != {
        "speaker_independent": False,
        "utterance_independent": False,
        "noise_independent": True,
        "rir_independent": True,
    }:
        raise ValueError("fresh-holdout independence audit mismatch")

    report = {
        "schema_version": "sv_cross_domain_validation_v1",
        "artifact_validation": "PASS",
        "diagnosis_status": diagnosis["status"],
        "calibration_status": calibration["status"],
        "fresh_holdout_status": fresh["status"],
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
        "counts": {
            "external_rows": len(enriched),
            "false_accepts": len(false_accepts),
            "calibration_scored_rows": len(scores),
            "aggregation_candidates": len(expected_ablation),
        },
    }
    destination = diagnosis_dir / "validation_report.json"
    temporary = destination.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
