#!/usr/bin/env python3
"""Validate the targeted HI-MIA envelope policy and its routed artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.himia_sv_full import gate_decision, sha256_file
from xh202615.himia_sv_robust import cross_microphone_envelope, effective_threshold

SCHEMA_VERSION = "himia_sv_targeted_envelope_v3"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output/public_himia_sv_targeted_envelope_v3",
    )
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve(strict=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    summary = json.loads((output_dir / "summary.json").read_text())
    policy = json.loads((output_dir / "locked_policy.json").read_text())
    config = summary["config"]
    if summary["schema_version"] != SCHEMA_VERSION or policy["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unexpected targeted envelope schema")
    source_dir = (REPO_ROOT / config["source_robust_run"]).resolve(strict=True)
    source_summary = json.loads((source_dir / "summary.json").read_text())
    thresholds_path = source_dir / "locked_thresholds.json"
    thresholds = json.loads(thresholds_path.read_text())
    if sha256_file(thresholds_path) != policy["source_threshold_sha256"]:
        raise ValueError("source thresholds changed")
    for name, artifact in source_summary["artifacts"].items():
        if name == "dev_embedding_shards":
            continue
        if sha256_file(source_dir / name) != artifact["sha256"]:
            raise ValueError(f"source artifact hash mismatch: {name}")
    for name, artifact in summary["artifacts"].items():
        if sha256_file(output_dir / name) != artifact["sha256"]:
            raise ValueError(f"target artifact hash mismatch: {name}")

    calibration_rows = list(csv.DictReader((source_dir / "dev_calibration.csv").open(newline="")))
    if len(calibration_rows) != 96:
        raise ValueError("expected 96 protocol/microphone/distance calibration groups")
    if any(
        float(row["false_accept_upper_bound"]) > 0.01
        or float(row["false_reject_upper_bound"]) > 0.01
        for row in calibration_rows
    ):
        raise ValueError("dev confidence bound was violated")

    target_protocol = policy["target_protocol"]
    target_mics = tuple(policy["target_mics"])
    points = tuple(policy["test_points"])
    expected_envelope = cross_microphone_envelope(
        thresholds, protocol=target_protocol, points=points
    )
    if expected_envelope != policy["envelopes"][target_protocol]:
        raise ValueError("locked policy is not the exact cross-microphone envelope")

    actual_routes = {
        row["trial_id"]
        for row in csv.DictReader((output_dir / "gray_zone_routes.csv").open(newline=""))
    }
    override_rows = list(csv.DictReader((output_dir / "decision_overrides.csv").open(newline="")))
    actual_overrides = {row["trial_id"] for row in override_rows}
    if len(actual_overrides) != len(override_rows):
        raise ValueError("duplicate decision override")
    expected_routes: set[str] = set()
    expected_overrides: set[str] = set()
    decision_counts = {"accept": 0, "reject": 0, "route": 0}
    with (source_dir / "test_scores.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            low, high, _ = effective_threshold(
                thresholds,
                policy["envelopes"],
                protocol=row["protocol"],
                mic=row["mic"],
                point=row["test_point"],
                target_protocol=target_protocol,
                target_mics=target_mics,
            )
            decision = gate_decision(float(row["cosine_score"]), low=low, high=high)
            decision_counts[decision] += 1
            if decision == "route":
                expected_routes.add(row["trial_id"])
            if decision != row["decision"]:
                if row["protocol"] != target_protocol or row["mic"] not in target_mics:
                    raise ValueError("override escaped the pre-identified target groups")
                if decision != "route":
                    raise ValueError("conservative envelope produced a non-route override")
                expected_overrides.add(row["trial_id"])
    if actual_routes != expected_routes:
        raise ValueError("gray route artifact is not the exact policy subset")
    if actual_overrides != expected_overrides:
        raise ValueError("decision overrides are not exact")
    if decision_counts != summary["counts"]["decision_counts"]:
        raise ValueError("decision counts do not match summary")
    if len(actual_overrides) != summary["counts"]["decision_overrides"]:
        raise ValueError("override count does not match summary")

    targeted = summary["test"]["by_protocol_mic"][target_protocol]
    if any(
        targeted[mic]["confident_false_accept_rate"] > 0.01
        or targeted[mic]["confident_false_reject_rate"] > 0.01
        for mic in target_mics
    ):
        raise ValueError("target microphone still exceeds the exploratory 1% criterion")
    report = {
        "schema_version": "himia_sv_targeted_envelope_validation_v1",
        "status": "PASS",
        "checks": {
            "source_and_target_hashes": "PASS",
            "96_dev_confidence_bounds": "PASS",
            "cross_microphone_envelope_exact": "PASS",
            "route_exact_subset": "PASS",
            "overrides_target_only": "PASS",
            "overrides_only_expand_gray_zone": "PASS",
            "mic_04_15_below_one_percent": "PASS",
        },
        "counts": {
            "routes": len(actual_routes),
            "overrides": len(actual_overrides),
            "decision_counts": decision_counts,
        },
        "promotion_status": "HOLD_FRESH_HOLDOUT_REQUIRED",
        "reason": "target microphones were selected from the earlier evaluation; thresholds are dev-only, but final promotion needs unseen data",
    }
    destination = output_dir / "validation_report.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(destination), **report}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
