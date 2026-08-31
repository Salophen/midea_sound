#!/usr/bin/env python3
"""Independently validate a full HI-MIA multi-microphone gate run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.himia_sv import conditioned_dual_threshold_metrics, conditioned_threshold_metrics
from xh202615.himia_sv_full import FULL_SCHEMA_VERSION, gate_decision, sha256_file


def _close(left: float, right: float, *, atol: float = 1e-12) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=atol)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output/public_himia_sv_full_multimic_v1",
    )
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve(strict=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    thresholds = json.loads((output_dir / "locked_thresholds.json").read_text(encoding="utf-8"))
    if summary["schema_version"] != FULL_SCHEMA_VERSION:
        raise ValueError("unexpected summary schema")
    if summary["policy"]["test_used_for_selection"] is not False:
        raise ValueError("test data must not be used for threshold selection")

    for name, artifact in summary["artifacts"].items():
        if name == "embedding_shards":
            continue
        actual = sha256_file(output_dir / name)
        if actual != artifact["sha256"]:
            raise ValueError(f"artifact hash mismatch: {name}")

    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"scores": [], "labels": [], "single": [], "low": [], "high": []}
    )
    expected_routes: set[str] = set()
    trial_ids: set[str] = set()
    decision_counts = {"accept": 0, "reject": 0, "route": 0}
    scores_path = output_dir / "test_scores.csv"
    with scores_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            trial_id = row["trial_id"]
            if trial_id in trial_ids:
                raise ValueError(f"duplicate trial ID: {trial_id}")
            trial_ids.add(trial_id)
            protocol, mic = row["protocol"], row["mic"]
            locked = thresholds[protocol][mic]
            score = float(row["cosine_score"])
            low, high = float(row["low_threshold"]), float(row["high_threshold"])
            if not _close(low, float(locked["low_reject_threshold"])) or not _close(
                high, float(locked["high_accept_threshold"])
            ):
                raise ValueError(f"unlocked threshold in {trial_id}")
            expected = gate_decision(score, low=low, high=high)
            if row["decision"] != expected:
                raise ValueError(f"decision mismatch in {trial_id}")
            decision_counts[expected] += 1
            if expected == "route":
                expected_routes.add(trial_id)
            values = grouped[protocol]
            values["scores"].append(score)
            values["labels"].append(1 if row["official_label"] == "target" else 0)
            values["single"].append(float(locked["single_threshold"]))
            values["low"].append(low)
            values["high"].append(high)

    actual_routes: set[str] = set()
    routes_path = output_dir / "gray_zone_routes.csv"
    with routes_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            trial_id = row["trial_id"]
            if trial_id in actual_routes:
                raise ValueError(f"duplicate route ID: {trial_id}")
            if row["decision"] != "route" or row["route_reason"] != "speaker_score_between_protocol_mic_thresholds":
                raise ValueError(f"invalid route contract in {trial_id}")
            score, low, high = map(float, (row["cosine_score"], row["low_threshold"], row["high_threshold"]))
            if gate_decision(score, low=low, high=high) != "route":
                raise ValueError(f"non-gray score present in route artifact: {trial_id}")
            actual_routes.add(trial_id)
    if actual_routes != expected_routes:
        raise ValueError("route artifact is not the exact gray-zone subset")

    counts = summary["counts"]
    if len(trial_ids) != counts["test_trials"]:
        raise ValueError("test trial count mismatch")
    if len(actual_routes) != counts["gray_routes"]:
        raise ValueError("gray route count mismatch")
    if sum(decision_counts.values()) != counts["test_trials"]:
        raise ValueError("decision partition mismatch")

    protocol_metrics = {}
    for protocol, values in sorted(grouped.items()):
        scores = np.asarray(values["scores"], dtype=np.float64)
        labels = np.asarray(values["labels"], dtype=np.int64)
        single = conditioned_threshold_metrics(scores, labels, np.asarray(values["single"]))
        dual = conditioned_dual_threshold_metrics(
            scores, labels, np.asarray(values["low"]), np.asarray(values["high"])
        )
        protocol_metrics[protocol] = {"single": single, "dual": dual}

    by_group = summary["test"]["by_protocol_mic"]
    group_risks = []
    for protocol, mics in sorted(by_group.items()):
        for mic, metrics in sorted(mics.items()):
            dual = metrics["dual"]
            group_risks.append(
                {
                    "protocol": protocol,
                    "mic": mic,
                    "route_rate": dual["route_rate"],
                    "decided_accuracy": dual["decided_accuracy"],
                    "confident_false_accept_rate": dual["confident_false_accept_rate"],
                    "confident_false_reject_rate": dual["confident_false_reject_rate"],
                }
            )
    worst = {
        key: max(group_risks, key=lambda value: value[key])
        for key in ("route_rate", "confident_false_accept_rate", "confident_false_reject_rate")
    }
    worst["decided_accuracy"] = min(group_risks, key=lambda value: value["decided_accuracy"])

    target_error = float(summary["config"]["max_confident_error"])
    passing_groups = [
        value
        for value in group_risks
        if value["confident_false_accept_rate"] <= target_error
        and value["confident_false_reject_rate"] <= target_error
    ]
    pass_by_protocol = {
        protocol: sum(
            value["protocol"] == protocol
            and value["confident_false_accept_rate"] <= target_error
            and value["confident_false_reject_rate"] <= target_error
            for value in group_risks
        )
        for protocol in sorted(grouped)
    }
    gate_ready = len(passing_groups) == len(group_risks)

    report = {
        "schema_version": "himia_sv_full_artifact_validation_v1",
        "status": "PASS",
        "validated_summary_schema": FULL_SCHEMA_VERSION,
        "checks": {
            "artifact_hashes": "PASS",
            "unique_trial_ids": "PASS",
            "locked_thresholds": "PASS",
            "decision_partition": "PASS",
            "gray_route_exact_subset": "PASS",
            "gray_route_open_interval": "PASS",
            "test_not_used_for_selection": "PASS",
        },
        "counts": {**counts, "decision_counts": decision_counts},
        "protocol_metrics": protocol_metrics,
        "worst_groups": worst,
        "gate_readiness": {
            "status": "READY" if gate_ready else "HOLD",
            "criterion": "every protocol/microphone test group must keep both confident FAR and FRR at or below the dev calibration target",
            "target_confident_error": target_error,
            "passing_groups": len(passing_groups),
            "total_groups": len(group_risks),
            "passing_groups_by_protocol": pass_by_protocol,
        },
    }
    destination = output_dir / "validation_report.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(destination), **report}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
