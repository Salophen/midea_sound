#!/usr/bin/env python3
"""Independently validate the locked SV generalization development artifacts."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv import conditioned_dual_threshold_metrics
from xh202615.himia_sv_full import gate_decision, shard_inventory
from xh202615.sv_cross_domain import binary_metrics
from xh202615.sv_score_normalization import utterance_session


EXPECTED_POLICY = {
    "development_only": True,
    "public_test_not_used_for_selection": True,
    "fresh_holdout_used": False,
    "speaker_encoder_frozen": True,
    "adaptive_snorm_repeated": False,
    "datasetA_used": False,
}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _assert_close(actual: object, expected: object, *, context: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"mapping keys differ: {context}")
        for key, value in expected.items():
            _assert_close(actual[key], value, context=f"{context}.{key}")
        return
    if isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            float(actual), expected, rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError(f"numeric mismatch: {context}: {actual!r} != {expected!r}")
        return
    if actual != expected:
        raise ValueError(f"value mismatch: {context}: {actual!r} != {expected!r}")


def _metrics(rows: list[dict[str, str]], low: float, high: float) -> dict[str, float]:
    scores = [float(row["score"]) for row in rows]
    labels = [1 if row["label"] == "target" else 0 for row in rows]
    result = dict(conditioned_dual_threshold_metrics(
        scores, labels, [low] * len(rows), [high] * len(rows)
    ))
    binary = binary_metrics(scores, labels, 0.5 * (low + high))
    result.update({
        f"binary_{name}": value
        for name, value in binary.items()
        if name not in {"count", "threshold"}
    })
    return result


def _selection_key(candidate: dict[str, object], minimum_coverage: float) -> tuple[object, ...]:
    validation = candidate["validation"]
    by_condition = validation["by_condition"]
    worst_error = max(
        max(value["confident_false_accept_rate"], value["confident_false_reject_rate"])
        for value in by_condition.values()
    )
    minimum_condition_coverage = min(value["decided_coverage"] for value in by_condition.values())
    return (
        bool(validation["all_condition_gates_pass"]),
        -worst_error,
        -max(0.0, minimum_coverage - minimum_condition_coverage),
        minimum_condition_coverage,
        validation["combined"]["decided_coverage"],
    )


def main() -> int:
    config_path = REPO_ROOT / "configs/sv_generalization_dev_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "sv_generalization_dev_v1":
        raise ValueError("unexpected config schema")
    if config.get("policy") != EXPECTED_POLICY:
        raise ValueError("development policy boundary changed")

    output_dir = REPO_ROOT / config["output_dir"]
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    selection = json.loads((output_dir / "selection_summary.json").read_text(encoding="utf-8"))
    locked = json.loads((output_dir / "locked_candidate.json").read_text(encoding="utf-8"))
    if summary.get("schema_version") != "sv_generalization_dev_v1":
        raise ValueError("unexpected summary schema")
    if selection.get("schema_version") != "sv_generalization_selection_v1":
        raise ValueError("unexpected selection schema")
    if locked.get("schema_version") != "sv_generalization_locked_candidate_v1":
        raise ValueError("unexpected locked-candidate schema")

    if summary.get("policy") != EXPECTED_POLICY:
        raise ValueError("summary policy boundary changed")
    if selection.get("selection_data") != config["selection_split"]:
        raise ValueError("candidate selection did not use the frozen validation split")
    if selection.get("public_test_labels_used") is not False:
        raise ValueError("public-test labels were used during candidate selection")
    if selection.get("adaptive_snorm_repeated") is not False:
        raise ValueError("failed adaptive s-norm was unexpectedly repeated")

    for name, metadata in summary["artifacts"].items():
        if name == "enrollment_embedding_shards":
            actual = shard_inventory(output_dir / name)
            if actual != metadata:
                raise ValueError("enrollment embedding shard inventory mismatch")
        elif sha256_file(output_dir / name) != metadata["sha256"]:
            raise ValueError(f"artifact hash mismatch: {name}")
    if locked["selection_summary_sha256"] != sha256_file(output_dir / "selection_summary.json"):
        raise ValueError("locked candidate does not bind the selection summary")
    if locked["enrollment_manifest_sha256"] != sha256_file(output_dir / "enrollment_manifest.csv"):
        raise ValueError("locked candidate does not bind the enrollment manifest")

    minimum_coverage = float(config["minimum_decided_coverage"])
    expected_enrollment = max(
        selection["enrollment_candidates"],
        key=lambda name: _selection_key(selection["enrollment_candidates"][name], minimum_coverage),
    )
    expected_normalization = max(
        selection["normalization_candidates"],
        key=lambda name: _selection_key(selection["normalization_candidates"][name], minimum_coverage),
    )
    if selection["selected_enrollment"] != expected_enrollment:
        raise ValueError("selected enrollment is inconsistent with the frozen selection rule")
    if selection["selected_normalization"] != expected_normalization:
        raise ValueError("selected score is inconsistent with the frozen selection rule")
    if locked["enrollment"] != expected_enrollment or locked["score"] != expected_normalization:
        raise ValueError("locked candidate differs from the validation-selected candidate")
    _assert_close(
        locked["calibration"],
        selection["normalization_candidates"][expected_normalization]["calibration"],
        context="locked.calibration",
    )

    source_manifest = _rows(REPO_ROOT / config["magicdata_manifest"])
    source_by_id = {row["utterance_id"]: row for row in source_manifest}
    pairs = _rows(REPO_ROOT / config["base_pairs_manifest"])
    all_test_ids = {row["test_utterance_id"] for row in pairs}
    enrollment = _rows(output_dir / "enrollment_manifest.csv")
    if len(enrollment) != 400:
        raise ValueError("enrollment manifest must contain 400 rows")
    if Counter(row["scheme"] for row in enrollment) != {
        "frozen5": 100, "diverse5": 100, "diverse10": 200
    }:
        raise ValueError("enrollment scheme counts changed")
    speakers = sorted({row["speaker_id"] for row in enrollment})
    if len(speakers) != 20:
        raise ValueError("expected all 20 MAGICDATA development speakers")
    per_speaker: dict[str, Counter[str]] = defaultdict(Counter)
    for row in enrollment:
        per_speaker[row["speaker_id"]][row["scheme"]] += 1
        source = source_by_id.get(row["utterance_id"])
        if source is None:
            raise ValueError(f"enrollment utterance is absent from source manifest: {row['utterance_id']}")
        if source["speaker_id"] != row["speaker_id"] or source["path"] != row["path"]:
            raise ValueError(f"enrollment source mapping mismatch: {row['utterance_id']}")
        if source["experiment_split"] != row["experiment_split"]:
            raise ValueError(f"enrollment split mismatch: {row['utterance_id']}")
        if utterance_session(row["utterance_id"]) != row["session_date"]:
            raise ValueError(f"enrollment session mismatch: {row['utterance_id']}")
        if row["utterance_id"] in all_test_ids or row["excluded_from_all_test_utterances"] != "True":
            raise ValueError(f"enrollment/test utterance leakage: {row['utterance_id']}")
    if any(counts != Counter({"frozen5": 5, "diverse5": 5, "diverse10": 10}) for counts in per_speaker.values()):
        raise ValueError("per-speaker enrollment counts changed")

    domain = _rows(REPO_ROOT / config["domain_manifest"])
    expected_audit = {
        row["row_id"]: row for row in domain if row["split"] == config["audit_split"]
    }
    audit = _rows(output_dir / "audit_scores.csv")
    if len(audit) != 720 or set(row["row_id"] for row in audit) != set(expected_audit):
        raise ValueError("audit rows are not the exact frozen public-test split")
    if len({row["row_id"] for row in audit}) != len(audit):
        raise ValueError("duplicate audit row IDs")
    low = float(locked["calibration"]["low_reject_threshold"])
    high = float(locked["calibration"]["high_accept_threshold"])
    for row in audit:
        source = expected_audit[row["row_id"]]
        for field in ("condition", "owner_speaker_id", "test_speaker_id", "label"):
            if row[field] != source[field]:
                raise ValueError(f"audit source mismatch: {row['row_id']}:{field}")
        if row["enrollment_candidate"] != locked["enrollment"] or row["score_name"] != locked["score"]:
            raise ValueError(f"audit candidate mismatch: {row['row_id']}")
        if not math.isclose(float(row["low_threshold"]), low) or not math.isclose(
            float(row["high_threshold"]), high
        ):
            raise ValueError(f"audit threshold mismatch: {row['row_id']}")
        expected_decision = gate_decision(float(row["score"]), low=low, high=high)
        if row["decision"] != expected_decision:
            raise ValueError(f"audit decision mismatch: {row['row_id']}")

    conditions = tuple(config["conditions"])
    if Counter(row["condition"] for row in audit) != Counter({condition: 120 for condition in conditions}):
        raise ValueError("audit condition balance changed")
    actual_combined = _metrics(audit, low, high)
    actual_by_condition = {
        condition: _metrics([row for row in audit if row["condition"] == condition], low, high)
        for condition in conditions
    }
    _assert_close(summary["development_audit"]["combined"], actual_combined, context="audit.combined")
    _assert_close(summary["development_audit"]["by_condition"], actual_by_condition, context="audit.by_condition")
    actual_all_pass = all(
        value["confident_false_accept_rate"] <= float(config["max_confident_error"])
        and value["confident_false_reject_rate"] <= float(config["max_confident_error"])
        and value["decided_coverage"] >= minimum_coverage
        for value in actual_by_condition.values()
    )
    if actual_all_pass or summary["development_audit"]["all_condition_gates_pass"] is not False:
        raise ValueError("failed development audit was not preserved")

    if summary.get("status") != "DEVELOPMENT_CANDIDATE_LOCKED_NOT_PROMOTED":
        raise ValueError("development status mismatch")
    for payload in (summary, locked):
        if payload.get("promotion_status") != "BLOCKED_FRESH_HOLDOUT_REQUIRED":
            raise ValueError("fresh-holdout blocker was not preserved")
        if payload.get("secondary_resolver_unlock_allowed") is not False:
            raise ValueError("development evidence illegally unlocks the secondary resolver")
    if locked.get("fresh_holdout_validated") is not False:
        raise ValueError("development audit was mislabeled as fresh holdout")

    report = {
        "schema_version": "sv_generalization_dev_validation_v1",
        "artifact_validation": "PASS",
        "selection_data": config["selection_split"],
        "audit_data": config["audit_split"],
        "selected_enrollment": locked["enrollment"],
        "selected_score": locked["score"],
        "enrollment_test_utterance_overlap": 0,
        "development_audit_all_condition_gates_pass": False,
        "failed_conditions": [
            condition for condition, value in actual_by_condition.items()
            if value["confident_false_accept_rate"] > float(config["max_confident_error"])
            or value["confident_false_reject_rate"] > float(config["max_confident_error"])
            or value["decided_coverage"] < minimum_coverage
        ],
        "counts": {
            "speakers": len(speakers),
            "enrollment_rows": len(enrollment),
            "audit_rows": len(audit),
            "embedding_shards": shard_inventory(output_dir / "enrollment_embedding_shards")["count"],
        },
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    destination = output_dir / "validation_report.json"
    temporary = destination.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
