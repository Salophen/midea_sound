#!/usr/bin/env python3
"""Validate balanced quality-calibration OOF artifacts and safety boundaries."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sv_expanded_public_dev import _metric_summary
from xh202615.experiment_freeze import sha256_file
from xh202615.sv_balanced_calibration import FEATURE_NAMES


def _rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows: list[dict[str, object]] = list(csv.DictReader(handle))
    numeric = (
        "label_value", "speech_duration", "snr_proxy_db", *FEATURE_NAMES,
        "sample_weight", "fold", "score", "low_threshold", "high_threshold",
    )
    for row in rows:
        for field in numeric:
            row[field] = float(row[field])
    return rows


def _assert_close(actual: object, expected: object, context: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"mapping mismatch: {context}")
        for key, value in expected.items():
            _assert_close(actual[key], value, f"{context}.{key}")
    elif isinstance(expected, float):
        if not isinstance(actual, (float, int)) or not math.isclose(
            float(actual), expected, rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError(f"numeric mismatch: {context}")
    elif actual != expected:
        raise ValueError(f"value mismatch: {context}")


def main() -> int:
    config_path = REPO_ROOT / "configs/sv_balanced_quality_calibration_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = REPO_ROOT / config["output_dir"]
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    source_config = json.loads((REPO_ROOT / config["source_config"]).read_text(encoding="utf-8"))
    source_summary = json.loads(
        (REPO_ROOT / source_config["output_dir"] / "summary.json").read_text(encoding="utf-8")
    )
    scores_path = output_dir / "oof_scores.csv"
    models_path = output_dir / "fold_models.json"
    if sha256_file(scores_path) != summary["artifacts"]["oof_scores.csv"]["sha256"]:
        raise ValueError("OOF score artifact changed")
    if sha256_file(models_path) != summary["artifacts"]["fold_models.json"]["sha256"]:
        raise ValueError("fold-model artifact changed")
    if sha256_file(config_path) != summary["artifacts"]["config"]["sha256"]:
        raise ValueError("calibration config changed")
    training_path = REPO_ROOT / config["training_manifest"]
    if sha256_file(training_path) != summary["artifacts"]["training_manifest"]["sha256"]:
        raise ValueError("balanced training manifest changed")
    training_report_path = REPO_ROOT / config["training_manifest_report"]
    if sha256_file(training_report_path) != summary["artifacts"]["training_manifest_report"]["sha256"]:
        raise ValueError("balanced training manifest report changed")
    training_validation_path = REPO_ROOT / config["training_manifest_validation"]
    training_validation = json.loads(training_validation_path.read_text(encoding="utf-8"))
    if training_validation["artifact_validation"] != "PASS":
        raise ValueError("training manifest validation is not PASS")
    if sha256_file(training_validation_path) != summary["artifacts"]["training_manifest_validation"]["sha256"]:
        raise ValueError("training manifest validation changed")
    if summary["policy"] != config["policy"]:
        raise ValueError("policy mismatch")
    if summary["secondary_resolver_unlock_allowed"] is not False:
        raise ValueError("development calibration illegally unlocks resolver")
    if summary["promotion_status"] != "BLOCKED_FRESH_HOLDOUT_REQUIRED":
        raise ValueError("promotion boundary changed")

    rows = _rows(scores_path)
    if len(rows) != summary["counts"]["oof_rows"]:
        raise ValueError("OOF row count mismatch")
    flattened = "\n".join(str(value).lower() for row in rows for value in row.values())
    if "alimeeting" in flattened or "dataset/dataseta" in flattened or "public_test" in flattened:
        raise ValueError("forbidden data leaked into OOF")
    fold_map = {key: int(value) for key, value in source_summary["fold_map"].items()}
    for index, row in enumerate(rows):
        if not all(math.isfinite(float(row[field])) for field in FEATURE_NAMES):
            raise ValueError(f"non-finite feature at row {index}")
        fold = int(row["fold"])
        if fold_map[str(row["owner_speaker_id"])] != fold:
            raise ValueError(f"owner is not held out at row {index}")
        if fold_map[str(row["test_speaker_id"])] != fold:
            raise ValueError(f"test speaker is not held out at row {index}")
        score = float(row["score"])
        expected = (
            "accept" if score >= float(row["high_threshold"])
            else "reject" if score <= float(row["low_threshold"])
            else "route"
        )
        if row["decision"] != expected:
            raise ValueError(f"decision mismatch at row {index}")

    recomputed = _metric_summary(
        rows,
        tuple(source_summary["conditions"]),
        error_max=float(config["max_confident_error"]),
        coverage_min=float(config["minimum_decided_coverage"]),
    )
    _assert_close(recomputed, summary["result"], "result")
    eligible = bool(recomputed["all_condition_gates_pass"])
    if eligible != summary["candidate_eligible_for_new_fresh_holdout"]:
        raise ValueError("candidate eligibility mismatch")
    expected_status = (
        "BALANCED_QUALITY_CANDIDATE_READY_FOR_NEW_FRESH_HOLDOUT"
        if eligible else "BALANCED_QUALITY_NO_ROBUST_CANDIDATE"
    )
    if summary["status"] != expected_status:
        raise ValueError("candidate status mismatch")

    report = {
        "schema_version": "sv_balanced_quality_calibration_validation_v1",
        "artifact_validation": "PASS",
        "status": summary["status"],
        "candidate_eligible_for_new_fresh_holdout": eligible,
        "strict_speaker_oof_validated": True,
        "balanced_training_manifest_validated": True,
        "forbidden_data_absent": True,
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
