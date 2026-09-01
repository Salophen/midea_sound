#!/usr/bin/env python3
"""Independently validate grouped-consistency SV development artifacts."""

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
from xh202615.sv_grouped_development import dual_metrics, source_group_error_metrics


def _rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows: list[dict[str, object]] = list(csv.DictReader(handle))
    for row in rows:
        row["label_value"] = int(row["label_value"])
        for field in ("score", "low_threshold", "high_threshold", "snr_proxy_db"):
            row[field] = float(row[field])
        row["fold"] = int(row["fold"])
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


def _summary(rows: list[dict[str, object]], conditions: tuple[str, ...]) -> dict[str, object]:
    return {
        "combined": dual_metrics(rows),
        "by_condition": {
            condition: dual_metrics([row for row in rows if row["condition"] == condition])
            for condition in conditions
        },
        "source_group_metrics": source_group_error_metrics(rows),
    }


def main() -> int:
    config = json.loads(
        (REPO_ROOT / "configs/sv_grouped_consistency_dev_v1.json").read_text(encoding="utf-8")
    )
    output_dir = REPO_ROOT / config["output_dir"]
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    selection = json.loads((output_dir / "selection_summary.json").read_text(encoding="utf-8"))
    locked = json.loads((output_dir / "locked_candidate.json").read_text(encoding="utf-8"))
    if summary["status"] not in {
        "DEVELOPMENT_NO_ROBUST_OOF_CANDIDATE",
        "DEVELOPMENT_CANDIDATE_AUDIT_PASS_NOT_PROMOTED",
        "DEVELOPMENT_CANDIDATE_REJECTED_BY_VALIDATION_AUDIT",
    }:
        raise ValueError("invalid development status")
    if selection["public_test_read"] is not False or selection["alimeeting_read"] is not False:
        raise ValueError("consumed holdout boundary changed")
    if locked["selection_summary_sha256"] != sha256_file(output_dir / "selection_summary.json"):
        raise ValueError("locked candidate is not bound to selection")
    if locked["source_features_sha256"] != sha256_file(REPO_ROOT / config["source_features"]):
        raise ValueError("source feature artifact changed")
    if locked["secondary_resolver_unlock_allowed"] is not False:
        raise ValueError("development artifact illegally unlocks secondary resolver")
    if locked["oof_all_condition_gates_pass"] is False and locked["candidate_eligible_for_fresh_holdout"] is not False:
        raise ValueError("OOF-failed candidate was marked eligible for fresh holdout")
    if summary["promotion_status"] != "BLOCKED_FRESH_HOLDOUT_REQUIRED":
        raise ValueError("promotion boundary changed")
    for name, expected in summary["artifacts"].items():
        if sha256_file(output_dir / name) != expected["sha256"]:
            raise ValueError(f"artifact hash mismatch: {name}")

    oof = _rows(output_dir / "oof_scores.csv")
    audit = _rows(output_dir / "validation_audit_scores.csv")
    forbidden = tuple(value.lower() for value in config["forbidden_path_fragments"])
    for row in oof + audit:
        text = "\n".join(str(value).lower() for value in row.values())
        if any(value in text for value in forbidden):
            raise ValueError("forbidden data source appears in score artifacts")
        score = float(row["score"])
        expected_decision = (
            "accept" if score >= float(row["high_threshold"])
            else "reject" if score <= float(row["low_threshold"])
            else "route"
        )
        if row["decision"] != expected_decision:
            raise ValueError(f"decision mismatch: {row['row_id']}")

    selected = summary["selected_candidate"]
    selected_oof = [row for row in oof if row["candidate"] == selected]
    conditions = tuple(config["conditions"])
    recomputed_oof = _summary(selected_oof, conditions)
    recomputed_audit = _summary(audit, conditions)
    for key in ("combined", "by_condition", "source_group_metrics"):
        _assert_close(recomputed_oof[key], summary["oof_selection"][key], f"oof.{key}")
        _assert_close(recomputed_audit[key], summary["validation_audit"][key], f"audit.{key}")
    if summary["oof_selection"]["all_condition_gates_pass"] is False and summary["status"] != "DEVELOPMENT_NO_ROBUST_OOF_CANDIDATE":
        raise ValueError("OOF failure did not veto the development status")

    report = {
        "schema_version": "sv_grouped_consistency_validation_v1",
        "artifact_validation": "PASS",
        "status": summary["status"],
        "selected_candidate": selected,
        "oof_all_condition_gates_pass": summary["oof_selection"]["all_condition_gates_pass"],
        "validation_audit_all_condition_gates_pass": summary["validation_audit"]["all_condition_gates_pass"],
        "public_test_read": False,
        "alimeeting_read": False,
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
