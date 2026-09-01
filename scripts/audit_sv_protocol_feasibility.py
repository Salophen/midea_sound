#!/usr/bin/env python3
"""Audit frozen SV protocol subgroup feasibility without reading performance scores."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.sv_grouped_development import promotion_subgroup_audit


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    manifest_dir = REPO_ROOT / "data/manifests/alimeeting_fresh_holdout_v1"
    target_path = manifest_dir / "target_trials.csv"
    impostor_path = manifest_dir / "impostor_trials.csv"
    protocol_path = manifest_dir / "protocol.json"
    rows = _rows(target_path) + _rows(impostor_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    report = {
        "schema_version": "sv_protocol_feasibility_postmortem_v1",
        "diagnosis_only": True,
        "performance_scores_read": False,
        "frozen_protocol_modified": False,
        "protocol_hashes": {
            "target_trials.csv": sha256_file(target_path),
            "impostor_trials.csv": sha256_file(impostor_path),
            "protocol.json": sha256_file(protocol_path),
        },
        "decision_policy": protocol["decision_policy"],
        "meeting_audit": promotion_subgroup_audit(rows, subgroup_field="meeting_id"),
        "channel_audit": promotion_subgroup_audit(rows, subgroup_field="channel"),
        "state_consistency": {
            "protocol_performance_evaluated": protocol["performance_evaluated"],
            "protocol_locked_evaluation_allowed": protocol["locked_evaluation_allowed"],
            "evaluation_artifact_exists": (
                REPO_ROOT / "output/alimeeting_fresh_holdout_v1/evaluation/metrics.json"
            ).exists(),
            "issue": "FROZEN_PRE_EVALUATION_STATE_REQUIRES_SEPARATE_AUTHORIZATION_AND_CLAIM_ARTIFACT",
        },
    }
    report["pre_freeze_feasibility_pass"] = bool(
        report["meeting_audit"]["pass"] and report["channel_audit"]["pass"]
    )
    output_dir = REPO_ROOT / "output/sv_protocol_postmortem_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "alimeeting_feasibility.json"
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "pre_freeze_feasibility_pass": report["pre_freeze_feasibility_pass"],
        "meeting_failures": [
            name for name, value in report["meeting_audit"]["subgroups"].items()
            if not value["promotion_metrics_defined"]
        ],
        "performance_scores_read": False,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
