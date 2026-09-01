#!/usr/bin/env python3
"""Validate expanded public SV development artifacts and safety boundaries."""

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
from xh202615.himia_sv_full import shard_inventory
from xh202615.sv_grouped_development import dual_metrics, source_group_error_metrics


def _rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows: list[dict[str, object]] = list(csv.DictReader(handle))
    for row in rows:
        for field in ("score", "low_threshold", "high_threshold", "speech_duration", "snr_proxy_db"):
            if field in row:
                row[field] = float(row[field])
        if "label_value" in row:
            row["label_value"] = int(row["label_value"])
        if "fold" in row:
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


def main() -> int:
    config_path = REPO_ROOT / "configs/sv_expanded_public_dev_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = REPO_ROOT / config["output_dir"]
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    manifest_path = REPO_ROOT / config["manifest_path"]
    oof_path = output_dir / "oof_scores.csv"
    if summary["artifacts"]["manifest"]["sha256"] != sha256_file(manifest_path):
        raise ValueError("expanded manifest changed")
    if summary["artifacts"]["oof_scores.csv"]["sha256"] != sha256_file(oof_path):
        raise ValueError("expanded OOF scores changed")
    if summary["source_provenance"]["config_sha256"] != sha256_file(config_path):
        raise ValueError("expanded config changed")
    for path, expected in summary["source_provenance"]["embedding_shards"].items():
        if shard_inventory(REPO_ROOT / path) != expected:
            raise ValueError(f"embedding shard inventory changed: {path}")
    if summary["policy"] != config["policy"]:
        raise ValueError("policy mismatch")
    if summary["secondary_resolver_unlock_allowed"] is not False:
        raise ValueError("development output illegally unlocks secondary resolver")
    if summary["promotion_status"] != "BLOCKED_FRESH_HOLDOUT_REQUIRED":
        raise ValueError("promotion boundary changed")

    manifest = _rows(manifest_path)
    if len(manifest) != summary["counts"]["trial_rows"]:
        raise ValueError("manifest row count mismatch")
    if set(row["dataset"] for row in manifest) != {"himia_dev", "magicdata_public_train"}:
        raise ValueError("unexpected development dataset")
    flattened = "\n".join(str(value).lower() for row in manifest for value in row.values())
    if "alimeeting" in flattened or "dataset/dataseta" in flattened or "public_test" in flattened:
        raise ValueError("forbidden data leaked into expanded development")
    by_view: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in manifest:
        by_view[str(row["view_id"])].append(row)
    for view, values in by_view.items():
        if len(values) != 6 or Counter(row["label"] for row in values) != Counter({"nontarget": 5, "target": 1}):
            raise ValueError(f"hard-negative trial set malformed: {view}")
        if sorted(int(row["hard_negative_rank"]) for row in values) != list(range(6)):
            raise ValueError(f"hard-negative ranks malformed: {view}")

    oof = _rows(oof_path)
    selected = summary["selected_candidate"]
    selected_rows = [row for row in oof if row["candidate"] == selected]
    fold_map = {key: int(value) for key, value in summary["fold_map"].items()}
    for row in oof:
        fold = int(row["fold"])
        if fold_map[str(row["owner_speaker_id"])] != fold or fold_map[str(row["test_speaker_id"])] != fold:
            raise ValueError("OOF row is not strictly speaker-disjoint")
        score = float(row["score"])
        expected = (
            "accept" if score >= float(row["high_threshold"])
            else "reject" if score <= float(row["low_threshold"])
            else "route"
        )
        if row["decision"] != expected:
            raise ValueError(f"decision mismatch: {row['view_id']}")
    conditions = tuple(summary["conditions"])
    recomputed = {
        "combined": dual_metrics(selected_rows),
        "by_condition": {
            condition: dual_metrics([row for row in selected_rows if row["condition"] == condition])
            for condition in conditions
        },
        "by_dataset": {
            dataset: dual_metrics([row for row in selected_rows if row["dataset"] == dataset])
            for dataset in sorted({str(row["dataset"]) for row in selected_rows})
        },
        "source_group_metrics": source_group_error_metrics(selected_rows),
    }
    for key, value in recomputed.items():
        _assert_close(value, summary["selected_result"][key], f"selected.{key}")
    passed = summary["selected_result"]["all_condition_gates_pass"]
    if summary["candidate_eligible_for_new_fresh_holdout"] != passed:
        raise ValueError("Fresh Holdout eligibility does not match OOF result")
    if not passed and summary["status"] != "EXPANDED_DEVELOPMENT_NO_ROBUST_CANDIDATE":
        raise ValueError("failed OOF did not veto status")

    report = {
        "schema_version": "sv_expanded_public_dev_validation_v1",
        "artifact_validation": "PASS",
        "status": summary["status"],
        "selected_candidate": selected,
        "speaker_count": summary["counts"]["speakers"],
        "source_group_count": summary["counts"]["source_groups"],
        "candidate_eligible_for_new_fresh_holdout": passed,
        "alimeeting_used": False,
        "magicdata_public_test_used": False,
        "datasetA_used": False,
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
