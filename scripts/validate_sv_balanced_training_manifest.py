#!/usr/bin/env python3
"""Independently validate the development-only balanced SV training manifest."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.sv_grouped_development import balanced_training_weights


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _close(actual: float, expected: float, context: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"weight mismatch for {context}: {actual} != {expected}")


def main() -> int:
    config_path = REPO_ROOT / "configs/sv_expanded_public_dev_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = REPO_ROOT / config["output_dir"]
    expanded = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    report_path = output_dir / "training_manifest_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source_path = REPO_ROOT / report["source_manifest"]
    training_path = REPO_ROOT / report["training_manifest"]

    if report["schema_version"] != "sv_metric_training_manifest_v1":
        raise ValueError("unexpected training manifest schema")
    if report["status"] != "TRAINING_MANIFEST_READY_DEVELOPMENT_ONLY":
        raise ValueError("training manifest is not development-only ready")
    expected_provenance = {
        "expanded_config_sha256": sha256_file(config_path),
        "expanded_summary_sha256": sha256_file(output_dir / "summary.json"),
        "builder_sha256": sha256_file(REPO_ROOT / "scripts/build_sv_balanced_training_manifest.py"),
        "weight_implementation_sha256": sha256_file(
            REPO_ROOT / "xh202615/sv_grouped_development.py"
        ),
    }
    if report["source_provenance"] != expected_provenance:
        raise ValueError("training manifest producer provenance changed")
    if sha256_file(source_path) != report["source_manifest_sha256"]:
        raise ValueError("source manifest changed")
    if sha256_file(source_path) != expanded["artifacts"]["manifest"]["sha256"]:
        raise ValueError("training source is not the frozen expanded manifest")
    if sha256_file(training_path) != report["training_manifest_sha256"]:
        raise ValueError("training manifest changed")
    expected_policy = {
        "development_only": True,
        "alimeeting_used": False,
        "magicdata_public_test_used": False,
        "datasetA_used": False,
        "fresh_holdout_used": False,
        "secondary_resolver_unlock_allowed": False,
    }
    if report["policy"] != expected_policy:
        raise ValueError("training safety policy changed")

    source = _rows(source_path)
    training = _rows(training_path)
    if len(source) != len(training) or len(training) != report["counts"]["rows"]:
        raise ValueError("training/source row count mismatch")
    flattened = "\n".join(str(value).lower() for row in training for value in row.values())
    if "alimeeting" in flattened or "dataset/dataseta" in flattened or "public_test" in flattened:
        raise ValueError("forbidden data reached training manifest")
    if {row["dataset"] for row in training} != {"himia_dev", "magicdata_public_train"}:
        raise ValueError("unexpected training dataset")

    fold_map = {key: int(value) for key, value in expanded["fold_map"].items()}
    expected_weights = balanced_training_weights(source)
    weight_fields = tuple(expected_weights[0])
    source_fields = tuple(source[0])
    by_dataset: dict[str, float] = defaultdict(float)
    by_label: dict[str, float] = defaultdict(float)
    by_speaker: dict[tuple[str, str], float] = defaultdict(float)
    by_source_label: dict[tuple[str, str, str, str], float] = defaultdict(float)
    strict_oof_rows = 0
    for index, (source_row, row, expected) in enumerate(
        zip(source, training, expected_weights, strict=True)
    ):
        if any(row[field] != source_row[field] for field in source_fields):
            raise ValueError(f"source columns changed at row {index}")
        for field in weight_fields:
            _close(float(row[field]), float(expected[field]), f"row {index}.{field}")
        owner_fold = fold_map[row["owner_speaker_id"]]
        test_fold = fold_map[row["test_speaker_id"]]
        expected_eligible = owner_fold == test_fold
        actual_eligible = row["strict_oof_evaluation_eligible"].lower() == "true"
        if int(row["owner_fold"]) != owner_fold or int(row["test_speaker_fold"]) != test_fold:
            raise ValueError(f"fold binding mismatch at row {index}")
        if actual_eligible != expected_eligible:
            raise ValueError(f"strict OOF eligibility mismatch at row {index}")
        strict_oof_rows += int(actual_eligible)
        weight = float(row["sample_weight"])
        by_dataset[row["dataset"]] += weight
        by_label[row["label"]] += weight
        by_speaker[(row["dataset"], row["test_speaker_id"])] += weight
        by_source_label[
            (row["dataset"], row["test_speaker_id"], row["source_group_id"], row["label"])
        ] += weight

    _close(sum(by_dataset.values()), 1.0, "total")
    for dataset in sorted(by_dataset):
        _close(by_dataset[dataset], 0.5, f"dataset.{dataset}")
    for label in ("target", "nontarget"):
        _close(by_label[label], 0.5, f"label.{label}")
    speaker_counts = {
        dataset: len({speaker for row_dataset, speaker in by_speaker if row_dataset == dataset})
        for dataset in by_dataset
    }
    for (dataset, speaker), value in by_speaker.items():
        _close(value, 0.5 / speaker_counts[dataset], f"speaker.{dataset}.{speaker}")
    source_keys = {(dataset, speaker, group) for dataset, speaker, group, _ in by_source_label}
    for dataset, speaker, group in source_keys:
        target = by_source_label[(dataset, speaker, group, "target")]
        nontarget = by_source_label[(dataset, speaker, group, "nontarget")]
        _close(target, nontarget, f"class_balance.{dataset}.{speaker}.{group}")

    if strict_oof_rows != report["counts"]["strict_oof_rows"]:
        raise ValueError("strict OOF row count mismatch")
    validation = {
        "schema_version": "sv_metric_training_manifest_validation_v1",
        "artifact_validation": "PASS",
        "status": report["status"],
        "rows": len(training),
        "speakers": len(by_speaker),
        "source_groups": len(source_keys),
        "strict_oof_rows": strict_oof_rows,
        "weight_contract_validated": True,
        "fold_binding_validated": True,
        "source_order_and_values_validated": True,
        "forbidden_data_absent": True,
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    validation_path = output_dir / "training_manifest_validation.json"
    validation_path.write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(validation, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
