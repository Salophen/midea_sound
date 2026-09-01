#!/usr/bin/env python3
"""Independently validate the cross-view SV development manifest."""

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

from scripts.run_sv_expanded_public_dev import _load_embeddings
from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv_full import shard_inventory
from xh202615.public_data_inventory import parse_himia_filename
from xh202615.sv_cross_view_metric import cross_view_weights, himia_capture_slot


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    config_path = REPO_ROOT / "configs/sv_cross_view_metric_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_config_path = REPO_ROOT / config["source_config"]
    source = json.loads(source_config_path.read_text(encoding="utf-8"))
    source_summary_path = REPO_ROOT / source["output_dir"] / "summary.json"
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    output_dir = REPO_ROOT / config["output_dir"]
    report_path = output_dir / "cross_view_manifest_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest_path = REPO_ROOT / report["manifest"]
    expected_provenance = {
        "config_sha256": sha256_file(config_path),
        "source_config_sha256": sha256_file(source_config_path),
        "source_summary_sha256": sha256_file(source_summary_path),
        "builder_sha256": sha256_file(REPO_ROOT / "scripts/build_sv_cross_view_manifest.py"),
        "embedding_shards": {
            path: shard_inventory(REPO_ROOT / path)
            for path in source["himia"]["embedding_shards"] + source["magicdata"]["embedding_shards"]
        },
    }
    if report["source_provenance"] != expected_provenance:
        raise ValueError("cross-view producer provenance changed")
    if sha256_file(manifest_path) != report["manifest_sha256"]:
        raise ValueError("cross-view manifest changed")
    if report["policy"] != config["policy"]:
        raise ValueError("cross-view policy mismatch")
    if report["secondary_resolver_unlock_allowed"] is not False:
        raise ValueError("cross-view data illegally unlocks resolver")

    rows = _rows(manifest_path)
    if len(rows) != report["counts"]["rows"]:
        raise ValueError("cross-view row count mismatch")
    flattened = "\n".join(str(value).lower() for row in rows for value in row.values())
    if "alimeeting" in flattened or "dataset/dataseta" in flattened or "public_test" in flattened:
        raise ValueError("forbidden data reached cross-view manifest")
    embeddings = _load_embeddings(
        source["himia"]["embedding_shards"] + source["magicdata"]["embedding_shards"]
    )
    fold_map = {key: int(value) for key, value in source_summary["fold_map"].items()}
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for index, row in enumerate(rows):
        path = (REPO_ROOT / row["path"]).resolve(strict=True)
        if str(path) not in embeddings:
            raise ValueError(f"missing frozen embedding at row {index}")
        if int(row["speaker_fold"]) != fold_map[row["speaker_id"]]:
            raise ValueError(f"speaker-fold mismatch at row {index}")
        groups[row["source_group_id"]].append(row)
    magic_conditions = {
        "clean", "noise_10db", "noise_5db", "real_rir",
        "real_rir_noise_5db", "simulated_rir",
    }
    for group, values in groups.items():
        if len({row["speaker_id"] for row in values}) != 1:
            raise ValueError(f"source group crosses speakers: {group}")
        if values[0]["dataset"] == "himia_dev":
            if len(values) != 2 or {row["device"] for row in values} != {"mic04", "mic15"}:
                raise ValueError(f"HI-MIA synchronized pair malformed: {group}")
            if len({row["distance_point"] for row in values}) != 1:
                raise ValueError(f"HI-MIA pair crosses distance points: {group}")
            parsed = [parse_himia_filename(Path(row["path"]).name) for row in values]
            if any(value is None for value in parsed):
                raise ValueError(f"HI-MIA filename parse failed: {group}")
            slots = {himia_capture_slot(value) for value in parsed if value is not None}
            if slots != {int(values[0]["capture_slot"])}:
                raise ValueError(f"HI-MIA synchronized slot mismatch: {group}")
        elif values[0]["dataset"] == "magicdata_public_train":
            if len(values) != 6 or {row["condition"] for row in values} != magic_conditions:
                raise ValueError(f"MAGICDATA six-condition group malformed: {group}")
        else:
            raise ValueError(f"unexpected cross-view dataset: {values[0]['dataset']}")

    expected_weights = cross_view_weights(rows)
    for index, (row, expected) in enumerate(zip(rows, expected_weights, strict=True)):
        if not math.isclose(float(row["sample_weight"]), expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"cross-view weight mismatch at row {index}")
    by_dataset = defaultdict(float)
    for row in rows:
        by_dataset[row["dataset"]] += float(row["sample_weight"])
    if any(not math.isclose(value, 0.5, rel_tol=1e-10, abs_tol=1e-12) for value in by_dataset.values()):
        raise ValueError("cross-view dataset mass is not balanced")
    if dict(sorted(Counter(len(value) for value in groups.values()).items())) != {
        int(key): value for key, value in report["counts"]["group_size_histogram"].items()
    }:
        raise ValueError("cross-view group histogram mismatch")

    validation = {
        "schema_version": "sv_cross_view_training_manifest_validation_v1",
        "artifact_validation": "PASS",
        "status": report["status"],
        "rows": len(rows),
        "source_groups": len(groups),
        "synchronized_himia_pairs": sum(
            1 for values in groups.values() if values[0]["dataset"] == "himia_dev"
        ),
        "magicdata_six_condition_groups": sum(
            1 for values in groups.values() if values[0]["dataset"] == "magicdata_public_train"
        ),
        "embedding_coverage_validated": True,
        "speaker_fold_binding_validated": True,
        "weight_contract_validated": True,
        "forbidden_data_absent": True,
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    validation_path = output_dir / "cross_view_manifest_validation.json"
    validation_path.write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(validation, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
