#!/usr/bin/env python3
"""Derive a no-performance far-enrollment ablation from the frozen protocol."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/manifests/sv_new_dev_v1"
OUT = ROOT / "output/sv_new_dev_v1/protocol"
FIELDS = (
    "protocol_sample_id", "dataset", "speaker_id", "speaker_key", "role",
    "condition", "session_id", "channel", "path", "segment_start", "segment_end",
    "duration", "view_group_id", "audio_sha256", "source_near_protocol_sample_id",
    "selection_basis",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    near_path = DATA / "aishell5_dev_protocol.csv"
    source_path = DATA / "aishell5_dev_manifest.csv"
    frozen = json.loads((OUT / "protocol_freeze.json").read_text(encoding="utf-8"))
    if frozen["protocol_manifests"][str(near_path.relative_to(ROOT))] != sha256(near_path):
        raise ValueError("near enrollment protocol changed after freeze")
    source_by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(source_path):
        if row["acoustic_domain"] == "far_field" and row["channel"] in {"01", "02", "03", "04"}:
            source_by_group[row["view_group_id"]].append(row)
    derived = []
    missing = []
    near_enrollment = [row for row in read_csv(near_path) if row["role"] == "enrollment"]
    for near in near_enrollment:
        views = sorted(source_by_group[near["view_group_id"]], key=lambda row: row["channel"])
        if not views:
            missing.append({
                "speaker_id": near["speaker_id"], "session_id": near["session_id"],
                "view_group_id": near["view_group_id"],
                "reason": "no exact synchronized far annotation",
            })
            continue
        if [row["channel"] for row in views] != ["01", "02", "03", "04"]:
            raise ValueError(f"incomplete annotated far views: {near['view_group_id']}")
        for row in views:
            derived.append({
                "protocol_sample_id": f"far_enrollment::{row['sample_id']}",
                "dataset": "aishell5_dev", "speaker_id": row["speaker_id"],
                "speaker_key": row["speaker_key"], "role": "far_enrollment_ablation",
                "condition": "far_annotated_mic01_04", "session_id": row["session_id"],
                "channel": row["channel"], "path": row["path"],
                "segment_start": row["segment_start"], "segment_end": row["segment_end"],
                "duration": row["duration"], "view_group_id": row["view_group_id"],
                "audio_sha256": row["audio_sha256"],
                "source_near_protocol_sample_id": near["protocol_sample_id"],
                "selection_basis": "exact_frozen_near_view_group_and_annotated_mic01_04_no_performance",
            })
    ids = [row["protocol_sample_id"] for row in derived]
    validation = {
        "schema_version": "aishell_far_enrollment_ablation_protocol_v1",
        "status": "FROZEN_FOR_DESCRIPTIVE_ABLATION",
        "row_count": len(derived), "speaker_count": len({row["speaker_id"] for row in derived}),
        "mapped_near_group_count": len({row["view_group_id"] for row in derived}),
        "unmapped_near_group_count": len(missing), "unmapped_near_groups": missing,
        "channels": sorted({row["channel"] for row in derived}),
        "duplicate_sample_ids": len(ids) - len(set(ids)),
        "selection_uses_scores": False, "candidate_trained": False,
        "threshold_tuned": False, "alimeeting_accessed": False,
    }
    if (
        len(derived) != 276 or validation["speaker_count"] != 6
        or validation["mapped_near_group_count"] != 69
        or validation["unmapped_near_group_count"] != 3
        or validation["duplicate_sample_ids"] != 0
    ):
        raise ValueError(json.dumps(validation, ensure_ascii=False))
    for target in (DATA, OUT):
        write_csv(target / "aishell5_far_enrollment_ablation.csv", derived)
        write_json(target / "aishell5_far_enrollment_ablation_validation.json", validation)
    freeze = {
        **validation,
        "source_near_protocol_sha256": sha256(near_path),
        "source_segment_manifest_sha256": sha256(source_path),
        "derived_manifest_sha256": sha256(DATA / "aishell5_far_enrollment_ablation.csv"),
        "future_mutation_after_ablation_scoring_allowed": False,
    }
    write_json(OUT / "aishell5_far_enrollment_ablation_freeze.json", freeze)
    print(json.dumps({key: validation[key] for key in (
        "status", "row_count", "speaker_count", "mapped_near_group_count",
        "unmapped_near_group_count", "channels",
    )}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
