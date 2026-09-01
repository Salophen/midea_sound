#!/usr/bin/env python3
"""Independently validate the frozen AliMeeting protocol without scoring it."""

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


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    config = json.loads((REPO_ROOT / "configs/alimeeting_fresh_holdout_v1.json").read_text())
    output_dir = REPO_ROOT / config["output_dir"]
    manifest_dir = REPO_ROOT / config["manifest_dir"]
    inventory = json.loads((output_dir / "audit/inventory.json").read_text())
    protocol = json.loads((manifest_dir / "protocol.json").read_text())
    seal_path = output_dir / "freeze/freeze_seal.json"
    seal = json.loads(seal_path.read_text())
    if seal.get("status") != "FROZEN_PRE_EVALUATION" or seal.get("performance_evaluated") is not False:
        raise ValueError("freeze seal is not pre-evaluation only")
    for relative, expected in seal["sealed_files"].items():
        path = Path(relative)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if sha256_file(path) != expected["sha256"] or path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"sealed file changed: {relative}")

    expected_eligibility = {
        "seen_in_pretraining": "UNKNOWN",
        "seen_in_finetuning": "NO",
        "seen_in_calibration": "NO",
        "seen_in_project_development": "NO",
        "eligible_as_strict_fresh_holdout": "CONDITIONAL",
        "designation": "PUBLIC CROSS-DEVICE HOLDOUT",
        "limitation": (
            "Local metadata identifies CN-Celeb training but does not provide a complete file-level "
            "pretraining manifest proving zero AliMeeting exposure."
        ),
    }
    if inventory["provenance"]["eligibility"] != expected_eligibility:
        raise ValueError("eligibility conclusion changed")
    if inventory["stage"] != "PRE_EVALUATION_INVENTORY_NO_SCORES":
        raise ValueError("inventory contains performance evidence")
    if inventory["counts"] != {
        "eligible_single_speaker_pieces": 2427,
        "far_annotation_files": 8,
        "far_audio_files": 8,
        "far_channels_per_file": [8],
        "meetings": 8,
        "near_annotation_files": 25,
        "near_audio_files": 25,
        "raw_annotated_segments": 6457,
        "speakers": 25,
        "speakers_crossing_meetings": 0,
    }:
        raise ValueError("inventory counts changed")
    if inventory["annotation_audit"] != {
        "exact_duplicate_segment_count": 0,
        "invalid_interval_count": 0,
        "missing_speaker_assets": [],
        "near_far_alignment_error_count": 0,
    }:
        raise ValueError("annotation audit did not pass")
    if inventory["audio"]["zero_or_invalid_files"] != 0 or inventory["audio"]["duplicate_full_audio_hashes"] != 0:
        raise ValueError("audio audit did not pass")
    if inventory["session_audit"]["cross_session_claim_allowed"] is not False:
        raise ValueError("AliMeeting was incorrectly presented as cross-session")

    manifest_index = json.loads((manifest_dir / "hashes.json").read_text())
    for name, expected in manifest_index["artifacts"].items():
        path = manifest_dir / name
        if sha256_file(path) != expected["sha256"] or path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"manifest hash mismatch: {name}")

    speakers = _rows(manifest_dir / "speaker_manifest.csv")
    enrollment = _rows(manifest_dir / "enrollment_manifest.csv")
    targets = _rows(manifest_dir / "target_trials.csv")
    impostors = _rows(manifest_dir / "impostor_trials.csv")
    if (len(speakers), len(enrollment), len(targets), len(impostors)) != (25, 50, 1600, 11680):
        raise ValueError("frozen manifest row counts changed")
    owners = {row["speaker_id"] for row in speakers if row["role"] == "owner"}
    nonowners = {row["speaker_id"] for row in speakers if row["role"] == "nonowner"}
    if len(owners) != 10 or len(nonowners) != 15 or owners & nonowners:
        raise ValueError("owner/non-owner partition is invalid")
    if owners != set(protocol["owners"]) or nonowners != set(protocol["nonowners"]):
        raise ValueError("speaker manifest and protocol partition differ")
    if any(row["cross_meeting"] != "False" or row["meeting_count"] != "1" for row in speakers):
        raise ValueError("speaker cross-meeting status changed")

    forbidden_fields = {"score", "similarity", "decision", "low_threshold", "high_threshold"}
    for name, rows in (("enrollment", enrollment), ("target", targets), ("impostor", impostors)):
        if forbidden_fields & set(rows[0]):
            raise ValueError(f"performance field leaked into {name} manifest")
    enrollment_by_owner: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in enrollment:
        enrollment_by_owner[row["owner_id"]].append(row)
        if row["owner_id"] != row["speaker_id"] or float(row["duration"]) < 1.5:
            raise ValueError(f"invalid enrollment row: {row['enrollment_id']}")
        if row["overlap_status"] != "non_overlap_guarded" or float(row["overlap_ratio"]) != 0.0:
            raise ValueError(f"overlapped enrollment row: {row['enrollment_id']}")
    if set(enrollment_by_owner) != owners or any(len(rows) != 5 for rows in enrollment_by_owner.values()):
        raise ValueError("each owner must have five enrollment segments")
    if any(len({row["parent_segment_id"] for row in rows}) != 5 for rows in enrollment_by_owner.values()):
        raise ValueError("enrollment parent segments are not independent")

    if len({row["trial_id"] for row in targets + impostors}) != len(targets) + len(impostors):
        raise ValueError("duplicate trial IDs")
    target_groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    impostor_groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in targets:
        if row["label"] != "target" or row["owner_id"] != row["test_speaker_id"]:
            raise ValueError(f"invalid target label: {row['trial_id']}")
        if float(row["duration"]) < 1.5 or row["overlap_status"] != "non_overlap_guarded":
            raise ValueError(f"invalid target segment: {row['trial_id']}")
        target_groups[(row["owner_id"], row["source_group_id"])].append(row)
    for row in impostors:
        if row["label"] != "impostor" or row["owner_id"] == row["test_speaker_id"]:
            raise ValueError(f"invalid impostor label: {row['trial_id']}")
        if row["test_speaker_id"] not in nonowners:
            raise ValueError(f"impostor speaker is not in frozen non-owner set: {row['trial_id']}")
        if float(row["duration"]) < 1.5 or row["overlap_status"] != "non_overlap_guarded":
            raise ValueError(f"invalid impostor segment: {row['trial_id']}")
        impostor_groups[(row["owner_id"], row["source_group_id"])].append(row)
    expected_channels = {str(value) for value in range(8)}
    for group, rows in {**target_groups, **impostor_groups}.items():
        if len(rows) != 8 or {row["channel"] for row in rows} != expected_channels:
            raise ValueError(f"source group does not contain all eight channels: {group}")
    if Counter(row["channel"] for row in targets) != Counter({str(value): 200 for value in range(8)}):
        raise ValueError("target channel balance changed")
    if Counter(row["channel"] for row in impostors) != Counter({str(value): 1460 for value in range(8)}):
        raise ValueError("impostor channel balance changed")
    if any(sum(key[0] == owner for key in target_groups) != 20 for owner in owners):
        raise ValueError("each owner must have 20 target source segments")
    if any(sum(key[0] == owner for key in impostor_groups) != 146 for owner in owners):
        raise ValueError("each owner must have 146 impostor source segments")
    for owner in owners:
        enrollment_parents = {row["parent_segment_id"] for row in enrollment_by_owner[owner]}
        target_parents = {
            row["source_group_id"].rsplit(":", 1)[0]
            for row in targets if row["owner_id"] == owner
        }
        if enrollment_parents & target_parents:
            raise ValueError(f"enrollment/target parent-segment leakage: {owner}")

    if (output_dir / "evaluation/metrics.json").exists() or (output_dir / "FINAL_LOCKED_EVALUATION_REPORT.md").exists():
        raise ValueError("locked performance was run before pre-evaluation approval")
    if protocol["performance_evaluated"] is not False or protocol["locked_evaluation_allowed"] is not False:
        raise ValueError("protocol prematurely permits evaluation")

    report = {
        "schema_version": "alimeeting_pre_evaluation_validation_v1",
        "status": "PRE_EVALUATION_PASS",
        "artifact_validation": "PASS",
        "performance_evaluated": False,
        "eligibility": expected_eligibility,
        "counts": protocol["counts"],
        "leakage_audit": {
            "owner_nonowner_speaker_overlap": 0,
            "enrollment_target_parent_segment_overlap": 0,
            "duplicate_trial_ids": 0,
            "missing_channels": 0,
            "speaker_cross_meeting_count": 0,
        },
        "freeze_seal_sha256": sha256_file(seal_path),
        "locked_evaluation_executed": False,
        "main_inference_modified": False,
        "secondary_resolver_unlock_allowed": False,
    }
    validation_path = output_dir / "pre_evaluation_validation.json"
    validation_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    pre_report = f"""# AliMeeting Fresh Holdout PRE-EVALUATION REPORT

## Decision

`PRE_EVALUATION_PASS`

Steps 1--9 are complete. The protocol is frozen and independently validated. **No speaker embeddings, similarities, thresholds decisions, or performance metrics have been computed.** Execution stops here pending explicit approval for STEP 10.

## Eligibility

- seen_in_pretraining: `UNKNOWN`
- seen_in_finetuning: `NO`
- seen_in_calibration: `NO`
- seen_in_project_development: `NO`
- eligible_as_strict_fresh_holdout: `CONDITIONAL`
- formal designation: `PUBLIC CROSS-DEVICE HOLDOUT`

The local and official WeSpeaker metadata identify the Chinese model as a CN-Celeb ResNet34, but no complete file-level pretraining manifest proves zero AliMeeting exposure. This limitation is preserved rather than claiming an absolutely unseen dataset.

Official provenance references:

- https://github.com/wenet-e2e/wespeaker/blob/master/docs/python_package.md
- https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md

## Actual data inventory

- Actual root: `data/raw_public/alimeeting_v1/`; the requested `data/fresh_holdout_raw/alimeeting_v1/` path was absent, and no raw files were moved.
- 8 meetings, 25 speakers, 25 near-field mono WAVs, 8 far-field 8-channel WAVs.
- All audio is 16 kHz; total file duration is {inventory['audio']['total_duration_hours']:.2f} hours when near and far recordings are summed.
- 6,457 annotated intervals; 2,427 model-independent guarded single-speaker pieces remain.
- Missing files 0; near/far annotation mismatches 0; invalid intervals 0; abnormal WAVs 0; duplicate full-audio hashes 0.
- No speaker appears in more than one meeting. This is a **same-meeting near-to-far cross-device evaluation**, not cross-session or cross-date evidence.

## Model-independent selection

Other-speaker annotated intervals are subtracted with a 0.1 s guard. Only pieces >=1.5 s with non-empty annotation and RMS >=-60 dBFS in near field and every far-field channel are eligible. No speaker model or similarity is used.

## Frozen protocol

- Owners: 10; non-owners: 15.
- Enrollment: five distinct near-field parent segments per owner.
- Target: 20 different far-field source segments per owner, with no enrollment-parent overlap.
- Channel policy: all channels 0--7; no result-dependent channel selection.
- Target trials: 1,600; impostor trials: 11,680.
- Synchronous channels retain one shared `source_group_id` and are not presented as independent utterances.
- Frozen systems: `CURRENT_OFFICIAL_GATE` and development-locked `diverse5_mean + raw`.
- Thresholds, VAD-off preprocessing, centroid aggregation, raw cosine scoring, acceptance gates, evaluation script, model checkpoint, manifests, annotations, and used raw audio are SHA-256 sealed.

## Leakage audit

- Owner/non-owner speaker overlap: 0.
- Enrollment/target parent-segment overlap: 0.
- Duplicate trial IDs: 0.
- Missing far-field channels: 0.
- Cross-meeting speakers: 0.

## Safety boundary

- `dataset/datasetA/` was not used or modified.
- Raw AliMeeting files were not modified.
- Overall=0.81 main inference was not modified.
- Gray-zone fail-closed remains active.
- Secondary resolver unlock is not allowed.
- Evaluation outputs do not yet exist.

## Next action requiring approval

Run exactly one locked evaluation using the sealed protocol. A poor result may reject a system but may not change speakers, segments, channels, thresholds, calibration, VAD, aggregation, or score normalization on this holdout.
"""
    (output_dir / "PRE_EVALUATION_REPORT.md").write_text(pre_report, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
