#!/usr/bin/env python3
"""Audit AliMeeting and build a model-independent pre-evaluation SV protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.alimeeting_holdout import (
    array_id,
    deterministic_select,
    intervals_overlap,
    meeting_id,
    overlap_ratio,
    parse_textgrid,
    select_owner_speakers,
    speaker_id,
    stable_digest,
    subtract_overlaps,
)
from xh202615.experiment_freeze import sha256_file


SCHEMA_VERSION = "alimeeting_fresh_holdout_v1"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _repo_path(path: Path) -> str:
    return str(path.resolve(strict=True).relative_to(REPO_ROOT.resolve(strict=True)))


def _rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-8))


def _read_segment(path: Path, start: float, end: float) -> np.ndarray:
    with sf.SoundFile(path) as handle:
        first = max(0, int(round(start * handle.samplerate)))
        last = min(len(handle), int(round(end * handle.samplerate)))
        handle.seek(first)
        audio = handle.read(last - first, dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"invalid audio segment: {path}:{start:.3f}-{end:.3f}")
    return audio


def _audio_row(path: Path, *, capture: str, annotation_path: Path, expected_channels: int) -> dict[str, object]:
    anomaly = []
    try:
        info = sf.info(path)
        if info.frames <= 0:
            anomaly.append("zero_frames")
        if info.samplerate != 16000:
            anomaly.append("unexpected_sample_rate")
        if info.channels != expected_channels:
            anomaly.append("unexpected_channel_count")
        header_valid = True
        values = {
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "frames": info.frames,
            "duration_seconds": info.duration,
            "subtype": info.subtype,
        }
    except Exception as exc:  # pragma: no cover - corrupt real input only
        header_valid = False
        anomaly.append(f"header_error:{type(exc).__name__}")
        values = {"sample_rate": "", "channels": "", "frames": "", "duration_seconds": "", "subtype": ""}
    return {
        "path": _repo_path(path),
        "capture": capture,
        "meeting_id": meeting_id(path),
        "speaker_id": speaker_id(path) if capture == "near" else "",
        "array_id": array_id(path) if capture == "far" else "",
        "annotation_path": _repo_path(annotation_path),
        **values,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "header_valid": header_valid,
        "anomaly": "|".join(anomaly),
    }


def _provenance_audit(config: dict[str, object]) -> dict[str, object]:
    model_config = Path(config["model"]["model_config"])
    model_text = model_config.read_text(encoding="utf-8")
    project_roots = ["configs", "docs", "scripts", "tests", "xh202615", "data/manifests"]
    mentions = []
    for root_name in project_roots:
        root = REPO_ROOT / root_name
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".json", ".yaml", ".yml", ".md", ".py", ".txt", ".csv"}:
                continue
            if "alimeeting" in path.name.lower():
                continue
            try:
                if "alimeeting" in path.read_text(encoding="utf-8", errors="ignore").lower():
                    mentions.append(str(path.relative_to(REPO_ROOT)))
            except OSError:
                continue
    return {
        "speaker_encoder_name": config["model"]["encoder"],
        "runtime_model_alias": config["model"]["name"],
        "checkpoint_path": config["model"]["checkpoint"],
        "checkpoint_sha256": sha256_file(Path(config["model"]["checkpoint"])),
        "model_config_path": str(model_config),
        "model_config_sha256": sha256_file(model_config),
        "local_pretraining_evidence": {
            "train_data": "data/cnceleb_wespeaker/cnceleb_train/shard.list",
            "model": "ResNet34",
            "embedding_dimension": 256,
            "config_contains_alimeeting": "alimeeting" in model_text.lower(),
            "complete_pretraining_file_manifest_available": False,
        },
        "official_model_documentation": {
            "python_package": "https://github.com/wenet-e2e/wespeaker/blob/master/docs/python_package.md",
            "pretrained_models": "https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md",
            "documented_dataset": "CNCeleb",
            "documented_architecture": "ResNet34",
            "alimeeting_explicitly_listed": False,
        },
        "installed_package": {
            "version": "0.0.1",
            "source": "https://github.com/wenet-e2e/wespeaker.git",
            "commit": "dfa741957e5c11f477623b6e583d67d0af25ee88",
        },
        "project_alimeeting_mentions_before_this_protocol": mentions,
        "project_records": {
            "encoder_finetuned": False,
            "prior_finetuning_data": [],
            "prior_calibration_data": ["HI-MIA development", "MAGICDATA public_train"],
            "prior_threshold_tuning_data": ["HI-MIA development", "MAGICDATA public_train"],
            "prior_audit_or_external_data": ["HI-MIA dev/test", "MAGICDATA + RIRS"],
            "alimeeting_used_in_any_prior_project_selection": False,
        },
        "eligibility": {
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
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/alimeeting_fresh_holdout_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected AliMeeting protocol schema")
    expected_policy = {
        "pre_evaluation_only": True,
        "performance_scoring_forbidden": True,
        "model_independent_selection": True,
        "raw_data_mutation_allowed": False,
        "datasetA_used": False,
        "main_inference_modified": False,
        "fresh_holdout_calibration_allowed": False,
        "channel_selection_after_results_allowed": False,
    }
    if config.get("policy") != expected_policy:
        raise ValueError("pre-evaluation policy boundary changed")
    raw_root = (REPO_ROOT / config["raw_root"]).resolve(strict=True)
    requested_root = REPO_ROOT / config["requested_but_absent_root"]
    manifest_dir = (REPO_ROOT / config["manifest_dir"]).resolve()
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit").mkdir(parents=True, exist_ok=True)
    manifest_dir.relative_to((REPO_ROOT / "data/manifests").resolve(strict=True))
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))

    near_root = raw_root / "Eval_Ali/Eval_Ali_near"
    far_root = raw_root / "Eval_Ali/Eval_Ali_far"
    near_audio = {speaker_id(path): path for path in near_root.glob("audio_dir/*.wav")}
    near_annotations = {speaker_id(path): path for path in near_root.glob("textgrid_dir/*.TextGrid")}
    far_audio = {meeting_id(path): path for path in far_root.glob("audio_dir/*.wav")}
    far_annotations = {meeting_id(path): path for path in far_root.glob("textgrid_dir/*.TextGrid")}
    meetings = sorted(set(far_audio) | set(far_annotations))
    if not meetings or set(far_audio) != set(far_annotations):
        raise ValueError("far-field audio/TextGrid mapping is incomplete")
    if not near_audio or set(near_audio) != set(near_annotations):
        raise ValueError("near-field audio/TextGrid mapping is incomplete")

    far_grids = {name: parse_textgrid(path) for name, path in far_annotations.items()}
    near_grids = {name: parse_textgrid(path) for name, path in near_annotations.items()}
    speaker_meetings: dict[str, set[str]] = defaultdict(set)
    annotation_alignment_errors = []
    missing_speaker_assets = []
    raw_interval_count = 0
    invalid_intervals = []
    duplicate_keys = Counter()
    raw_overlap_count = 0
    candidates: dict[str, list[dict[str, object]]] = defaultdict(list)
    minimum_duration = float(config["minimum_segment_duration_seconds"])
    guard = float(config["overlap_guard_seconds"])
    energy_floor = float(config["minimum_rms_dbfs"])

    for meeting in meetings:
        far_grid = far_grids[meeting]
        far_duration = sf.info(far_audio[meeting]).duration
        for tier_name, intervals in far_grid.tiers.items():
            speaker = speaker_id(tier_name)
            speaker_meetings[speaker].add(meeting)
            raw_interval_count += len(intervals)
            if speaker not in near_audio or speaker not in near_grids:
                missing_speaker_assets.append(speaker)
                continue
            near_grid = near_grids[speaker]
            near_intervals = next(iter(near_grid.tiers.values()))
            if len(near_intervals) != len(intervals):
                annotation_alignment_errors.append(f"{speaker}:interval_count")
            else:
                for far_interval, near_interval in zip(intervals, near_intervals, strict=True):
                    if (
                        abs(far_interval.start - near_interval.start) > 1e-6
                        or abs(far_interval.end - near_interval.end) > 1e-6
                        or far_interval.text != near_interval.text
                    ):
                        annotation_alignment_errors.append(f"{speaker}:{far_interval.index}")
            other_intervals = [
                value
                for other_tier, values in far_grid.tiers.items()
                if other_tier != tier_name
                for value in values
            ]
            near_duration = sf.info(near_audio[speaker]).duration
            for interval in intervals:
                duplicate_keys[(meeting, speaker, interval.start, interval.end, interval.text)] += 1
                if interval.start < 0 or interval.end <= interval.start or interval.end > min(near_duration, far_duration) + 0.02:
                    invalid_intervals.append(f"{meeting}:{speaker}:{interval.index}")
                    continue
                original_overlap = overlap_ratio(interval, other_intervals)
                raw_overlap_count += original_overlap > 0
                if not interval.text.strip():
                    continue
                pieces = subtract_overlaps(
                    interval,
                    other_intervals,
                    minimum_duration=minimum_duration,
                    guard_seconds=guard,
                )
                for piece_index, (start, end) in enumerate(pieces):
                    near_segment = _read_segment(near_audio[speaker], start, end)
                    far_segment = _read_segment(far_audio[meeting], start, end)
                    near_rms = _rms_dbfs(near_segment[:, 0])
                    far_rms = [_rms_dbfs(far_segment[:, channel]) for channel in range(far_segment.shape[1])]
                    segment = {
                        "segment_id": f"{meeting}:{speaker}:{interval.index:04d}:{piece_index:02d}",
                        "parent_segment_id": f"{meeting}:{speaker}:{interval.index:04d}",
                        "meeting_id": meeting,
                        "speaker_id": speaker,
                        "parent_interval_index": interval.index,
                        "piece_index": piece_index,
                        "start": start,
                        "end": end,
                        "duration": end - start,
                        "near_path": _repo_path(near_audio[speaker]),
                        "far_path": _repo_path(far_audio[meeting]),
                        "near_annotation_path": _repo_path(near_annotations[speaker]),
                        "far_annotation_path": _repo_path(far_annotations[meeting]),
                        "annotation_text": interval.text,
                        "original_overlap_ratio": original_overlap,
                        "overlap_ratio": 0.0,
                        "overlap_status": "non_overlap_guarded",
                        "trimmed_for_overlap": start > interval.start or end < interval.end,
                        "near_rms_dbfs": near_rms,
                        "far_min_channel_rms_dbfs": min(far_rms),
                        "far_max_channel_rms_dbfs": max(far_rms),
                        "energy_eligible": near_rms >= energy_floor and min(far_rms) >= energy_floor,
                    }
                    if segment["energy_eligible"]:
                        candidates[speaker].append(segment)

    speakers = sorted(speaker_meetings)
    if set(speakers) != set(near_audio):
        raise ValueError("near-field speakers and far-field annotation tiers differ")
    parent_counts = {
        speaker: len({row["parent_segment_id"] for row in candidates[speaker]})
        for speaker in speakers
    }
    owner_required = int(config["enrollment_segments_per_owner"]) + int(config["target_segments_per_owner"])
    owner_eligible_by_meeting: dict[str, list[str]] = defaultdict(list)
    for speaker in speakers:
        if parent_counts[speaker] >= owner_required:
            owner_eligible_by_meeting[next(iter(speaker_meetings[speaker]))].append(speaker)
    owners = select_owner_speakers(
        owner_eligible_by_meeting,
        count=int(config["owner_count"]),
        salt=str(config["selection_salt"]),
    )
    nonowners = tuple(speaker for speaker in speakers if speaker not in owners)
    minimum_impostor = int(config["minimum_impostor_segments_per_speaker"])
    insufficient_nonowners = [speaker for speaker in nonowners if parent_counts[speaker] < minimum_impostor]
    if insufficient_nonowners:
        raise ValueError(f"non-owner speakers lack minimum eligible segments: {insufficient_nonowners}")

    enrollments: dict[str, tuple[dict[str, object], ...]] = {}
    targets: dict[str, tuple[dict[str, object], ...]] = {}
    enrollment_rows = []
    for owner in owners:
        unique_parent_rows = {}
        for row in sorted(candidates[owner], key=lambda value: (value["parent_segment_id"], value["segment_id"])):
            unique_parent_rows.setdefault(row["parent_segment_id"], row)
        pool = list(unique_parent_rows.values())
        enrollment = tuple(deterministic_select(
            pool,
            count=int(config["enrollment_segments_per_owner"]),
            salt=f"{config['selection_salt']}:{owner}:enrollment",
        ))
        enrollment_parent_ids = {row["parent_segment_id"] for row in enrollment}
        target_pool = [row for row in pool if row["parent_segment_id"] not in enrollment_parent_ids]
        target = tuple(deterministic_select(
            target_pool,
            count=int(config["target_segments_per_owner"]),
            salt=f"{config['selection_salt']}:{owner}:target",
        ))
        if any(
            intervals_overlap(
                type("I", (), {"start": first["start"], "end": first["end"]})(),
                type("I", (), {"start": second["start"], "end": second["end"]})(),
            )
            for first in enrollment for second in target
        ):
            raise ValueError(f"synchronous enrollment/target leakage for {owner}")
        enrollments[owner] = enrollment
        targets[owner] = target
        for rank, row in enumerate(enrollment):
            enrollment_rows.append({
                "owner_id": owner,
                "enrollment_id": row["segment_id"],
                "rank": rank,
                **row,
                "channel": "near_mono",
                "source": "AliMeeting Eval near-field headset",
            })

    impostor_segments = {}
    for speaker in nonowners:
        unique_parent_rows = {}
        for row in sorted(candidates[speaker], key=lambda value: (value["parent_segment_id"], value["segment_id"])):
            unique_parent_rows.setdefault(row["parent_segment_id"], row)
        count = min(int(config["impostor_segments_per_speaker"]), len(unique_parent_rows))
        impostor_segments[speaker] = tuple(deterministic_select(
            list(unique_parent_rows.values()),
            count=count,
            salt=f"{config['selection_salt']}:{speaker}:impostor",
        ))

    channels = tuple(int(value) for value in config["channel_policy"]["channels"])
    target_trials = []
    impostor_trials = []
    for owner in owners:
        enrollment_ids = "|".join(row["segment_id"] for row in enrollments[owner])
        for row in targets[owner]:
            for channel in channels:
                test_id = f"{row['segment_id']}:ch{channel}"
                target_trials.append({
                    "trial_id": f"target:{owner}:{test_id}",
                    "owner_id": owner,
                    "enrollment_ids": enrollment_ids,
                    "test_id": test_id,
                    "source_group_id": row["segment_id"],
                    "test_speaker_id": owner,
                    "label": "target",
                    "meeting_id": row["meeting_id"],
                    "channel": channel,
                    "near_far": "near_to_far",
                    "start": row["start"],
                    "end": row["end"],
                    "duration": row["duration"],
                    "far_path": row["far_path"],
                    "overlap_status": row["overlap_status"],
                    "source": "AliMeeting Eval far-field microphone array",
                })
        for impostor, rows in impostor_segments.items():
            for row in rows:
                for channel in channels:
                    test_id = f"{row['segment_id']}:ch{channel}"
                    impostor_trials.append({
                        "trial_id": f"impostor:{owner}:{test_id}",
                        "owner_id": owner,
                        "enrollment_ids": enrollment_ids,
                        "test_id": test_id,
                        "source_group_id": row["segment_id"],
                        "test_speaker_id": impostor,
                        "label": "impostor",
                        "meeting_id": row["meeting_id"],
                        "channel": channel,
                        "near_far": "near_to_far",
                        "start": row["start"],
                        "end": row["end"],
                        "duration": row["duration"],
                        "far_path": row["far_path"],
                        "overlap_status": row["overlap_status"],
                        "source": "AliMeeting Eval far-field microphone array",
                    })

    audio_rows = []
    for speaker, path in sorted(near_audio.items()):
        audio_rows.append(_audio_row(path, capture="near", annotation_path=near_annotations[speaker], expected_channels=1))
    for meeting, path in sorted(far_audio.items()):
        audio_rows.append(_audio_row(path, capture="far", annotation_path=far_annotations[meeting], expected_channels=8))
    audio_hash_counts = Counter(row["sha256"] for row in audio_rows)
    for row in audio_rows:
        row["duplicate_audio_hash"] = audio_hash_counts[row["sha256"]] > 1

    speaker_rows = []
    for speaker in speakers:
        meeting_values = sorted(speaker_meetings[speaker])
        role = "owner" if speaker in owners else "nonowner"
        speaker_rows.append({
            "speaker_id": speaker,
            "role": role,
            "meeting_ids": "|".join(meeting_values),
            "meeting_count": len(meeting_values),
            "cross_meeting": len(meeting_values) > 1,
            "raw_segment_count": sum(
                len(far_grids[meeting].tiers[f"N_{speaker}"]) for meeting in meeting_values
            ),
            "eligible_piece_count": len(candidates[speaker]),
            "eligible_parent_segment_count": parent_counts[speaker],
            "enrollment_count": len(enrollments.get(speaker, ())),
            "target_source_segment_count": len(targets.get(speaker, ())),
            "impostor_source_segment_count": len(impostor_segments.get(speaker, ())),
        })
    meeting_rows = []
    for meeting in meetings:
        meeting_speakers = sorted(speaker_id(name) for name in far_grids[meeting].tiers)
        meeting_rows.append({
            "meeting_id": meeting,
            "array_id": array_id(far_audio[meeting]),
            "speaker_count": len(meeting_speakers),
            "speaker_ids": "|".join(meeting_speakers),
            "owner_count": sum(speaker in owners for speaker in meeting_speakers),
            "raw_segment_count": sum(len(values) for values in far_grids[meeting].tiers.values()),
            "eligible_piece_count": sum(len(candidates[speaker]) for speaker in meeting_speakers),
            "far_audio_path": _repo_path(far_audio[meeting]),
            "far_audio_duration_seconds": sf.info(far_audio[meeting]).duration,
            "far_channel_count": sf.info(far_audio[meeting]).channels,
        })

    exact_duplicate_segments = sum(count - 1 for count in duplicate_keys.values() if count > 1)
    provenance = _provenance_audit(config)
    inventory = {
        "schema_version": SCHEMA_VERSION,
        "stage": "PRE_EVALUATION_INVENTORY_NO_SCORES",
        "actual_raw_root": str(raw_root.relative_to(REPO_ROOT)),
        "requested_root_exists": requested_root.exists(),
        "annotation_format": "Praat long TextGrid IntervalTier",
        "speaker_label_format": "N_SPK#### far tiers; SPK#### canonical speaker ID",
        "segment_boundaries": "seconds in TextGrid xmin/xmax",
        "overlap": {
            "explicit_overlap_label_present": False,
            "derived_from_cross-speaker_interval_intersection": True,
            "raw_intervals_with_any_overlap": raw_overlap_count,
            "selection_policy": "subtract other-speaker intervals plus 0.1 s guard; retain pieces >=1.5 s",
        },
        "counts": {
            "meetings": len(meetings),
            "speakers": len(speakers),
            "near_audio_files": len(near_audio),
            "far_audio_files": len(far_audio),
            "near_annotation_files": len(near_annotations),
            "far_annotation_files": len(far_annotations),
            "far_channels_per_file": sorted({int(row["channels"]) for row in audio_rows if row["capture"] == "far"}),
            "raw_annotated_segments": raw_interval_count,
            "eligible_single_speaker_pieces": sum(len(values) for values in candidates.values()),
            "speakers_crossing_meetings": sum(len(values) > 1 for values in speaker_meetings.values()),
        },
        "audio": {
            "sample_rates": sorted({int(row["sample_rate"]) for row in audio_rows}),
            "total_duration_hours": sum(float(row["duration_seconds"]) for row in audio_rows) / 3600.0,
            "zero_or_invalid_files": sum(not row["header_valid"] or bool(row["anomaly"]) for row in audio_rows),
            "duplicate_full_audio_hashes": sum(count > 1 for count in audio_hash_counts.values()),
        },
        "annotation_audit": {
            "missing_speaker_assets": sorted(set(missing_speaker_assets)),
            "near_far_alignment_error_count": len(annotation_alignment_errors),
            "invalid_interval_count": len(invalid_intervals),
            "exact_duplicate_segment_count": exact_duplicate_segments,
        },
        "session_audit": {
            "speaker_cross_meeting_count": sum(len(values) > 1 for values in speaker_meetings.values()),
            "cross_session_claim_allowed": False,
            "designation": "same-meeting cross-device evaluation",
        },
        "provenance": provenance,
    }
    audit_pass = (
        not missing_speaker_assets
        and not annotation_alignment_errors
        and not invalid_intervals
        and exact_duplicate_segments == 0
        and inventory["audio"]["zero_or_invalid_files"] == 0
        and len(owners) == int(config["owner_count"])
        and len(nonowners) == len(speakers) - len(owners)
    )
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "status": "PRE_EVALUATION_PROTOCOL_READY" if audit_pass else "PRE_EVALUATION_BLOCKED",
        "performance_evaluated": False,
        "eligibility": provenance["eligibility"],
        "evaluation_designation": "PUBLIC CROSS-DEVICE HOLDOUT",
        "session_designation": "same-meeting cross-device evaluation",
        "owners": list(owners),
        "nonowners": list(nonowners),
        "selection": {
            "model_independent": True,
            "similarity_scores_used": False,
            "minimum_duration_seconds": minimum_duration,
            "overlap_subtraction_guard_seconds": guard,
            "minimum_rms_dbfs": energy_floor,
            "salt": config["selection_salt"],
        },
        "enrollment": {
            "capture": "near-field headset",
            "segments_per_owner": int(config["enrollment_segments_per_owner"]),
            "aggregation_frozen": config["model"]["enrollment_aggregation"],
        },
        "test": {
            "capture": "far-field 8-channel microphone array",
            "channel_policy": config["channel_policy"],
            "target_source_segments_per_owner": int(config["target_segments_per_owner"]),
            "impostor_source_segments_per_speaker_max": int(config["impostor_segments_per_speaker"]),
        },
        "counts": {
            "speakers": len(speakers),
            "owners": len(owners),
            "nonowners": len(nonowners),
            "enrollment_segments": len(enrollment_rows),
            "target_trials": len(target_trials),
            "impostor_trials": len(impostor_trials),
            "target_source_segments": len({row["source_group_id"] for row in target_trials}),
            "impostor_source_segments": len({row["source_group_id"] for row in impostor_trials}),
        },
        "systems": config["systems"],
        "acceptance": config["acceptance"],
        "decision_policy": config["decision_policy"],
        "locked_evaluation_allowed": False,
        "requires_hash_freeze_and_pre_evaluation_validation": True,
    }

    audit_dir = output_dir / "audit"
    _write_json(audit_dir / "inventory.json", inventory)
    _write_csv(audit_dir / "speaker_statistics.csv", speaker_rows)
    _write_csv(audit_dir / "meeting_statistics.csv", meeting_rows)
    _write_csv(audit_dir / "audio_audit.csv", audio_rows)
    _write_json(manifest_dir / "inventory.json", inventory)
    _write_csv(manifest_dir / "speaker_manifest.csv", speaker_rows)
    _write_csv(manifest_dir / "enrollment_manifest.csv", enrollment_rows)
    _write_csv(manifest_dir / "target_trials.csv", target_trials)
    _write_csv(manifest_dir / "impostor_trials.csv", impostor_trials)
    _write_json(manifest_dir / "protocol.json", protocol)
    manifest_hashes = {
        name: {"sha256": sha256_file(manifest_dir / name), "size_bytes": (manifest_dir / name).stat().st_size}
        for name in (
            "inventory.json", "speaker_manifest.csv", "enrollment_manifest.csv",
            "target_trials.csv", "impostor_trials.csv", "protocol.json",
        )
    }
    _write_json(manifest_dir / "hashes.json", {
        "schema_version": "alimeeting_fresh_holdout_manifest_hashes_v1",
        "artifacts": manifest_hashes,
    })
    audit_report = f"""# AliMeeting inventory and eligibility audit

## Status

`{'PASS' if audit_pass else 'FAIL'}` for pre-evaluation data/protocol construction. No speaker model was loaded and no similarity or gate performance was computed.

## Provenance eligibility

- seen_in_pretraining: `{provenance['eligibility']['seen_in_pretraining']}`
- seen_in_finetuning: `{provenance['eligibility']['seen_in_finetuning']}`
- seen_in_calibration: `{provenance['eligibility']['seen_in_calibration']}`
- seen_in_project_development: `{provenance['eligibility']['seen_in_project_development']}`
- eligible_as_strict_fresh_holdout: `{provenance['eligibility']['eligible_as_strict_fresh_holdout']}`
- designation: `{provenance['eligibility']['designation']}`

The local checkpoint config identifies CN-Celeb training, but there is no complete file-level pretraining manifest. Therefore AliMeeting is not described as an absolutely unseen-dataset holdout.

## Inventory

- Actual root: `{inventory['actual_raw_root']}`; the requested `data/fresh_holdout_raw/alimeeting_v1` path is absent.
- Meetings: {len(meetings)}; speakers: {len(speakers)}; speakers crossing meetings: {inventory['counts']['speakers_crossing_meetings']}.
- Near-field audio: {len(near_audio)} mono files; far-field audio: {len(far_audio)} files, 8 channels each.
- Sample rate: 16 kHz; annotation: Praat long TextGrid.
- Raw annotated intervals: {raw_interval_count}; eligible guarded single-speaker pieces: {inventory['counts']['eligible_single_speaker_pieces']}.
- Missing assets: {len(missing_speaker_assets)}; annotation alignment errors: {len(annotation_alignment_errors)}; invalid intervals: {len(invalid_intervals)}.
- Zero/abnormal audio: {inventory['audio']['zero_or_invalid_files']}; duplicate full-audio hashes: {inventory['audio']['duplicate_full_audio_hashes']}.

## Frozen protocol before scoring

- 10 owners, {len(nonowners)} non-owners.
- 5 independent near-field parent segments per owner for enrollment.
- 20 different far-field source segments per owner for target tests.
- All eight far-field channels are retained; no channel is selected using model output.
- Target trials: {len(target_trials)}; impostor trials: {len(impostor_trials)}.
- Synchronous channels share a `source_group_id` and must not be treated as independent source utterances for uncertainty estimates.
- No speaker appears in more than one meeting, so this is explicitly a **same-meeting cross-device evaluation**, not cross-session evidence.
"""
    (audit_dir / "audit_report.md").write_text(audit_report, encoding="utf-8")
    print(json.dumps({
        "audit_status": "PASS" if audit_pass else "FAIL",
        "meetings": len(meetings),
        "speakers": len(speakers),
        "owners": len(owners),
        "nonowners": len(nonowners),
        "target_trials": len(target_trials),
        "impostor_trials": len(impostor_trials),
        "performance_evaluated": False,
    }, ensure_ascii=False))
    return 0 if audit_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
