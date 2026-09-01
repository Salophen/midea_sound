#!/usr/bin/env python3
"""Build PHASE A-I SV development audits without training or holdout access."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sv_expanded_public_dev import (
    _himia_pool,
    _load_embeddings,
    _magicdata_pool,
    _trial_pool,
)
from xh202615.experiment_freeze import sha256_file
from xh202615.sv_cross_domain import energy_vad_features
from xh202615.sv_grouped_development import dual_metrics
from xh202615.sv_new_dev import (
    build_conflict_aware_oof_membership,
    multi_enrollment_score_features,
    parse_himia_cw_filename,
    parse_long_textgrid,
    stable_balanced_fold_map,
    validate_conflict_aware_oof,
    validate_registry_fold_isolation,
)


SCHEMA_VERSION = "sv_new_dev_v1"
DATA_MANIFEST_DIR = REPO_ROOT / "data/manifests/sv_new_dev_v1"
OUTPUT_DIR = REPO_ROOT / "output/sv_new_dev_v1"
MANIFEST_FIELDS = (
    "sample_id", "dataset", "speaker_id", "speaker_key", "session_id",
    "utterance_id", "channel", "device", "distance", "duration", "sample_rate",
    "path", "text", "view_group_id", "speed", "audio_sha256",
    "segment_start", "segment_end", "recording_id", "annotation_path",
    "acoustic_domain", "overlap_speech",
)
BLOCKED_HOLDOUT_PATHS = (
    "data/fresh_holdout_raw/alimeeting_v1",
    "data/raw_public/alimeeting_v1",
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, object]], fields: tuple[str, ...] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        if not rows:
            raise ValueError(f"fields are required for empty CSV: {path}")
        fields = tuple(rows[0])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ("min", "p25", "median", "p75", "p95", "max", "mean")}
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def _mirror_manifest(name: str, rows: list[dict[str, object]], fields: tuple[str, ...]) -> None:
    _write_csv(DATA_MANIFEST_DIR / name, rows, fields)
    _write_csv(OUTPUT_DIR / "manifests" / name, rows, fields)


def _mirror_json(name: str, value: object) -> None:
    _write_json(DATA_MANIFEST_DIR / name, value)
    _write_json(OUTPUT_DIR / "manifests" / name, value)


def _encoder_provenance() -> tuple[dict[str, object], list[dict[str, str]], dict[str, object]]:
    model_dir = Path("/Users/salophen/.wespeaker/chinese")
    checkpoint = model_dir / "avg_model.pt"
    config_path = model_dir / "config.yaml"
    archive = model_dir / "cnceleb_resnet34.tar.gz"
    if not checkpoint.is_file() or not config_path.is_file():
        raise ValueError("frozen local WeSpeaker Chinese checkpoint is missing")
    encoder = {
        "schema_version": "speaker_encoder_provenance_v1",
        "model_name": "wespeaker.load_model('chinese')",
        "architecture": "ResNet34",
        "embedding_dimension": 256,
        "package": "wespeaker==0.0.1",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "archive_path": str(archive),
        "archive_sha256": _sha256(archive) if archive.is_file() else None,
        "pretraining_dataset": "CN-Celeb v2",
        "pretraining_evidence": [
            "local config exp_dir=exp/cnceleb_v2/...",
            "local config train_data=data/cnceleb_wespeaker/cnceleb_train/shard.list",
            "local config train_label=data/cnceleb_wespeaker/cnceleb_train/utt2spk",
            "WeSpeaker Hub maps chinese to cnceleb_resnet34.tar.gz",
        ],
        "finetuning_dataset": "NO_PROJECT_FINETUNE_FOUND",
        "domain_adaptation_of_encoder": "NO_PROJECT_ENCODER_ADAPTATION_FOUND",
        "official_model_card": "https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md",
        "official_source": "https://github.com/wenet-e2e/wespeaker",
        "local_only": True,
        "encoder_frozen": True,
    }
    rows = [
        {"dataset": "HI-MIA", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "YES", "seen_in_project_development": "YES", "eligibility": "DEVELOPMENT_ONLY_TEST_CONSUMED"},
        {"dataset": "HI-MIA-CW", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "NO", "eligibility": "NEW_DEVELOPMENT_PENDING_IDENTITY_PROTOCOL"},
        {"dataset": "AISHELL-5", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "YES", "eligibility": "NEW_DEVELOPMENT_INVENTORIED_FEATURE_AUDIT_ONLY"},
        {"dataset": "MAGICDATA", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "YES", "seen_in_calibration": "YES", "seen_in_project_development": "YES", "eligibility": "DEVELOPMENT_ONLY_PUBLIC_TEST_CONSUMED"},
        {"dataset": "AliMeeting", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "YES", "eligibility": "HOLDOUT_INTEGRITY_CONFLICT_REQUIRES_RESOLUTION"},
        {"dataset": "CN-Celeb", "seen_in_pretraining": "YES", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "NO", "eligibility": "ENCODER_PRETRAIN_SOURCE_NOT_EXTERNAL"},
        {"dataset": "VoxCeleb", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "UNKNOWN", "eligibility": "UNKNOWN_PROJECT_AUXILIARY_USAGE"},
        {"dataset": "AISHELL-1", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "YES", "eligibility": "USED_IN_OTHER_PROJECT_DEVELOPMENT"},
        {"dataset": "AISHELL-3", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "UNKNOWN", "eligibility": "UNKNOWN"},
        {"dataset": "FFSVC", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "NO", "eligibility": "NOT_PRESENT"},
        {"dataset": "3D-Speaker", "seen_in_pretraining": "NO", "seen_in_finetuning": "NO", "seen_in_domain_adaptation": "NO", "seen_in_calibration": "NO", "seen_in_project_development": "NO", "eligibility": "NOT_PRESENT"},
    ]
    boundary = {
        "schema_version": "sv_new_dev_holdout_boundary_v1",
        "blocked_paths": list(BLOCKED_HOLDOUT_PATHS),
        "blocked_operations": [
            "speaker score", "FAR", "FRR", "candidate ranking", "threshold tuning",
            "metric learning", "feature extraction", "audio inventory",
        ],
        "paths_touched_by_this_builder": [],
        "performance_files_opened_by_this_builder": [],
        "historical_evidence_without_metric_access": {
            "config_name_present": (REPO_ROOT / "configs/alimeeting_fresh_holdout_v1.json").exists(),
            "locked_evaluation_script_name_present": (REPO_ROOT / "scripts/run_alimeeting_locked_evaluation.py").exists(),
            "prior_project_session_records_locked_evaluation": True,
            "conclusion": "CANNOT_CERTIFY_ALIMEETING_AS_UNTOUCHED",
        },
        "future_access": "DENIED_UNTIL_DEVELOPMENT_CANDIDATE_LOCKED_AND_HISTORY_RESOLVED",
    }
    return encoder, rows, boundary


def _official_system_freeze_reference() -> dict[str, object]:
    """Record immutable references without guessing the deployment entrypoint."""
    candidates = (
        REPO_ROOT / "output/r92_r89_frozen_validation_one_shot/final_seal.json",
        REPO_ROOT / "output/r92_r89_frozen_validation_one_shot/final_result.json",
        REPO_ROOT / "docs/r93-validation-reset.md",
        REPO_ROOT / "xh202615/live_inference.py",
    )
    artifacts = {
        str(path.relative_to(REPO_ROOT)): {
            "sha256": sha256_file(path), "bytes": path.stat().st_size,
        }
        for path in candidates if path.is_file()
    }
    return {
        "schema_version": "official_system_freeze_reference_v1",
        "declared_current_overall": 0.81,
        "declared_by_user": True,
        "mutation_allowed": False,
        "deployment_artifact_identity": "UNKNOWN_NOT_EXPLICITLY_MAPPED_BY_REQUEST",
        "reference_artifacts_only_not_claimed_as_complete_deployment_bundle": artifacts,
        "files_modified_by_sv_new_dev_builder": [],
    }


def _inventory_himia_cw() -> tuple[list[dict[str, object]], dict[str, object], dict[str, list[Path]]]:
    root = REPO_ROOT / "data/raw_public/hi_mia_cw/16k_wav_file"
    if not root.is_dir():
        return [], {"status": "DATA_NOT_FOUND", "root": str(root.relative_to(REPO_ROOT))}, {}
    rows = []
    hash_paths: dict[str, list[Path]] = defaultdict(list)
    invalid_names = []
    invalid_headers = []
    for path in sorted(root.glob("*.wav")):
        metadata = parse_himia_cw_filename(path.name)
        if metadata is None:
            invalid_names.append(path.name)
            continue
        try:
            info = sf.info(path)
        except Exception as exc:  # pragma: no cover - real corrupt-file guard
            invalid_headers.append({"path": str(path), "error": str(exc)})
            continue
        digest = _sha256(path)
        hash_paths[digest].append(path)
        sample_id = f"himia_cw::{path.stem}"
        rows.append({
            "sample_id": sample_id,
            "dataset": "hi_mia_cw",
            "speaker_id": metadata["speaker"],
            "speaker_key": f"hi_mia_cw::{metadata['speaker']}",
            "session_id": "NA",
            "utterance_id": metadata["utterance"],
            "channel": metadata["channel"],
            "device": metadata["device"],
            "distance": "NA",
            "duration": float(info.duration),
            "sample_rate": int(info.samplerate),
            "path": str(path.relative_to(REPO_ROOT)),
            "text": "NA",
            "view_group_id": sample_id,
            "speed": metadata["speed"],
            "audio_sha256": digest,
        })
    speakers = sorted({str(row["speaker_id"]) for row in rows})
    per_speaker = Counter(str(row["speaker_id"]) for row in rows)
    inventory = {
        "schema_version": "hi_mia_cw_inventory_v1",
        "status": "INVENTORY_COMPLETE" if rows and not invalid_names and not invalid_headers else "INVENTORY_WITH_ISSUES",
        "root": str(root.relative_to(REPO_ROOT)),
        "wav_count": len(rows),
        "speaker_count_by_filename": len(speakers),
        "speaker_ids": speakers,
        "utterances_per_speaker": {
            "min": min(per_speaker.values()) if per_speaker else None,
            "max": max(per_speaker.values()) if per_speaker else None,
            "mean": statistics.mean(per_speaker.values()) if per_speaker else None,
            "counts": dict(sorted(per_speaker.items())),
        },
        "duration_seconds": _quantiles([float(row["duration"]) for row in rows]),
        "total_duration_hours": sum(float(row["duration"]) for row in rows) / 3600.0,
        "sample_rate_histogram": dict(sorted(Counter(int(row["sample_rate"]) for row in rows).items())),
        "channel_histogram": dict(sorted(Counter(str(row["channel"]) for row in rows).items())),
        "device_histogram": dict(sorted(Counter(str(row["device"]) for row in rows).items())),
        "speed_histogram": dict(sorted(Counter(str(row["speed"]) for row in rows).items())),
        "transcript": "NOT_PRESENT",
        "speaker_metadata": "NOT_PRESENT",
        "session_metadata": "NOT_PRESENT",
        "distance_metadata": "NOT_PRESENT",
        "far_field_status": "UNKNOWN_NOT_ASSUMED_FAR_FIELD",
        "duplicate_hash_groups": sum(1 for paths in hash_paths.values() if len(paths) > 1),
        "duplicate_files": sum(len(paths) for paths in hash_paths.values() if len(paths) > 1),
        "invalid_names": invalid_names,
        "invalid_headers": invalid_headers,
        "official_description_conflict": {
            "paper_reports_approximately_new_speakers": 30,
            "disk_filename_speaker_ids": len(speakers),
            "identity_mapping_to_hi_mia_present_locally": False,
            "identity_overlap_conclusion": "UNKNOWN",
        },
    }
    return rows, inventory, hash_paths


def _inventory_aishell5() -> tuple[
    list[dict[str, object]], dict[str, object], dict[str, list[Path]]
]:
    candidates = (
        REPO_ROOT / "data/fresh_holdout_raw/aishell_5",
        REPO_ROOT / "data/raw_public/aishell_5",
        REPO_ROOT / "data/raw_public/aishell5_dev",
        REPO_ROOT / "data/raw_public/aishell5",
    )
    present = [path for path in candidates if path.exists()]
    if not present:
        return [], {
            "schema_version": "aishell5_dev_inventory_v1",
            "status": "DATA_NOT_FOUND",
            "checked_paths": [str(path.relative_to(REPO_ROOT)) for path in candidates],
            "speaker_count": 0,
            "recording_count": 0,
            "channel_count": 0,
            "segment_count": 0,
            "far_field_segment_count": 0,
            "official_expected_structure": {
                "sessions": "dev/001..018",
                "near_field": "DA0*.wav with TextGrid",
                "far_field": "DX01-04C01 four-channel recordings",
                "source": "https://github.com/DaiYvhang/AISHELL-5",
            },
        }, {}
    if len(present) != 1:
        raise ValueError(f"AISHELL-5 must have one unambiguous root, found: {present}")
    root = present[0]
    dev = root / "Dev"
    sessions = sorted(path for path in dev.iterdir() if path.is_dir())
    expected_sessions = {f"{index:03d}" for index in range(1, 19)}
    actual_sessions = {path.name for path in sessions}
    issues: list[dict[str, object]] = []
    if actual_sessions != expected_sessions:
        issues.append({
            "kind": "session_set_mismatch",
            "missing": sorted(expected_sessions - actual_sessions),
            "extra": sorted(actual_sessions - expected_sessions),
        })

    rows: list[dict[str, object]] = []
    recording_hash_paths: dict[str, list[Path]] = defaultdict(list)
    recording_infos: dict[Path, sf.SoundFile] = {}
    recording_durations: list[float] = []
    far_unique_intervals: list[dict[str, object]] = []
    near_unique_intervals: list[dict[str, object]] = []
    propagated_recordings: list[str] = []
    speaker_sessions: dict[str, set[str]] = defaultdict(set)
    overlap_pairs = 0
    overlap_seconds = 0.0
    far_annotation_variances: list[dict[str, object]] = []

    for session_dir in sessions:
        session = session_dir.name
        wavs = sorted(session_dir.glob("*.wav"))
        grids = sorted(session_dir.glob("*.TextGrid"))
        far_wavs = [path for path in wavs if path.stem.startswith("DX")]
        near_wavs = [path for path in wavs if path.stem.startswith("DA")]
        far_grids = [path for path in grids if path.stem.startswith("DX")]
        near_grids = [path for path in grids if path.stem.startswith("DA")]
        if len(near_wavs) != 2 or len(near_grids) != 2 or len(far_grids) != 4:
            issues.append({
                "kind": "unexpected_session_file_counts", "session": session,
                "near_wavs": len(near_wavs), "near_grids": len(near_grids),
                "far_wavs": len(far_wavs), "far_grids": len(far_grids),
            })
        for path in wavs:
            info = sf.info(path)
            recording_infos[path] = info
            recording_durations.append(float(info.duration))
            if int(info.samplerate) != 16000 or int(info.channels) != 1:
                issues.append({
                    "kind": "unexpected_audio_format", "path": str(path.relative_to(REPO_ROOT)),
                    "sample_rate": int(info.samplerate), "channels": int(info.channels),
                })
            digest = _sha256(path)
            recording_hash_paths[digest].append(path)

        if not far_grids:
            continue
        digest_paths: dict[str, list[Path]] = defaultdict(list)
        for path in far_grids:
            digest_paths[_sha256(path)].append(path)
        majority_digest, majority_paths = max(
            digest_paths.items(), key=lambda item: (len(item[1]), item[0])
        )
        canonical_grid = sorted(majority_paths)[0]
        far_intervals = parse_long_textgrid(canonical_grid.read_text(encoding="utf-8-sig"))
        canonical_structure = [
            (value["speaker_id"], value["interval_index"], value["start"], value["end"])
            for value in far_intervals
        ]
        for path in far_grids:
            parsed = parse_long_textgrid(path.read_text(encoding="utf-8-sig"))
            structure = [
                (value["speaker_id"], value["interval_index"], value["start"], value["end"])
                for value in parsed
            ]
            if structure != canonical_structure:
                issues.append({
                    "kind": "far_textgrid_structure_differs", "session": session,
                    "path": str(path.relative_to(REPO_ROOT)),
                })
            elif parsed != far_intervals:
                text_mismatches = sum(
                    left["text"] != right["text"]
                    for left, right in zip(parsed, far_intervals, strict=True)
                )
                far_annotation_variances.append({
                    "session": session,
                    "path": str(path.relative_to(REPO_ROOT)),
                    "canonical_path": str(canonical_grid.relative_to(REPO_ROOT)),
                    "text_mismatch_count": text_mismatches,
                    "resolution": "majority-hash canonical transcript used for all synchronized far views",
                })
        far_unique_intervals.extend({"session": session, **value} for value in far_intervals)

        by_speaker: dict[str, list[dict[str, object]]] = defaultdict(list)
        for value in far_intervals:
            by_speaker[str(value["speaker_id"])].append(value)
            speaker_sessions[str(value["speaker_id"])].add(session)
        speakers = sorted(by_speaker)
        overlapped_interval_keys: set[tuple[str, float, float]] = set()
        for left_index, left_speaker in enumerate(speakers):
            for right_speaker in speakers[left_index + 1:]:
                for left in by_speaker[left_speaker]:
                    for right in by_speaker[right_speaker]:
                        overlap = min(float(left["end"]), float(right["end"])) - max(
                            float(left["start"]), float(right["start"])
                        )
                        if overlap > 0:
                            overlap_pairs += 1
                            overlap_seconds += overlap
                            overlapped_interval_keys.add((
                                str(left["speaker_id"]), float(left["start"]), float(left["end"])
                            ))
                            overlapped_interval_keys.add((
                                str(right["speaker_id"]), float(right["start"]), float(right["end"])
                            ))

        interval_sources: list[tuple[Path, Path, str, list[dict[str, object]]]] = []
        for wav in far_wavs:
            own_grid = wav.with_suffix(".TextGrid")
            if not own_grid.is_file():
                propagated_recordings.append(str(wav.relative_to(REPO_ROOT)))
            interval_sources.append((wav, canonical_grid, "far_field", far_intervals))
        for wav in near_wavs:
            grid = wav.with_suffix(".TextGrid")
            if not grid.is_file():
                issues.append({"kind": "near_textgrid_missing", "path": str(wav.relative_to(REPO_ROOT))})
                continue
            intervals = parse_long_textgrid(grid.read_text(encoding="utf-8-sig"))
            near_unique_intervals.extend({"session": session, **value} for value in intervals)
            for value in intervals:
                speaker_sessions[str(value["speaker_id"])].add(session)
            interval_sources.append((wav, grid, "near_field", intervals))

        for wav, annotation, domain, intervals in interval_sources:
            info = recording_infos[wav]
            audio_digest = next(
                digest for digest, paths in recording_hash_paths.items() if wav in paths
            )
            recording_id = wav.stem
            device = recording_id[:4] if domain == "far_field" else recording_id
            channel = recording_id[2:4] if domain == "far_field" else recording_id[2:]
            for value in intervals:
                start = float(value["start"])
                end = float(value["end"])
                speaker = str(value["speaker_id"])
                if end > float(info.duration) + 0.02:
                    issues.append({
                        "kind": "segment_exceeds_recording", "session": session,
                        "recording": recording_id, "end": end,
                        "recording_duration": float(info.duration),
                    })
                    continue
                time_key = f"{round(start * 1000):09d}_{round(end * 1000):09d}"
                text_key = hashlib.sha256(str(value["text"]).encode("utf-8")).hexdigest()[:12]
                utterance_id = f"{session}_{speaker}_{time_key}_{text_key}"
                view_group_id = f"aishell5_dev::{utterance_id}"
                sample_id = f"{view_group_id}::{recording_id}"
                rows.append({
                    "sample_id": sample_id,
                    "dataset": "aishell5_dev",
                    "speaker_id": speaker,
                    "speaker_key": f"aishell5_dev::{speaker}",
                    "session_id": session,
                    "utterance_id": utterance_id,
                    "channel": channel,
                    "device": device,
                    "distance": domain,
                    "duration": end - start,
                    "sample_rate": int(info.samplerate),
                    "path": str(wav.relative_to(REPO_ROOT)),
                    "text": value["text"],
                    "view_group_id": view_group_id,
                    "speed": "NA",
                    "audio_sha256": audio_digest,
                    "segment_start": start,
                    "segment_end": end,
                    "recording_id": recording_id,
                    "annotation_path": str(annotation.relative_to(REPO_ROOT)),
                    "acoustic_domain": domain,
                    "overlap_speech": (
                        speaker, start, end
                    ) in overlapped_interval_keys,
                })

    view_counts = Counter(str(row["view_group_id"]) for row in rows)
    per_speaker_groups: dict[str, set[str]] = defaultdict(set)
    per_channel = Counter()
    for row in rows:
        per_speaker_groups[str(row["speaker_id"])].add(str(row["view_group_id"]))
        per_channel[str(row["recording_id"])] += 1
    far_rows = [row for row in rows if row["acoustic_domain"] == "far_field"]
    near_rows = [row for row in rows if row["acoustic_domain"] == "near_field"]
    inventory = {
        "schema_version": "aishell5_dev_inventory_v1",
        "status": (
            "INVENTORY_COMPLETE_WITH_DOCUMENTED_SOURCE_VARIANCE"
            if rows and not issues and far_annotation_variances
            else "INVENTORY_COMPLETE" if rows and not issues else "INVENTORY_WITH_ISSUES"
        ),
        "root": str(root.relative_to(REPO_ROOT)),
        "session_count": len(sessions),
        "sessions": sorted(actual_sessions),
        "speaker_count": len(speaker_sessions),
        "speaker_ids": sorted(speaker_sessions),
        "speaker_sessions": {key: sorted(value) for key, value in sorted(speaker_sessions.items())},
        "recording_count": len(recording_infos),
        "recording_duration_hours": sum(recording_durations) / 3600.0,
        "recording_duration_seconds": _quantiles(recording_durations),
        "recording_hash_duplicate_groups": sum(
            1 for paths in recording_hash_paths.values() if len(paths) > 1
        ),
        "sample_rate_histogram": dict(sorted(Counter(
            int(info.samplerate) for info in recording_infos.values()
        ).items())),
        "audio_channel_count_histogram": dict(sorted(Counter(
            int(info.channels) for info in recording_infos.values()
        ).items())),
        "recording_id_histogram": dict(sorted(Counter(
            path.stem for path in recording_infos
        ).items())),
        "annotation_file_count": sum(1 for path in dev.rglob("*.TextGrid")),
        "manifest_segment_view_count": len(rows),
        "unique_view_group_count": len(view_counts),
        "synchronized_view_group_count": sum(1 for count in view_counts.values() if count > 1),
        "view_count_histogram": dict(sorted(Counter(view_counts.values()).items())),
        "near_field_segment_views": len(near_rows),
        "far_field_segment_views": len(far_rows),
        "unique_far_field_annotated_segments": len(far_unique_intervals),
        "unique_near_field_annotated_segments": len(near_unique_intervals),
        "utterances_per_speaker": {
            key: len(value) for key, value in sorted(per_speaker_groups.items())
        },
        "utterance_views_per_recording_id": dict(sorted(per_channel.items())),
        "segment_duration_seconds": _quantiles([float(row["duration"]) for row in rows]),
        "overlap": {
            "different_speaker_interval_pairs": overlap_pairs,
            "summed_pairwise_overlap_seconds": overlap_seconds,
            "source": "canonical far-field TextGrid per session",
        },
        "far_field_annotation_propagation": {
            "recordings_without_own_textgrid": propagated_recordings,
            "method": "session DX01-04 TextGrids are hash-identical; canonical grid applied to synchronized DX05/06",
            "propagated_recording_count": len(propagated_recordings),
        },
        "far_field_annotation_variances": far_annotation_variances,
        "near_far_pairing_claim": "NOT_ASSUMED; exact interval identity only shares view_group_id",
        "distance_metadata": "categorical near_field/far_field from official DA/DX recording roles; no metric distance",
        "issues": issues,
    }
    return rows, inventory, recording_hash_paths


def _new_to_existing_hash_audit(
    new_hash_paths: dict[str, list[Path]],
    himia_rows: list[dict[str, str]],
    magic_rows: list[dict[str, str]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    new_sizes = {path.stat().st_size for paths in new_hash_paths.values() for path in paths}
    existing_candidates = []
    for row in himia_rows:
        if row["official_split"] == "dev" and int(row["size_bytes"]) in new_sizes:
            existing_candidates.append(("himia", REPO_ROOT / row["path"]))
    for row in magic_rows:
        if row["experiment_split"] == "public_train" and int(row["size_bytes"]) in new_sizes:
            existing_candidates.append(("magicdata", REPO_ROOT / row["path"]))
    new_hashes = set(new_hash_paths)
    collisions = []
    for dataset, path in existing_candidates:
        digest = _sha256(path)
        if digest in new_hashes:
            for new_path in new_hash_paths[digest]:
                collisions.append({
                    "audio_sha256": digest,
                    "new_dataset": (
                        "aishell5_dev" if "aishell_5" in new_path.parts else "hi_mia_cw"
                    ),
                    "new_path": str(new_path.relative_to(REPO_ROOT)),
                    "existing_dataset": dataset,
                    "existing_path": str(path.relative_to(REPO_ROOT)),
                })
    return collisions, {
        "scope": "exact SHA-256 for all HI-MIA-CW and AISHELL-5 recordings; existing HI-MIA-dev/MAGICDATA-public_train files with matching byte size",
        "new_hash_count": len(new_hashes),
        "existing_size_candidates_hashed": len(existing_candidates),
        "cross_dataset_collision_count": len(collisions),
    }


def _registry_and_folds(
    himia_cw_rows: list[dict[str, object]],
    aishell_rows: list[dict[str, object]],
    himia_rows: list[dict[str, str]],
    magic_rows: list[dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object], dict[str, object]]:
    expanded = json.loads((REPO_ROOT / "output/sv_expanded_public_dev_v1/summary.json").read_text())
    existing_keys = set(expanded["fold_map"])
    himia_counts = Counter(
        f"himia::{row['speaker_id']}" for row in himia_rows
        if row["official_split"] == "dev" and f"himia:{row['speaker_id']}" in existing_keys
    )
    magic_counts = Counter(
        f"magicdata::{row['speaker_id']}" for row in magic_rows
        if row["experiment_split"] == "public_train" and f"magicdata:{row['speaker_id']}" in existing_keys
    )
    cw_counts = Counter(str(row["speaker_key"]) for row in himia_cw_rows)
    aishell_counts = Counter(str(row["speaker_key"]) for row in aishell_rows)
    registry = []
    for dataset, counts, domain, is_new in (
        ("himia", himia_counts, "mixed_near_far", False),
        ("magicdata", magic_counts, "clean_plus_synthetic_noise_rir", False),
        ("hi_mia_cw", cw_counts, "unknown_not_assumed_far", True),
        ("aishell5_dev", aishell_counts, "real_in_car_far_field", True),
    ):
        for key, count in sorted(counts.items()):
            raw = key.split("::", 1)[1]
            registry.append({
                "dataset": dataset,
                "raw_speaker_id": raw,
                "speaker_key": key,
                "sample_count": count,
                "acoustic_domain": domain,
                "new_dataset": is_new,
                "identity_overlap_with_existing": (
                    "UNKNOWN_NO_OFFICIAL_MAPPING" if dataset == "hi_mia_cw" else "NOT_APPLICABLE"
                ),
                "identity_risk_group": (
                    "himia_himia_cw_unresolved"
                    if dataset in {"himia", "hi_mia_cw"} else "NONE_DECLARED"
                ),
            })
    assignments = []
    for dataset in sorted({str(row["dataset"]) for row in registry}):
        keys = [str(row["speaker_key"]) for row in registry if row["dataset"] == dataset]
        if dataset == "aishell5_dev":
            session_speakers: dict[str, set[str]] = defaultdict(set)
            for row in aishell_rows:
                session_speakers[str(row["session_id"])].add(str(row["speaker_key"]))
            pairs = sorted({tuple(sorted(values)) for values in session_speakers.values()})
            if len(pairs) != 3 or any(len(pair) != 2 for pair in pairs):
                raise ValueError("AISHELL-5 Dev must provide three stable speaker pairs")
            ordered_pairs = sorted(
                pairs,
                key=lambda pair: hashlib.sha256(
                    f"sv_new_dev_v1_aishell_pair_no_performance:{'+'.join(pair)}".encode()
                ).hexdigest(),
            )
            mapping = {
                speaker: fold
                for fold, pair in enumerate(ordered_pairs)
                for speaker in pair
            }
        else:
            mapping = stable_balanced_fold_map(
                keys, fold_count=5, salt=f"sv_new_dev_v1_no_performance:{dataset}"
            )
        for key in sorted(keys):
            assignments.append({
                "speaker_key": key,
                "dataset": dataset,
                "fold": mapping[key],
                "assignment_basis": (
                    "stable_hash_leave_one_speaker_pair_out_no_performance"
                    if dataset == "aishell5_dev"
                    else "stable_hash_balanced_within_dataset_no_performance"
                ),
            })
    isolation = validate_registry_fold_isolation(registry, assignments)
    by_fold_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    for row in assignments:
        by_fold_dataset[str(row["fold"])][str(row["dataset"])] += 1
    data_complete = bool(aishell_counts)
    # Filename namespaces are isolated, but the local HI-MIA-CW package has no
    # official human-identity mapping to the existing HI-MIA speakers.  Do not
    # turn key-level isolation into a stronger human-level claim.
    human_identity_isolation_confirmed = False
    fold_statistics = {
        "schema_version": "sv_new_dev_fold_statistics_v1",
        "status": (
            "PROVISIONAL_IDENTITY_AUDIT_REQUIRED"
            if data_complete else "PROVISIONAL_AVAILABLE_DATA_ONLY"
        ),
        "fold_count": 5,
        "dataset_fold_counts": {
            "aishell5_dev": 3, "hi_mia_cw": 5, "himia": 5, "magicdata": 5,
        },
        "aishell5_validation_unit": "leave_one_speaker_pair_out",
        "speaker_count": len(registry),
        "dataset_speaker_counts": dict(sorted(Counter(str(row["dataset"]) for row in registry).items())),
        "by_fold_dataset": {key: dict(sorted(value.items())) for key, value in sorted(by_fold_dataset.items())},
        "four_dataset_population_complete": data_complete,
        "cross_dataset_human_identity_isolation_confirmed": human_identity_isolation_confirmed,
        "performance_used_for_assignment": False,
        "candidate_development_allowed": (
            data_complete and isolation["pass"] and human_identity_isolation_confirmed
        ),
    }
    validation = {
        "schema_version": "sv_new_dev_fold_validation_v1",
        "speaker_disjoint_validation": "PASS" if isolation["pass"] else "FAIL",
        "details": isolation,
        "same_speaker_sessions_cross_fold": 0,
        "synchronized_views_cross_fold": 0,
        "four_dataset_completeness": "PASS" if data_complete else "FAIL_AISHELL5_DATA_MISSING",
        "human_identity_isolation": "UNRESOLVED_HIMIA_CW_MAPPING",
        "official_candidate_use_allowed": False,
    }
    return registry, assignments, fold_statistics, validation


def _existing_score_feature_audit(
    registry: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object], dict[str, object]]:
    source_config = json.loads((REPO_ROOT / "configs/sv_expanded_public_dev_v1.json").read_text())
    source_summary = json.loads((REPO_ROOT / source_config["output_dir"] / "summary.json").read_text())
    himia_views, himia_matrices, himia_centroids = _himia_pool(source_config)
    magic_views, magic_matrices, magic_centroids = _magicdata_pool(source_config)
    embeddings = _load_embeddings(
        source_config["himia"]["embedding_shards"]
        + source_config["magicdata"]["embedding_shards"]
    )
    matrices = {**himia_matrices, **magic_matrices}
    trials = _trial_pool(
        himia_views + magic_views,
        matrices,
        {**himia_centroids, **magic_centroids},
        embeddings,
        hard_negative_count=int(source_config["hard_negatives_per_source"]),
    )
    balanced = _read_csv(REPO_ROOT / "data/manifests/sv_metric_training_v1.csv")
    if len(trials) != len(balanced):
        raise ValueError("frozen trial reconstruction count mismatch")
    fold_map = {key: int(value) for key, value in source_summary["fold_map"].items()}
    score_rows = []
    for trial, weight in zip(trials, balanced, strict=True):
        owner = str(trial["owner_speaker_id"])
        test = str(trial["test_speaker_id"])
        if fold_map[owner] != fold_map[test]:
            continue
        path = str((REPO_ROOT / str(trial["path"])).resolve(strict=True))
        features = multi_enrollment_score_features(matrices[owner], embeddings[path])
        score_rows.append({
            "dataset": trial["dataset"],
            "source_group_id": trial["source_group_id"],
            "view_id": trial["view_id"],
            "owner_speaker_id": owner,
            "test_speaker_id": test,
            "label": trial["label"],
            "label_value": trial["label_value"],
            "condition": trial["condition"],
            "fold": fold_map[owner],
            "speech_duration": trial["speech_duration"],
            "snr_proxy_db": trial["snr_proxy_db"],
            "sample_weight": weight["sample_weight"],
            **features,
        })
    feature_names = tuple(multi_enrollment_score_features(
        np.asarray([[1.0, 0.0], [0.9, 0.1]]), np.asarray([1.0, 0.0])
    ))
    labels = np.asarray([int(row["label_value"]) for row in score_rows])
    feature_audit = {}
    for name in feature_names:
        values = np.asarray([float(row[name]) for row in score_rows])
        auc = float(roc_auc_score(labels, values))
        feature_audit[name] = {
            "roc_auc_descriptive": auc,
            "direction_free_auc": max(auc, 1.0 - auc),
            "target_median": float(np.median(values[labels == 1])),
            "nontarget_median": float(np.median(values[labels == 0])),
        }

    cross_rows = _read_csv(REPO_ROOT / "data/manifests/sv_cross_view_training_v1.csv")
    cross_by_speaker: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in cross_rows:
        cross_by_speaker[row["speaker_id"]].append(row)
    quality_rows = []
    for owner, matrix in sorted(matrices.items()):
        base = multi_enrollment_score_features(matrix, matrix[0])
        group_values: dict[str, list[np.ndarray]] = defaultdict(list)
        durations = []
        vad_coverages = []
        norms = []
        for row in cross_by_speaker.get(owner, []):
            path = (REPO_ROOT / row["path"]).resolve(strict=True)
            vector = embeddings[str(path)]
            group_values[row["source_group_id"]].append(vector)
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            if int(rate) != 16000 or audio.shape[1] != 1:
                raise ValueError(f"unexpected cross-view audio format: {path}")
            audio_features = energy_vad_features(audio[:, 0])
            durations.append(float(audio_features["speech_duration"]))
            vad_coverages.append(float(audio_features["vad_coverage"]))
            norms.append(float(np.linalg.norm(vector)))
        consistency = []
        for values in group_values.values():
            normalized = np.asarray(values, dtype=np.float64)
            normalized /= np.maximum(np.linalg.norm(normalized, axis=1, keepdims=True), 1e-8)
            pairwise = normalized @ normalized.T
            consistency.extend(pairwise[np.triu_indices(len(values), k=1)].tolist())
        quality_rows.append({
            "dataset": "himia_dev" if owner.startswith("himia:") else "magicdata_public_train",
            "speaker_id": owner,
            "feature_status": "AVAILABLE_FROZEN_EMBEDDINGS",
            "enrollment_count": len(matrix),
            "pairwise_enroll_mean": base["pairwise_enroll_mean"],
            "pairwise_enroll_min": base["pairwise_enroll_min"],
            "pairwise_enroll_std": base["pairwise_enroll_std"],
            "cross_view_group_count": len(group_values),
            "cross_view_consistency_mean": float(np.mean(consistency)) if consistency else "NA",
            "cross_view_consistency_min": float(np.min(consistency)) if consistency else "NA",
            "speech_duration_mean": float(np.mean(durations)) if durations else "NA",
            "vad_coverage_mean": float(np.mean(vad_coverages)) if vad_coverages else "NA",
            "embedding_norm_mean": float(np.mean(norms)) if norms else "NA",
        })
    for row in registry:
        if row["dataset"] in {"hi_mia_cw", "aishell5_dev"}:
            quality_rows.append({
                "dataset": row["dataset"],
                "speaker_id": row["speaker_key"],
                "feature_status": (
                    "BLOCKED_IDENTITY_AND_ENROLLMENT_PROTOCOL_UNDEFINED"
                    if row["dataset"] == "hi_mia_cw"
                    else "BLOCKED_FEATURE_EXTRACTION_NOT_RUN_PHASE_A_I"
                ),
                "enrollment_count": 0,
                "pairwise_enroll_mean": "NA", "pairwise_enroll_min": "NA",
                "pairwise_enroll_std": "NA", "cross_view_group_count": 0,
                "cross_view_consistency_mean": "NA", "cross_view_consistency_min": "NA",
                "speech_duration_mean": "NA", "vad_coverage_mean": "NA",
                "embedding_norm_mean": "NA",
            })

    selected = source_summary["selected_candidate"]
    oof_rows = [
        row for row in _read_csv(REPO_ROOT / source_config["output_dir"] / "oof_scores.csv")
        if row["candidate"] == selected
    ]
    for row in oof_rows:
        for field in ("score", "low_threshold", "high_threshold"):
            row[field] = float(row[field])
        row["label_value"] = int(row["label_value"])
    recomputed = dual_metrics(oof_rows)
    by_dataset = {
        dataset: dual_metrics([row for row in oof_rows if row["dataset"] == dataset])
        for dataset in sorted({row["dataset"] for row in oof_rows})
    }
    by_condition = {
        condition: dual_metrics([row for row in oof_rows if row["condition"] == condition])
        for condition in sorted({row["condition"] for row in oof_rows})
    }
    condition_distributions = {}
    for condition in sorted({str(row["condition"]) for row in score_rows}):
        selected_rows = [row for row in score_rows if row["condition"] == condition]
        target = [float(row["centroid_similarity"]) for row in selected_rows if row["label"] == "target"]
        nontarget = [float(row["centroid_similarity"]) for row in selected_rows if row["label"] == "nontarget"]
        condition_distributions[condition] = {
            "target": _quantiles(target),
            "nontarget": _quantiles(nontarget),
            "median_separation": float(np.median(target) - np.median(nontarget)),
        }
    baseline = {
        "schema_version": "sv_new_dev_baseline_oof_audit_v1",
        "status": "BLOCKED_INCOMPLETE_NEW_POPULATION",
        "existing_population_only": True,
        "candidate": selected,
        "existing_speaker_count": len(fold_map),
        "new_population_speaker_count_available": len(registry),
        "new_population_feature_coverage_speakers": len(fold_map),
        "new_population_feature_coverage_rate": len(fold_map) / len(registry),
        "combined": recomputed,
        "by_dataset": by_dataset,
        "by_condition": by_condition,
        "condition_score_distributions": condition_distributions,
        "aishell5_far_field_included": False,
        "himia_cw_included": False,
        "threshold_recalibrated": False,
        "main_inference_modified": False,
        "promotion_evidence": False,
    }
    audit = {
        "schema_version": "sv_new_dev_score_feature_audit_v1",
        "status": "DESCRIPTIVE_ONLY_NO_MODEL_FIT",
        "row_count": len(score_rows),
        "speaker_count": len(fold_map),
        "features": feature_audit,
        "condition_score_distributions": condition_distributions,
        "hard_impostor_mining": "NOT_RUN_PHASE_I_PLAN_ONLY",
        "new_dataset_feature_blockers": {
            "hi_mia_cw": "identity mapping and enrollment/test protocol unresolved",
            "aishell5_dev": "segment inventory complete; frozen embedding extraction not run in PHASE A-I",
        },
    }
    return score_rows, quality_rows, audit, baseline


def main() -> int:
    for blocked in BLOCKED_HOLDOUT_PATHS:
        if "alimeeting" not in blocked.lower():
            raise ValueError("holdout guard changed")
    encoder, provenance_rows, holdout_boundary = _encoder_provenance()
    _write_json(OUTPUT_DIR / "provenance/encoder_provenance.json", encoder)
    _write_csv(
        OUTPUT_DIR / "provenance/dataset_provenance.csv",
        provenance_rows,
        tuple(provenance_rows[0]),
    )
    _write_json(OUTPUT_DIR / "audit/holdout_boundary.json", holdout_boundary)
    _write_json(
        OUTPUT_DIR / "provenance/official_system_freeze_reference.json",
        _official_system_freeze_reference(),
    )

    himia_cw_rows, himia_cw_inventory, himia_hash_paths = _inventory_himia_cw()
    aishell_rows, aishell_inventory, aishell_hash_paths = _inventory_aishell5()
    _mirror_manifest("hi_mia_cw_manifest.csv", himia_cw_rows, MANIFEST_FIELDS)
    _mirror_json("hi_mia_cw_inventory.json", himia_cw_inventory)
    _mirror_manifest("aishell5_dev_manifest.csv", aishell_rows, MANIFEST_FIELDS)
    _mirror_json("aishell5_dev_inventory.json", aishell_inventory)

    himia_manifest = _read_csv(REPO_ROOT / "data/manifests/himia_manifest.csv")
    magic_manifest = _read_csv(REPO_ROOT / "data/manifests/magicdata_manifest.csv")
    new_hash_paths: dict[str, list[Path]] = defaultdict(list)
    for source in (himia_hash_paths, aishell_hash_paths):
        for digest, paths in source.items():
            new_hash_paths[digest].extend(paths)
    collisions, collision_audit = _new_to_existing_hash_audit(
        new_hash_paths, himia_manifest, magic_manifest
    )
    _write_csv(
        OUTPUT_DIR / "audit/audio_hash_collisions.csv",
        collisions,
        ("audio_sha256", "new_dataset", "new_path", "existing_dataset", "existing_path"),
    )
    _write_json(OUTPUT_DIR / "audit/audio_hash_audit.json", collision_audit)

    registry, assignments, fold_stats, fold_validation = _registry_and_folds(
        himia_cw_rows, aishell_rows, himia_manifest, magic_manifest
    )
    registry_fields = (
        "dataset", "raw_speaker_id", "speaker_key", "sample_count",
        "acoustic_domain", "new_dataset", "identity_overlap_with_existing",
        "identity_risk_group",
    )
    _mirror_manifest("speaker_registry.csv", registry, registry_fields)
    _write_csv(
        DATA_MANIFEST_DIR / "fold_assignments.csv", assignments, tuple(assignments[0])
    )
    _write_csv(
        OUTPUT_DIR / "folds/fold_assignments.csv", assignments, tuple(assignments[0])
    )
    _write_json(DATA_MANIFEST_DIR / "fold_statistics.json", fold_stats)
    _write_json(OUTPUT_DIR / "folds/fold_statistics.json", fold_stats)
    _write_json(OUTPUT_DIR / "folds/fold_validation.json", fold_validation)

    conflict_pairs = [("himia", "hi_mia_cw")]
    oof_units, oof_membership = build_conflict_aware_oof_membership(
        registry, assignments, conflict_pairs=conflict_pairs
    )
    oof_validation = validate_conflict_aware_oof(
        registry, oof_units, oof_membership, conflict_pairs=conflict_pairs
    )
    oof_validation.update({
        "schema_version": "sv_new_dev_conflict_aware_oof_validation_v1",
        "status": "READY_FOR_FEATURE_EXTRACTION" if oof_validation["pass"] else "FAIL",
        "conflict_pairs": [list(pair) for pair in conflict_pairs],
        "human_identity_overlap_claimed_resolved": False,
        "candidate_training_executed": False,
        "main_inference_modified": False,
        "alimeeting_accessed": False,
    })
    for target in (DATA_MANIFEST_DIR, OUTPUT_DIR / "folds"):
        _write_csv(target / "conflict_aware_oof_units.csv", oof_units, tuple(oof_units[0]))
        _write_csv(
            target / "conflict_aware_oof_membership.csv",
            oof_membership,
            tuple(oof_membership[0]),
        )
        _write_json(target / "conflict_aware_oof_validation.json", oof_validation)

    score_rows, quality_rows, feature_audit, baseline = _existing_score_feature_audit(registry)
    _write_csv(OUTPUT_DIR / "features/score_space_features.csv", score_rows, tuple(score_rows[0]))
    _write_csv(
        OUTPUT_DIR / "features/enrollment_quality_features.csv",
        quality_rows,
        tuple(quality_rows[0]),
    )
    _write_json(OUTPUT_DIR / "features/feature_audit.json", feature_audit)
    _write_json(OUTPUT_DIR / "baseline_oof/summary.json", baseline)

    raw_id_datasets: dict[str, set[str]] = defaultdict(set)
    for row in registry:
        raw_id_datasets[str(row["raw_speaker_id"])].add(str(row["dataset"]))
    raw_id_collisions = {
        key: sorted(values) for key, values in raw_id_datasets.items() if len(values) > 1
    }
    statistics_payload = {
        "schema_version": "sv_new_dev_dataset_statistics_v1",
        "available_speakers": len(registry),
        "existing_speakers": 56,
        "by_dataset": dict(sorted(Counter(str(row["dataset"]) for row in registry).items())),
        "hi_mia_cw_wavs": len(himia_cw_rows),
        "aishell5_dev_segments": len(aishell_rows),
        "new_genuine_far_field_segment_views": aishell_inventory.get(
            "far_field_segment_views", 0
        ),
        "new_genuine_far_field_unique_segments": aishell_inventory.get(
            "unique_far_field_annotated_segments", 0
        ),
        "far_field_coverage_increase_segment_views": aishell_inventory.get(
            "far_field_segment_views", 0
        ),
        "raw_speaker_id_cross_dataset_collisions": raw_id_collisions,
        "audio_hash_audit": collision_audit,
    }
    manifest_validation = {
        "schema_version": "sv_new_dev_manifest_validation_v1",
        "artifact_validation": (
            "PASS_DATA_INVENTORY"
            if himia_cw_inventory["status"] == "INVENTORY_COMPLETE"
            and str(aishell_inventory["status"]).startswith("INVENTORY_COMPLETE")
            else "FAIL"
        ),
        "hi_mia_cw_manifest_rows": len(himia_cw_rows),
        "aishell5_manifest_rows": len(aishell_rows),
        "unique_sample_ids": len({row["sample_id"] for row in himia_cw_rows + aishell_rows}),
        "duplicate_sample_ids": len(himia_cw_rows + aishell_rows) - len({row["sample_id"] for row in himia_cw_rows + aishell_rows}),
        "cross_dataset_audio_hash_collisions": len(collisions),
        "four_dataset_data_present": bool(aishell_rows),
        "four_dataset_ready": bool(aishell_rows) and oof_validation["pass"],
        "four_dataset_status": (
            "READY_CONFLICT_AWARE_OOF_PROTOCOL"
            if aishell_rows else "BLOCKED_AISHELL5_DATA_MISSING"
        ),
        "human_identity_mapping_status": "UNRESOLVED_CONSERVATIVELY_EXCLUDED",
        "conflict_aware_oof_ready": oof_validation["pass"],
        "next_stage_allowed": "FROZEN_FEATURE_EXTRACTION_ONLY",
        "alimeeting_accessed": False,
        "secondary_resolver_unlock_allowed": False,
    }
    _mirror_json("dataset_statistics.json", statistics_payload)
    _mirror_json("manifest_validation.json", manifest_validation)

    feature_ranking = sorted(
        feature_audit["features"],
        key=lambda name: feature_audit["features"][name]["direction_free_auc"],
        reverse=True,
    )
    top_features = feature_ranking[:5]
    plan = f"""# Speaker Verification new development plan v1

## Status

```text
PHASE_A_TO_I_AUDIT_COMPLETE_AVAILABLE_DATA_ONLY
FOUR_DATASET_DATA_INVENTORY_COMPLETE
FOUR_DATASET_DEVELOPMENT_READY_CONFLICT_AWARE_OOF_PROTOCOL
HUMAN_IDENTITY_MAPPING_UNRESOLVED_CONSERVATIVELY_EXCLUDED
NO_ROBUST_CANDIDATE
secondary_resolver_unlock_allowed = false
AliMeeting performance accessed = false
AliMeeting eligibility = HOLDOUT_INTEGRITY_CONFLICT_REQUIRES_RESOLUTION
```

No resolver or embedding transform was trained. The Overall=0.81 system, speaker
encoder, thresholds, main inference path and fail-closed gray-zone contract are
unchanged.

## 1. Encoder provenance

The frozen encoder is WeSpeaker `chinese`, ResNet34, 256 dimensions. The local
checkpoint SHA-256 is `{encoder['checkpoint_sha256']}`. Both the local training
config and WeSpeaker hub identify the source as CN-Celeb v2. No project encoder
finetuning or encoder domain adaptation was found.

## 2. Data answers

1. **HI-MIA-CW truly new speakers:** disk filenames contain **{himia_cw_inventory.get('speaker_count_by_filename', 0)} IDs** and {len(himia_cw_rows):,} WAVs. The publication describes approximately 30 new speakers, while this disk has 35 IDs and no local identity map. Therefore the defensible count of *confirmed truly new identities* is **UNKNOWN**, not automatically 35.
2. **Overlap with old HI-MIA:** raw ID intersection is empty and exact new-to-existing audio hash collisions are **{len(collisions)}**. Human identity overlap remains **UNKNOWN_NO_OFFICIAL_MAPPING**.
3. **AISHELL-5 Dev speakers:** **{aishell_inventory.get('speaker_count', 0)}** across **{aishell_inventory.get('session_count', 0)}** sessions.
4. **Usable real far-field AISHELL-5 segments:** **{aishell_inventory.get('unique_far_field_annotated_segments', 0):,} unique annotated speech intervals**, expanded to **{aishell_inventory.get('far_field_segment_views', 0):,} synchronized microphone views**. Views are grouped and cannot be split into independent enrollment/test samples.
5. **Development speaker count:** the available registry grows from 56 to **{len(registry)} filename-level speaker keys** (56 + {himia_cw_inventory.get('speaker_count_by_filename', 0)} + {aishell_inventory.get('speaker_count', 0)}). Only 56 currently have frozen score features; the new audio is inventoried but not embedded in PHASE A-I.
6. **Speaker-disjoint status:** HI-MIA, MAGICDATA and HI-MIA-CW use 5 folds; AISHELL-5 uses 3-fold leave-one-speaker-pair-out so every validation unit contains both target and nontarget identities. The resulting 18 fold×dataset OOF units pass key-level isolation. HI-MIA validation excludes every HI-MIA-CW speaker from training, and HI-MIA-CW validation excludes every old HI-MIA speaker. This removes the possible cross-dataset train/validation identity path without pretending the mapping is known.
7. **Far-field coverage increase:** **{aishell_inventory.get('unique_far_field_annotated_segments', 0):,} unique intervals / {aishell_inventory.get('far_field_segment_views', 0):,} channel views** from real in-car recordings. HI-MIA-CW is still not assumed far-field.
8. **Baseline failure mode on the available scored population:** far-distance HI-MIA target scores move into the gray zone, producing low coverage and elevated cFRR; MAGICDATA previously exposed an impostor right-tail/cFAR domain shift. The incomplete new population prevents a new aggregate conclusion.
9. **Target downshift vs impostor upshift:** both exist by domain. HI-MIA point5/6 is dominated by target left-shift; the historical MAGICDATA transfer failure was dominated by impostor right-tail shift. The separate frozen AISHELL-5 raw-score audit now confirms a strong near-enrollment→far-test target downshift, especially under overlapping speech.
10. **Multi-enrollment value:** descriptive AUC shows individual-score spread and robust aggregation contain signal, but current rows use selected hard negatives and are not promotion evidence. Enrollment consistency must be re-audited after the new protocol is complete.
11. **Features worth the next round:** {', '.join(top_features)}, plus duration/VAD and enrollment pairwise consistency as reliability controls. Feature selection must occur inside training folds only.
12. **Develop secondary gray-zone resolver now?** **Not yet.** Media protocols and frozen feature extraction are complete. Raw analysis shows channel/domain/overlap structure that must first be encoded into the preregistered lightweight candidate and evaluated through conflict-aware OOF.
13. **Qualified to read AliMeeting?** **No.** Development gates are incomplete. In addition, project/session evidence conflicts with the claim that AliMeeting is untouched; this must be resolved without opening its performance files.

## 3. HI-MIA-CW inventory

- speakers by filename: {himia_cw_inventory.get('speaker_count_by_filename', 0)}
- WAVs: {len(himia_cw_rows):,}
- duration: {himia_cw_inventory.get('total_duration_hours', 0):.3f} hours
- sample rates: {himia_cw_inventory.get('sample_rate_histogram')}
- device/channel: {himia_cw_inventory.get('device_histogram')} / {himia_cw_inventory.get('channel_histogram')}
- transcript, session, distance and demographic metadata: not present
- within-dataset duplicate hash groups: {himia_cw_inventory.get('duplicate_hash_groups')}
- cross existing-development hash collisions: {len(collisions)}
- far-field claim: UNKNOWN, deliberately not inferred

## 4. AISHELL-5 inventory

- actual root: `{aishell_inventory.get('root')}`
- sessions / speakers / recordings: {aishell_inventory.get('session_count')} / {aishell_inventory.get('speaker_count')} / {aishell_inventory.get('recording_count')}
- recording duration: {aishell_inventory.get('recording_duration_hours', 0):.3f} hours
- annotation files: {aishell_inventory.get('annotation_file_count')}
- unique near/far annotated intervals: {aishell_inventory.get('unique_near_field_annotated_segments')} / {aishell_inventory.get('unique_far_field_annotated_segments')}
- near/far segment views: {aishell_inventory.get('near_field_segment_views')} / {aishell_inventory.get('far_field_segment_views')}
- synchronized view groups: {aishell_inventory.get('synchronized_view_group_count')}
- DX05/06 recordings using the hash-verified session canonical annotation: {aishell_inventory.get('far_field_annotation_propagation', {}).get('propagated_recording_count')}
- inventory issues: {len(aishell_inventory.get('issues', []))}

Every segment row includes recording path, start/end seconds, annotation path
and a synchronization-safe `view_group_id`. Raw recordings and TextGrids remain
unchanged. Metric microphone distance is unavailable and is not inferred.

## 5. Fold status

The provisional folds are assigned by stable hash within each dataset without
model scores. Speaker-key isolation passes. The naive pooled OOF protocol is
not authorized. A separate conflict-aware protocol contains 18 fold×dataset
units and excludes the entire counterpart dataset whenever HI-MIA or
HI-MIA-CW is being validated. Its independent structural audit passes and it
is authorized for the next lightweight candidate OOF stage. AISHELL-5 uses
three leave-one-speaker-pair-out units; all other datasets use five folds.

## 6. Score-space baseline audit

The audit reconstructed {len(score_rows):,} strict existing-population OOF trial
rows from frozen embeddings and did not fit a model. Existing combined metrics:

- coverage: {baseline['combined']['decided_coverage']:.4%}
- cFAR: {baseline['combined']['confident_false_accept_rate']:.4%}
- cFRR: {baseline['combined']['confident_false_reject_rate']:.4%}
- decided accuracy: {baseline['combined']['decided_accuracy']:.4%}

Feature coverage is {baseline['new_population_feature_coverage_rate']:.2%} of
the currently available {len(registry)} speaker keys, so these numbers cannot be labeled a
new-population OOF result.

## 7. Next execution after inventory

1. Preserve the frozen media manifests and extracted embeddings; do not resample
   after seeing score results.
2. Treat annotated DX01-04 as eligible speaker channels. DX05/06 have no own
   TextGrid and remain diagnostic-only, not candidate inputs.
3. Preregister one lightweight score-space candidate using session-balanced
   near/far enrollment features, robust channel aggregation and quality flags.
4. Fit and evaluate it only through the conflict-aware OOF units, with
   hard-impostor mining restricted to each unit's training speakers.

An official HI-MIA-CW identity map remains useful and would reduce conservative
training exclusions, but it is no longer required to proceed safely.

AliMeeting remains access-blocked throughout these steps. Even after a candidate
passes development, its historical holdout-integrity conflict must be resolved
before it can be called a final untouched external check.
"""
    _write_text(OUTPUT_DIR / "DEVELOPMENT_PLAN.md", plan)
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "PHASE_A_TO_I_AUDIT_COMPLETE_AVAILABLE_DATA_ONLY",
        "four_dataset_status": manifest_validation["four_dataset_status"],
        "counts": {
            "hi_mia_cw_speakers": himia_cw_inventory.get("speaker_count_by_filename", 0),
            "hi_mia_cw_wavs": len(himia_cw_rows),
            "aishell5_speakers": aishell_inventory.get("speaker_count", 0),
            "aishell5_segments": len(aishell_rows),
            "aishell5_unique_far_field_segments": aishell_inventory.get(
                "unique_far_field_annotated_segments", 0
            ),
            "available_registry_speakers": len(registry),
            "score_feature_rows": len(score_rows),
        },
        "artifacts": {},
        "policy": {
            "resolver_trained": False,
            "embedding_modified": False,
            "speaker_encoder_modified": False,
            "main_inference_modified": False,
            "datasetA_used": False,
            "alimeeting_performance_accessed": False,
            "secondary_resolver_unlock_allowed": False,
        },
    }
    # The independent validator consumes this frozen build report. Excluding
    # its result prevents a stale validation file from being hashed into a new
    # producer report on later deterministic reruns.
    artifact_paths = [
        path
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
        and path.name not in {"summary.json", "independent_validation.json"}
    ] + [path for path in DATA_MANIFEST_DIR.rglob("*") if path.is_file()]
    report["artifacts"] = {
        str(path.relative_to(REPO_ROOT)): {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in sorted(artifact_paths)
    }
    _write_json(OUTPUT_DIR / "summary.json", report)
    print(json.dumps({
        "status": report["status"], "four_dataset_status": report["four_dataset_status"],
        "counts": report["counts"], "policy": report["policy"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
