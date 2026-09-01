#!/usr/bin/env python3
"""Freeze lightweight enrollment/test media protocols for new SV datasets.

No embeddings or models are created here. Selection is deterministic, uses no
performance values and preserves AISHELL-5 synchronized microphone groups.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "data/manifests/sv_new_dev_v1"
OUTPUT_DIR = ROOT / "output/sv_new_dev_v1/protocol"
SCHEMA = "sv_new_media_protocol_v1"
FIELDS = (
    "protocol_sample_id", "dataset", "speaker_id", "speaker_key", "role",
    "condition", "session_id", "utterance_id", "channel", "device",
    "duration", "sample_rate", "path", "segment_start", "segment_end",
    "text", "view_group_id", "protocol_group_id", "overlap_speech",
    "sample_weight", "audio_sha256", "selection_basis",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_order(values: list[str], *, salt: str) -> list[str]:
    return sorted(
        values,
        key=lambda value: (
            hashlib.sha256(f"{SCHEMA}:{salt}:{value}".encode()).hexdigest(), value
        ),
    )


def protocol_row(
    row: dict[str, str], *, role: str, condition: str, weight: float
) -> dict[str, object]:
    return {
        "protocol_sample_id": f"{role}::{row['sample_id']}",
        "dataset": row["dataset"],
        "speaker_id": row["speaker_id"],
        "speaker_key": row["speaker_key"],
        "role": role,
        "condition": condition,
        "session_id": row["session_id"],
        "utterance_id": row["utterance_id"],
        "channel": row["channel"],
        "device": row["device"],
        "duration": row["duration"],
        "sample_rate": row["sample_rate"],
        "path": row["path"],
        "segment_start": row.get("segment_start") or "NA",
        "segment_end": row.get("segment_end") or "NA",
        "text": row["text"],
        "view_group_id": row["view_group_id"],
        "protocol_group_id": row["view_group_id"],
        "overlap_speech": row.get("overlap_speech") or "False",
        "sample_weight": weight,
        "audio_sha256": row["audio_sha256"],
        "selection_basis": "stable_sha256_no_performance",
    }


def build_himia_cw(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    by_speaker: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if 0.8 <= float(row["duration"]) <= 4.0:
            by_speaker[row["speaker_id"]].append(row)
    for speaker, speaker_rows in sorted(by_speaker.items()):
        used_utterances: set[str] = set()
        enrollment: list[dict[str, str]] = []
        test: list[dict[str, str]] = []
        for speed in ("fast", "normal", "slow"):
            candidates = {row["sample_id"]: row for row in speaker_rows if row["speed"] == speed}
            for sample_id in stable_order(list(candidates), salt=f"himia:{speaker}:{speed}:enroll"):
                row = candidates[sample_id]
                if row["utterance_id"] in used_utterances:
                    continue
                enrollment.append(row)
                used_utterances.add(row["utterance_id"])
                if sum(value["speed"] == speed for value in enrollment) == 2:
                    break
        for speed in ("fast", "normal", "slow"):
            candidates = {row["sample_id"]: row for row in speaker_rows if row["speed"] == speed}
            for sample_id in stable_order(list(candidates), salt=f"himia:{speaker}:{speed}:test"):
                row = candidates[sample_id]
                if row["utterance_id"] in used_utterances:
                    continue
                test.append(row)
                used_utterances.add(row["utterance_id"])
                if sum(value["speed"] == speed for value in test) == 8:
                    break
        if len(enrollment) != 6 or len(test) != 24:
            raise ValueError(f"insufficient balanced HI-MIA-CW media for {speaker}")
        selected.extend(
            protocol_row(
                row, role="enrollment", condition=f"speed_{row['speed']}",
                weight=1.0 / len(enrollment),
            )
            for row in enrollment
        )
        selected.extend(
            protocol_row(
                row, role="test", condition=f"speed_{row['speed']}",
                weight=1.0 / len(test),
            )
            for row in test
        )
    return selected


def build_aishell5(rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    by_session: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    pair_sessions: dict[str, list[str]] = defaultdict(list)
    session_pair: dict[str, str] = {}
    for session, values in sorted(by_session.items()):
        speakers = sorted({row["speaker_id"] for row in values})
        if len(speakers) != 2:
            raise ValueError(f"AISHELL-5 session must contain exactly two speakers: {session}")
        pair = "+".join(speakers)
        pair_sessions[pair].append(session)
        session_pair[session] = pair
    enrollment_sessions: dict[str, list[str]] = {}
    for pair, sessions in sorted(pair_sessions.items()):
        pair_speakers = pair.split("+")
        eligible_sessions = []
        for session in sessions:
            clean_counts = Counter(
                row["speaker_id"] for row in by_session[session]
                if row["acoustic_domain"] == "near_field"
                and 0.8 <= float(row["duration"]) <= 4.0
                and row["overlap_speech"].lower() != "true"
            )
            if all(clean_counts[speaker] >= 6 for speaker in pair_speakers):
                eligible_sessions.append(session)
        if len(eligible_sessions) < 2:
            raise ValueError(f"speaker pair lacks two clean enrollment sessions: {pair}")
        enrollment_sessions[pair] = stable_order(
            eligible_sessions, salt=f"aishell5:{pair}:enrollment_sessions"
        )[:2]

    selected_base: list[tuple[dict[str, str], str, str]] = []
    speakers = sorted({row["speaker_id"] for row in rows})
    for speaker in speakers:
        speaker_sessions = sorted({
            row["session_id"] for row in rows if row["speaker_id"] == speaker
        })
        enroll_sessions = set(enrollment_sessions[session_pair[speaker_sessions[0]]])
        for session in sorted(enroll_sessions):
            candidates = {
                row["sample_id"]: row for row in by_session[session]
                if row["speaker_id"] == speaker
                and row["acoustic_domain"] == "near_field"
                and 0.8 <= float(row["duration"]) <= 4.0
                and row["overlap_speech"].lower() != "true"
            }
            chosen = stable_order(
                list(candidates), salt=f"aishell5:{speaker}:{session}:enrollment"
            )[:6]
            if len(chosen) != 6:
                raise ValueError(f"insufficient AISHELL-5 enrollment media: {speaker}/{session}")
            selected_base.extend((candidates[key], "enrollment", "near_clean") for key in chosen)

        for session in sorted(set(speaker_sessions) - enroll_sessions):
            far_rows = [
                row for row in by_session[session]
                if row["speaker_id"] == speaker
                and row["acoustic_domain"] == "far_field"
                and 0.8 <= float(row["duration"]) <= 4.0
            ]
            groups: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in far_rows:
                groups[row["view_group_id"]].append(row)
            by_condition: dict[str, list[str]] = defaultdict(list)
            for group_id, values in groups.items():
                condition = (
                    "far_overlap" if values[0]["overlap_speech"].lower() == "true"
                    else "far_clean"
                )
                by_condition[condition].append(group_id)
            # Four clean plus four overlap groups is the largest uniform,
            # speaker-session-balanced lightweight slice supported by every
            # possible held-out session after the preregistered duration filter.
            for condition, limit in (("far_clean", 4), ("far_overlap", 4)):
                chosen_groups = stable_order(
                    by_condition[condition],
                    salt=f"aishell5:{speaker}:{session}:{condition}",
                )[:limit]
                if len(chosen_groups) != limit:
                    raise ValueError(
                        f"insufficient AISHELL-5 {condition} groups: {speaker}/{session}"
                    )
                for group_id in chosen_groups:
                    selected_base.extend(
                        (row, "test", condition) for row in groups[group_id]
                    )

    role_speaker_rows: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, (row, role, condition) in enumerate(selected_base):
        role_speaker_rows[(row["speaker_id"], role, condition)].append(index)
    weights = [0.0] * len(selected_base)
    if any(role == "enrollment" for _, role, _ in selected_base):
        for speaker in speakers:
            indices = [
                index for index, (row, role, _) in enumerate(selected_base)
                if row["speaker_id"] == speaker and role == "enrollment"
            ]
            for index in indices:
                weights[index] = 1.0 / len(indices)
    for (speaker, role, condition), indices in role_speaker_rows.items():
        if role != "test":
            continue
        group_indices: dict[str, list[int]] = defaultdict(list)
        for index in indices:
            group_indices[selected_base[index][0]["view_group_id"]].append(index)
        for values in group_indices.values():
            for index in values:
                weights[index] = 1.0 / len(group_indices) / len(values)
    selected = [
        protocol_row(row, role=role, condition=condition, weight=weights[index])
        for index, (row, role, condition) in enumerate(selected_base)
    ]
    return selected, {
        "speaker_pair_sessions": dict(sorted(pair_sessions.items())),
        "enrollment_sessions_by_pair": dict(sorted(enrollment_sessions.items())),
        "enrollment_session_eligibility": "both speakers have >=6 clean 0.8-4.0s near-field intervals",
        "session_selection_uses_performance": False,
    }


def validate_protocol(
    himia: list[dict[str, object]], aishell: list[dict[str, object]]
) -> dict[str, object]:
    errors: list[dict[str, object]] = []
    all_rows = himia + aishell
    ids = [str(row["protocol_sample_id"]) for row in all_rows]
    if len(ids) != len(set(ids)):
        errors.append({"reason": "duplicate_protocol_sample_id"})
    for row in all_rows:
        lowered = f"{row['path']} {row.get('text', '')}".lower()
        if "alimeeting" in lowered or "dataseta" in lowered:
            errors.append({"reason": "blocked_boundary", "id": row["protocol_sample_id"]})
    himia_by_speaker: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in himia:
        himia_by_speaker[str(row["speaker_id"])].append(row)
    for speaker, rows in himia_by_speaker.items():
        enrollment = [row for row in rows if row["role"] == "enrollment"]
        test = [row for row in rows if row["role"] == "test"]
        enroll_utts = {row["utterance_id"] for row in enrollment}
        test_utts = {row["utterance_id"] for row in test}
        if len(enrollment) != 6 or len(test) != 24 or enroll_utts & test_utts:
            errors.append({"reason": "himia_role_or_utterance_leakage", "speaker": speaker})
    aishell_by_speaker: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in aishell:
        aishell_by_speaker[str(row["speaker_id"])].append(row)
    for speaker, rows in aishell_by_speaker.items():
        enrollment = [row for row in rows if row["role"] == "enrollment"]
        test = [row for row in rows if row["role"] == "test"]
        if {row["session_id"] for row in enrollment} & {row["session_id"] for row in test}:
            errors.append({"reason": "aishell_session_leakage", "speaker": speaker})
        if len(enrollment) != 12:
            errors.append({"reason": "aishell_enrollment_count", "speaker": speaker})
        test_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in test:
            test_groups[str(row["view_group_id"])].append(row)
        for group_id, values in test_groups.items():
            if len(values) not in {4, 6} or len({row["channel"] for row in values}) != len(values):
                errors.append({"reason": "aishell_sync_group_incomplete", "group": group_id})
    return {
        "schema_version": "sv_new_media_protocol_validation_v1",
        "pass": not errors,
        "status": "FROZEN_READY_FOR_EMBEDDING_EXTRACTION" if not errors else "FAIL",
        "selection_uses_performance": False,
        "speaker_encoder_modified": False,
        "candidate_trained": False,
        "alimeeting_accessed": False,
        "counts": {
            "himia_cw_rows": len(himia),
            "himia_cw_speakers": len(himia_by_speaker),
            "aishell5_rows": len(aishell),
            "aishell5_speakers": len(aishell_by_speaker),
            "aishell5_test_view_groups": len({
                row["view_group_id"] for row in aishell if row["role"] == "test"
            }),
        },
        "by_dataset_role_condition": {
            "|".join(key): count for key, count in sorted(Counter(
                (str(row["dataset"]), str(row["role"]), str(row["condition"]))
                for row in all_rows
            ).items())
        },
        "errors": errors,
    }


def main() -> int:
    himia_source = MANIFEST_DIR / "hi_mia_cw_manifest.csv"
    aishell_source = MANIFEST_DIR / "aishell5_dev_manifest.csv"
    himia = build_himia_cw(read_csv(himia_source))
    aishell, aishell_session_protocol = build_aishell5(read_csv(aishell_source))
    validation = validate_protocol(himia, aishell)
    if not validation["pass"]:
        raise ValueError(json.dumps(validation["errors"][:10], ensure_ascii=False))
    for target in (MANIFEST_DIR, OUTPUT_DIR):
        write_csv(target / "himia_cw_protocol.csv", himia)
        write_csv(target / "aishell5_dev_protocol.csv", aishell)
        write_json(target / "protocol_validation.json", validation)
        write_json(target / "aishell5_session_protocol.json", aishell_session_protocol)
    freeze = {
        "schema_version": "sv_new_media_protocol_freeze_v1",
        "status": "FROZEN",
        "source_manifests": {
            str(himia_source.relative_to(ROOT)): sha256(himia_source),
            str(aishell_source.relative_to(ROOT)): sha256(aishell_source),
        },
        "protocol_manifests": {
            str((MANIFEST_DIR / "himia_cw_protocol.csv").relative_to(ROOT)): sha256(
                MANIFEST_DIR / "himia_cw_protocol.csv"
            ),
            str((MANIFEST_DIR / "aishell5_dev_protocol.csv").relative_to(ROOT)): sha256(
                MANIFEST_DIR / "aishell5_dev_protocol.csv"
            ),
        },
        "encoder_checkpoint_sha256": "e44852f375b6e22de812f64dc8dad17d2634ed44b90098b5da6c36e0a076cc30",
        "selection_uses_performance": False,
        "future_protocol_mutation_allowed_after_scoring": False,
        "candidate_trained": False,
        "alimeeting_accessed": False,
    }
    write_json(OUTPUT_DIR / "protocol_freeze.json", freeze)
    print(json.dumps({
        "status": validation["status"], "counts": validation["counts"],
        "conditions": validation["by_dataset_role_condition"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
