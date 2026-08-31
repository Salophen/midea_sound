"""Build a locked MAGICDATA speaker-verification holdout without touching raw data."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence


SCHEMA_VERSION = "magicdata_sv_holdout_v1"


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def select_speaker_protocol(
    rows: Sequence[Mapping[str, str]],
    *,
    enroll_per_speaker: int,
    tests_per_speaker: int,
    salt: str,
) -> tuple[dict[str, object], ...]:
    """Select clean enrollments and balanced target/non-target trials."""
    if enroll_per_speaker <= 0 or tests_per_speaker <= 0:
        raise ValueError("enrollment and test counts must be positive")
    by_speaker: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        if (
            row.get("header_valid", "").lower() == "true"
            and row.get("command_like_candidate", "").lower() == "true"
        ):
            by_speaker[row["speaker_id"]].append(row)
    if len(by_speaker) < 3:
        raise ValueError("at least three eligible speakers are required")
    selected: dict[str, tuple[list[Mapping[str, str]], list[Mapping[str, str]]]] = {}
    needed = enroll_per_speaker + tests_per_speaker
    for speaker, speaker_rows in sorted(by_speaker.items()):
        ordered = sorted(
            speaker_rows,
            key=lambda row: (
                stable_hash(f"{salt}:utterance:{row['utterance_id']}"),
                row["utterance_id"],
            ),
        )
        if len(ordered) < needed:
            raise ValueError(f"not enough eligible utterances for {speaker}")
        selected[speaker] = (ordered[:enroll_per_speaker], ordered[enroll_per_speaker:needed])

    speakers = sorted(selected)
    trials: list[dict[str, object]] = []
    for owner in speakers:
        enrollments, targets = selected[owner]
        enrollment_ids = "|".join(str(row["utterance_id"]) for row in enrollments)
        enrollment_paths = "|".join(str(row["path"]) for row in enrollments)
        for index, test_row in enumerate(targets):
            trials.append(
                {
                    "pair_id": f"magicdata:{owner}:target:{index:03d}",
                    "owner_speaker_id": owner,
                    "label": "target",
                    "enrollment_utterance_ids": enrollment_ids,
                    "enrollment_paths": enrollment_paths,
                    "test_speaker_id": owner,
                    "test_utterance_id": test_row["utterance_id"],
                    "test_path": test_row["path"],
                    "transcript": test_row["transcript"],
                    "source_experiment_split": test_row["experiment_split"],
                    "holdout_role": "locked_external_test",
                }
            )
        other_speakers = sorted(
            (speaker for speaker in speakers if speaker != owner),
            key=lambda speaker: (stable_hash(f"{salt}:impostor:{owner}:{speaker}"), speaker),
        )
        for index in range(tests_per_speaker):
            impostor = other_speakers[index % len(other_speakers)]
            impostor_tests = selected[impostor][1]
            test_row = impostor_tests[
                int(stable_hash(f"{salt}:impostor-row:{owner}:{index}")[:8], 16)
                % len(impostor_tests)
            ]
            trials.append(
                {
                    "pair_id": f"magicdata:{owner}:nontarget:{index:03d}",
                    "owner_speaker_id": owner,
                    "label": "nontarget",
                    "enrollment_utterance_ids": enrollment_ids,
                    "enrollment_paths": enrollment_paths,
                    "test_speaker_id": impostor,
                    "test_utterance_id": test_row["utterance_id"],
                    "test_path": test_row["path"],
                    "transcript": test_row["transcript"],
                    "source_experiment_split": test_row["experiment_split"],
                    "holdout_role": "locked_external_test",
                }
            )
    return tuple(trials)


def load_manifest(path: Path) -> tuple[dict[str, str], ...]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle))


def select_rirs_assets(rows: Sequence[Mapping[str, str]], *, salt: str) -> Mapping[str, tuple[str, ...]]:
    filters = {
        "real_rir": lambda row: row["asset_subtype"] == "real_rir",
        "simulated_rir": lambda row: row["asset_subtype"] == "simulated_rir",
        "noise": lambda row: row["asset_subtype"] == "point_source_noise"
        and row["noise_class"] == "background",
    }
    selected = {}
    for kind, predicate in filters.items():
        candidates = [
            row["path"]
            for row in rows
            if row.get("direct_augmentation_ok", "").lower() == "true"
            and row.get("sample_rate") == "16000"
            and predicate(row)
        ]
        ordered = sorted(candidates, key=lambda value: (stable_hash(f"{salt}:{kind}:{value}"), value))
        if len(ordered) < 8:
            raise ValueError(f"not enough eligible {kind} assets")
        selected[kind] = tuple(ordered[:8])
    return selected


def condition_rows(
    trials: Sequence[Mapping[str, object]],
    *,
    assets: Mapping[str, Sequence[str]],
    conditions: Sequence[str],
    salt: str,
) -> tuple[dict[str, object], ...]:
    supported = {
        "clean", "real_rir", "simulated_rir", "noise_10db", "noise_5db",
        "real_rir_noise_5db",
    }
    if not set(conditions) <= supported:
        raise ValueError("unsupported condition")
    rows = []
    for trial in trials:
        utterance = str(trial["test_utterance_id"])
        index = int(stable_hash(f"{salt}:asset:{utterance}")[:8], 16)
        real_rir = assets["real_rir"][index % len(assets["real_rir"])]
        simulated_rir = assets["simulated_rir"][index % len(assets["simulated_rir"])]
        noise = assets["noise"][index % len(assets["noise"])]
        stem = Path(utterance).stem
        for condition in conditions:
            clean = condition == "clean"
            rows.append(
                {
                    **trial,
                    "condition": condition,
                    "condition_id": f"{trial['pair_id']}:{condition}",
                    "conditioned_test_path": (
                        trial["test_path"]
                        if clean
                        else f"data/synthetic/magicdata_sv_holdout_v1/{condition}/{stem}.wav"
                    ),
                    "rir_path": (
                        real_rir
                        if condition in {"real_rir", "real_rir_noise_5db"}
                        else simulated_rir if condition == "simulated_rir" else ""
                    ),
                    "noise_path": noise if "noise" in condition else "",
                    "snr_db": 10 if condition == "noise_10db" else 5 if "noise_5db" in condition else "",
                    "materialized": clean,
                }
            )
    return tuple(rows)
