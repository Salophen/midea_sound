"""Data-only helpers for the new speaker-verification development phase."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np


_HI_MIA_CW_NAME = re.compile(
    r"^(?P<speaker>\d{4})_(?P<device>M\d{2}_\d{2})_"
    r"(?P<speed>fast|normal|slow)_(?P<utterance>\d{4})\.wav$",
    re.IGNORECASE,
)

_TEXTGRID_TIER_NAME = re.compile(r'^\s*name\s*=\s*"(.*)"\s*$')
_TEXTGRID_INTERVAL = re.compile(r"^\s*intervals\s*\[(\d+)\]\s*:\s*$")
_TEXTGRID_XMIN = re.compile(r"^\s*xmin\s*=\s*([-+0-9.eE]+)\s*$")
_TEXTGRID_XMAX = re.compile(r"^\s*xmax\s*=\s*([-+0-9.eE]+)\s*$")
_TEXTGRID_TEXT = re.compile(r'^\s*text\s*=\s*"(.*)"\s*$')


def parse_himia_cw_filename(name: str) -> dict[str, str] | None:
    match = _HI_MIA_CW_NAME.fullmatch(name)
    if match is None:
        return None
    values = {key: value.lower() for key, value in match.groupdict().items()}
    values["speaker"] = values["speaker"]
    values["device"] = values["device"].upper()
    values["channel"] = values["device"].rsplit("_", 1)[-1]
    return values


def parse_long_textgrid(text: str) -> list[dict[str, object]]:
    """Parse non-empty intervals from a Praat long TextGrid.

    AISHELL-5 uses IntervalTier annotations.  The parser intentionally retains
    only values present in the file and does not infer speaker labels from file
    names or tier order.
    """
    tier_name: str | None = None
    interval_index: int | None = None
    xmin: float | None = None
    xmax: float | None = None
    intervals: list[dict[str, object]] = []
    for line in text.splitlines():
        match = _TEXTGRID_TIER_NAME.match(line)
        if match:
            tier_name = match.group(1).replace('""', '"').strip()
            continue
        match = _TEXTGRID_INTERVAL.match(line)
        if match:
            interval_index = int(match.group(1))
            xmin = None
            xmax = None
            continue
        if interval_index is None:
            continue
        match = _TEXTGRID_XMIN.match(line)
        if match and xmin is None:
            xmin = float(match.group(1))
            continue
        match = _TEXTGRID_XMAX.match(line)
        if match and xmax is None:
            xmax = float(match.group(1))
            continue
        match = _TEXTGRID_TEXT.match(line)
        if not match:
            continue
        value = match.group(1).replace('""', '"').strip()
        if value and tier_name and xmin is not None and xmax is not None:
            if xmax <= xmin:
                raise ValueError("TextGrid interval has non-positive duration")
            intervals.append({
                "speaker_id": tier_name,
                "interval_index": interval_index,
                "start": xmin,
                "end": xmax,
                "text": value,
            })
        interval_index = None
        xmin = None
        xmax = None
    return intervals


def stable_balanced_fold_map(
    speaker_keys: Sequence[str], *, fold_count: int, salt: str
) -> dict[str, int]:
    unique = sorted(set(speaker_keys))
    if len(unique) < fold_count:
        raise ValueError("speaker count must be at least fold_count")
    ordered = sorted(
        unique,
        key=lambda value: (
            hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest(),
            value,
        ),
    )
    return {speaker: index % fold_count for index, speaker in enumerate(ordered)}


def multi_enrollment_score_features(
    enrollment_embeddings: np.ndarray, test_embedding: np.ndarray
) -> dict[str, float]:
    enrollment = np.asarray(enrollment_embeddings, dtype=np.float64)
    test = np.asarray(test_embedding, dtype=np.float64).reshape(-1)
    if enrollment.ndim != 2 or enrollment.shape[0] < 2 or enrollment.shape[1] != test.size:
        raise ValueError("enrollment and test embeddings must align")
    enrollment /= np.maximum(np.linalg.norm(enrollment, axis=1, keepdims=True), 1e-8)
    test /= max(float(np.linalg.norm(test)), 1e-8)
    centroid = enrollment.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    similarities = enrollment @ test
    ordered = np.sort(similarities)
    pairwise = enrollment @ enrollment.T
    pair_values = pairwise[np.triu_indices(enrollment.shape[0], k=1)]
    return {
        "centroid_similarity": float(centroid @ test),
        "mean_similarity": float(np.mean(similarities)),
        "max_similarity": float(np.max(similarities)),
        "min_similarity": float(np.min(similarities)),
        "median_similarity": float(np.median(similarities)),
        "top2_mean": float(np.mean(ordered[-2:])),
        "top3_mean": float(np.mean(ordered[-min(3, ordered.size):])),
        "similarity_std": float(np.std(similarities)),
        "similarity_range": float(np.max(similarities) - np.min(similarities)),
        "pairwise_enroll_mean": float(np.mean(pair_values)),
        "pairwise_enroll_min": float(np.min(pair_values)),
        "pairwise_enroll_std": float(np.std(pair_values)),
    }


def validate_registry_fold_isolation(
    registry: Sequence[Mapping[str, object]],
    assignments: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    registry_keys = {str(row["speaker_key"]) for row in registry}
    folds_by_speaker: dict[str, set[int]] = defaultdict(set)
    for row in assignments:
        folds_by_speaker[str(row["speaker_key"])].add(int(row["fold"]))
    missing = sorted(registry_keys - set(folds_by_speaker))
    extra = sorted(set(folds_by_speaker) - registry_keys)
    crossing = sorted(key for key, values in folds_by_speaker.items() if len(values) != 1)
    return {
        "pass": not missing and not extra and not crossing,
        "missing_speakers": missing,
        "extra_speakers": extra,
        "speakers_crossing_folds": crossing,
    }


def build_conflict_aware_oof_membership(
    registry: Sequence[Mapping[str, object]],
    assignments: Sequence[Mapping[str, object]],
    *,
    conflict_pairs: Sequence[tuple[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build fold × dataset OOF units with conservative identity exclusions.

    A conflict pair means that human-identity overlap between two dataset
    namespaces is unresolved.  When one side is the validation dataset, every
    speaker from the other side is excluded from training.
    """
    fold_by_speaker = {
        str(row["speaker_key"]): int(row["fold"]) for row in assignments
    }
    datasets = sorted({str(row["dataset"]) for row in registry})
    folds = sorted(set(fold_by_speaker.values()))
    conflicts = {tuple(pair) for pair in conflict_pairs} | {
        (right, left) for left, right in conflict_pairs
    }
    units: list[dict[str, object]] = []
    membership: list[dict[str, object]] = []
    for validation_dataset in datasets:
        for fold in folds:
            if not any(
                str(row["dataset"]) == validation_dataset
                and fold_by_speaker[str(row["speaker_key"])] == fold
                for row in registry
            ):
                continue
            unit_id = f"fold{fold}::{validation_dataset}"
            counts: defaultdict[str, int] = defaultdict(int)
            for row in registry:
                key = str(row["speaker_key"])
                dataset = str(row["dataset"])
                speaker_fold = fold_by_speaker[key]
                if dataset == validation_dataset and speaker_fold == fold:
                    role = "validation"
                    reason = "held_out_validation_speaker"
                elif speaker_fold == fold:
                    role = "excluded"
                    reason = "held_out_fold_other_dataset"
                elif (validation_dataset, dataset) in conflicts:
                    role = "excluded"
                    reason = "unresolved_cross_dataset_identity_conflict"
                else:
                    role = "train"
                    reason = "speaker_disjoint_training"
                counts[role] += 1
                membership.append({
                    "unit_id": unit_id,
                    "fold": fold,
                    "validation_dataset": validation_dataset,
                    "speaker_key": key,
                    "speaker_dataset": dataset,
                    "speaker_fold": speaker_fold,
                    "role": role,
                    "reason": reason,
                })
            units.append({
                "unit_id": unit_id,
                "fold": fold,
                "validation_dataset": validation_dataset,
                "train_speaker_count": counts["train"],
                "validation_speaker_count": counts["validation"],
                "excluded_speaker_count": counts["excluded"],
                "performance_used": False,
                "policy": "fold_holdout_plus_cross_dataset_identity_conflict_exclusion",
            })
    return units, membership


def validate_conflict_aware_oof(
    registry: Sequence[Mapping[str, object]],
    units: Sequence[Mapping[str, object]],
    membership: Sequence[Mapping[str, object]],
    *,
    conflict_pairs: Sequence[tuple[str, str]],
) -> dict[str, object]:
    registry_keys = {str(row["speaker_key"]) for row in registry}
    conflicts = {tuple(pair) for pair in conflict_pairs} | {
        (right, left) for left, right in conflict_pairs
    }
    by_unit: defaultdict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in membership:
        by_unit[str(row["unit_id"])].append(row)
    errors: list[dict[str, object]] = []
    validation_coverage: defaultdict[str, int] = defaultdict(int)
    for unit in units:
        unit_id = str(unit["unit_id"])
        rows = by_unit[unit_id]
        if {str(row["speaker_key"]) for row in rows} != registry_keys:
            errors.append({"unit_id": unit_id, "reason": "registry_coverage"})
        validation = [row for row in rows if row["role"] == "validation"]
        train = [row for row in rows if row["role"] == "train"]
        if not validation or not train:
            errors.append({"unit_id": unit_id, "reason": "empty_train_or_validation"})
        validation_dataset = str(unit["validation_dataset"])
        for row in validation:
            validation_coverage[str(row["speaker_key"])] += 1
        leaked_datasets = sorted({
            str(row["speaker_dataset"])
            for row in train
            if (validation_dataset, str(row["speaker_dataset"])) in conflicts
        })
        if leaked_datasets:
            errors.append({
                "unit_id": unit_id,
                "reason": "identity_conflict_dataset_in_training",
                "datasets": leaked_datasets,
            })
    missing_or_repeated = sorted(
        key for key in registry_keys if validation_coverage[key] != 1
    )
    if missing_or_repeated:
        errors.append({
            "reason": "validation_coverage_not_exactly_once",
            "speaker_keys": missing_or_repeated,
        })
    return {
        "pass": not errors,
        "unit_count": len(units),
        "speaker_count": len(registry_keys),
        "validation_coverage_exactly_once": not missing_or_repeated,
        "errors": errors,
    }
