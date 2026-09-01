"""Leakage-safe helpers for lightweight, source-group-aware SV development."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from .himia_sv import calibrate_dual_threshold_ucb, conditioned_dual_threshold_metrics


def stable_fold(value: str, *, fold_count: int, salt: str) -> int:
    if fold_count < 2:
        raise ValueError("fold_count must be at least two")
    digest = hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % fold_count


def speaker_fold_map(
    speakers: Sequence[str], *, fold_count: int, salt: str
) -> dict[str, int]:
    unique = sorted(set(str(value) for value in speakers))
    if len(unique) < fold_count:
        raise ValueError("speaker count must be at least fold_count")
    ordered = sorted(
        unique,
        key=lambda value: (
            stable_fold(value, fold_count=2**16, salt=salt),
            value,
        ),
    )
    return {speaker: index % fold_count for index, speaker in enumerate(ordered)}


def assert_development_boundary(
    rows: Sequence[Mapping[str, object]],
    *,
    allowed_split: str,
    forbidden_fragments: Sequence[str],
) -> None:
    if not rows:
        raise ValueError("development rows are required")
    forbidden = tuple(value.lower() for value in forbidden_fragments)
    for row in rows:
        if str(row.get("split", "")) != allowed_split:
            raise ValueError(f"unexpected development split: {row.get('split')!r}")
        flattened = "\n".join(str(value).lower() for value in row.values())
        hit = next((value for value in forbidden if value in flattened), None)
        if hit is not None:
            raise ValueError(f"forbidden holdout/data source reached development: {hit}")


def source_group_key(row: Mapping[str, object]) -> tuple[str, str, str]:
    return (
        str(row["owner_speaker_id"]),
        str(row.get("test_utterance_id") or row.get("source_group_id")),
        str(row["label"]),
    )


def validate_source_groups(
    rows: Sequence[Mapping[str, object]], *, expected_conditions: Sequence[str]
) -> int:
    expected = set(expected_conditions)
    groups: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        groups[source_group_key(row)].append(row)
    for key, values in groups.items():
        conditions = [str(row["condition"]) for row in values]
        if len(conditions) != len(set(conditions)) or set(conditions) != expected:
            raise ValueError(f"source group does not contain the frozen condition set: {key}")
        if len({str(row["owner_speaker_id"]) for row in values}) != 1:
            raise ValueError(f"source group crosses owners: {key}")
    return len(groups)


def fit_threshold_policy(
    rows: Sequence[Mapping[str, object]],
    *,
    score_field: str,
    policy: str,
    max_confident_error: float,
    confidence: float,
) -> dict[str, object]:
    if policy not in {"global", "snr2", "short_snr4"}:
        raise ValueError(f"unsupported threshold policy: {policy}")
    cut = (
        float(np.median([float(row["snr_proxy_db"]) for row in rows]))
        if policy in {"snr2", "short_snr4"}
        else None
    )

    def quality_bin(row: Mapping[str, object]) -> str:
        if policy == "global":
            return "global"
        snr = "low_snr" if float(row["snr_proxy_db"]) < float(cut) else "high_snr"
        if policy == "snr2":
            return snr
        duration = "short" if float(row["speech_duration"]) < 1.5 else "long"
        return f"{duration}:{snr}"

    bins = sorted({quality_bin(row) for row in rows})
    thresholds = {}
    for name in bins:
        selected = [row for row in rows if quality_bin(row) == name]
        if {int(row["label_value"]) for row in selected} != {0, 1}:
            raise ValueError(f"threshold bin lacks one class: {name}")
        thresholds[name] = dict(calibrate_dual_threshold_ucb(
            [float(row[score_field]) for row in selected],
            [int(row["label_value"]) for row in selected],
            max_confident_error=max_confident_error,
            confidence=confidence,
        ))
    return {
        "policy": policy,
        "snr_proxy_median_cut": cut,
        "short_duration_cut_seconds": 1.5 if policy == "short_snr4" else None,
        "thresholds": thresholds,
    }


def thresholds_for_row(
    model: Mapping[str, object], row: Mapping[str, object]
) -> tuple[float, float]:
    cut = model.get("snr_proxy_median_cut")
    policy = str(model["policy"])
    if policy == "global":
        name = "global"
    else:
        snr = "low_snr" if float(row["snr_proxy_db"]) < float(cut) else "high_snr"
        if policy == "snr2":
            name = snr
        else:
            duration = (
                "short"
                if float(row["speech_duration"]) < float(model["short_duration_cut_seconds"])
                else "long"
            )
            name = f"{duration}:{snr}"
    values = model["thresholds"][name]
    return float(values["low_reject_threshold"]), float(values["high_accept_threshold"])


def dual_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
    return dict(conditioned_dual_threshold_metrics(
        [float(row["score"]) for row in rows],
        [int(row["label_value"]) for row in rows],
        [float(row["low_threshold"]) for row in rows],
        [float(row["high_threshold"]) for row in rows],
    ))


def source_group_error_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, float | int]:
    groups: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        groups[source_group_key(row)].append(row)
    targets = [values for key, values in groups.items() if key[2] == "target"]
    nontargets = [values for key, values in groups.items() if key[2] != "target"]

    def accepted(row: Mapping[str, object]) -> bool:
        return float(row["score"]) >= float(row["high_threshold"])

    def rejected(row: Mapping[str, object]) -> bool:
        return float(row["score"]) <= float(row["low_threshold"])

    return {
        "target_source_groups": len(targets),
        "nontarget_source_groups": len(nontargets),
        "any_condition_confident_false_accept_rate": (
            sum(any(accepted(row) for row in values) for values in nontargets) / len(nontargets)
            if nontargets else None
        ),
        "any_condition_confident_false_reject_rate": (
            sum(any(rejected(row) for row in values) for values in targets) / len(targets)
            if targets else None
        ),
        "all_conditions_decided_rate": (
            sum(
                all(accepted(row) or rejected(row) for row in values)
                for values in targets + nontargets
            )
            / len(groups)
        ),
    }


def promotion_subgroup_audit(
    rows: Sequence[Mapping[str, object]],
    *,
    subgroup_field: str,
    minimum_target_source_groups: int = 1,
    minimum_nontarget_source_groups: int = 1,
) -> dict[str, object]:
    """Check that every promoted subgroup can define both confident error rates."""
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[subgroup_field])].append(row)
    details = {}
    for name, values in sorted(grouped.items()):
        target = {
            (str(row.get("owner_id", row.get("owner_speaker_id", ""))), str(row["source_group_id"]))
            for row in values if str(row["label"]) == "target"
        }
        nontarget = {
            (str(row.get("owner_id", row.get("owner_speaker_id", ""))), str(row["source_group_id"]))
            for row in values if str(row["label"]) != "target"
        }
        issues = []
        if len(target) < minimum_target_source_groups:
            issues.append("INSUFFICIENT_TARGET_SOURCE_GROUPS")
        if len(nontarget) < minimum_nontarget_source_groups:
            issues.append("INSUFFICIENT_NONTARGET_SOURCE_GROUPS")
        details[name] = {
            "target_source_groups": len(target),
            "nontarget_source_groups": len(nontarget),
            "promotion_metrics_defined": not issues,
            "issues": issues,
        }
    return {
        "subgroup_field": subgroup_field,
        "pass": all(value["promotion_metrics_defined"] for value in details.values()),
        "subgroups": details,
    }


def balanced_training_weights(
    rows: Sequence[Mapping[str, object]],
) -> tuple[dict[str, float], ...]:
    """Balance dataset, speaker, source group, class and acoustic views.

    Each dataset receives total weight 1 / number_of_datasets. Within a dataset,
    every test speaker receives equal mass; within a speaker, every original
    source group receives equal mass. Target and nontarget classes split each
    source group's mass equally, and correlated/augmented views split their class
    mass rather than multiplying it.
    """
    if not rows:
        raise ValueError("training rows are required")
    datasets = sorted({str(row["dataset"]) for row in rows})
    speakers_by_dataset: dict[str, set[str]] = defaultdict(set)
    groups_by_speaker: dict[tuple[str, str], set[str]] = defaultdict(set)
    views_by_group: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    class_rows_by_view: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    labels_by_view: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        dataset = str(row["dataset"])
        speaker = str(row["test_speaker_id"])
        group = str(row["source_group_id"])
        view = str(row["view_id"])
        label = str(row["label"])
        speakers_by_dataset[dataset].add(speaker)
        groups_by_speaker[(dataset, speaker)].add(group)
        views_by_group[(dataset, speaker, group)].add(view)
        class_rows_by_view[(dataset, speaker, group, view, label)] += 1
        labels_by_view[(dataset, speaker, group, view)].add(label)
    unexpected_labels = {
        label for labels in labels_by_view.values() for label in labels
        if label not in {"target", "nontarget"}
    }
    if unexpected_labels:
        raise ValueError(f"unexpected training labels: {sorted(unexpected_labels)}")
    incomplete = [key for key, labels in labels_by_view.items() if labels != {"target", "nontarget"}]
    if incomplete:
        raise ValueError(f"training view lacks target/nontarget pair: {incomplete[0]}")
    weights = []
    for row in rows:
        dataset = str(row["dataset"])
        speaker = str(row["test_speaker_id"])
        group = str(row["source_group_id"])
        view = str(row["view_id"])
        label = str(row["label"])
        value = (
            1.0 / len(datasets)
            / len(speakers_by_dataset[dataset])
            / len(groups_by_speaker[(dataset, speaker)])
            / 2.0
            / len(views_by_group[(dataset, speaker, group)])
            / class_rows_by_view[(dataset, speaker, group, view, label)]
        )
        weights.append({
            "sample_weight": value,
            "dataset_weight": 1.0 / len(datasets),
            "speaker_weight_within_dataset": 1.0 / len(speakers_by_dataset[dataset]),
            "source_group_weight_within_speaker": 1.0 / len(
                groups_by_speaker[(dataset, speaker)]
            ),
            "class_weight_within_source": 0.5,
            "view_weight_within_source": 1.0 / len(
                views_by_group[(dataset, speaker, group)]
            ),
            "owner_weight_within_view_class": 1.0 / class_rows_by_view[
                (dataset, speaker, group, view, label)
            ],
        })
    return tuple(weights)
