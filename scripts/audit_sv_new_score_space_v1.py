#!/usr/bin/env python3
"""Audit raw frozen-encoder score space without fitting or tuning a candidate."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FEATURE_DIR = ROOT / "output/sv_new_dev_v1/features/new_frozen_embeddings_v1"
OUTPUT_DIR = ROOT / "output/sv_new_dev_v1/baseline_new_score_space_v1"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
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


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()), "p05": float(np.percentile(array, 5)),
        "p25": float(np.percentile(array, 25)), "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)), "p95": float(np.percentile(array, 95)),
        "max": float(array.max()), "mean": float(array.mean()),
        "std": float(array.std()),
    }


def score_metrics(rows: list[dict[str, object]], field: str) -> dict[str, object]:
    labels = np.asarray([int(row["label_value"]) for row in rows])
    scores = np.asarray([float(row[field]) for row in rows])
    weights = np.asarray([float(row["trial_weight"]) for row in rows])
    auc = float(roc_auc_score(labels, scores, sample_weight=weights))
    fpr, tpr, thresholds = roc_curve(labels, scores, sample_weight=weights)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    target = scores[labels == 1].tolist()
    nontarget = scores[labels == 0].tolist()
    return {
        "row_count": len(rows),
        "roc_auc": auc,
        "eer_descriptive": float((fpr[index] + fnr[index]) / 2.0),
        "eer_threshold_descriptive_not_locked": float(thresholds[index]),
        "target": quantiles(target),
        "nontarget": quantiles(nontarget),
        "median_separation": float(np.median(target) - np.median(nontarget)),
    }


def main() -> int:
    extraction = json.loads((FEATURE_DIR / "summary.json").read_text(encoding="utf-8"))
    if extraction.get("status") != "FROZEN_FEATURE_EXTRACTION_COMPLETE":
        raise ValueError("frozen feature extraction is incomplete")
    metadata = read_csv(FEATURE_DIR / "embedding_index.csv")
    embeddings: dict[str, np.ndarray] = {}
    for shard_path in sorted((FEATURE_DIR / "shards").glob("embeddings-*.npz")):
        payload = np.load(shard_path, allow_pickle=False)
        for sample_id, embedding in zip(
            payload["sample_ids"].astype(str), payload["embeddings"], strict=True
        ):
            if sample_id in embeddings:
                raise ValueError(f"duplicate embedding id: {sample_id}")
            embeddings[sample_id] = np.asarray(embedding, dtype=np.float64)
    if set(embeddings) != {row["protocol_sample_id"] for row in metadata}:
        raise ValueError("embedding/index membership mismatch")

    enrollment: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    enrollment_ids: dict[tuple[str, str], list[str]] = defaultdict(list)
    tests = []
    metadata_by_id = {row["protocol_sample_id"]: row for row in metadata}
    for row in metadata:
        key = (row["dataset"], row["speaker_id"])
        if row["role"] == "enrollment":
            enrollment[key].append(embeddings[row["protocol_sample_id"]])
            enrollment_ids[key].append(row["protocol_sample_id"])
        elif row["role"] == "test":
            tests.append(row)
    centroids = {}
    enrollment_quality = []
    for key, values in sorted(enrollment.items()):
        matrix = np.asarray(values)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
        centroid = matrix.mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
        centroids[key] = centroid
        pairwise = matrix @ matrix.T
        pair_values = pairwise[np.triu_indices(len(matrix), k=1)]
        enrollment_quality.append({
            "dataset": key[0], "speaker_id": key[1], "enrollment_count": len(matrix),
            "pairwise_mean": float(pair_values.mean()),
            "pairwise_min": float(pair_values.min()),
            "pairwise_std": float(pair_values.std()),
            "zero_vad_enrollment_count": sum(
                float(metadata_by_id[value]["vad_coverage"]) == 0.0
                for value in enrollment_ids[key]
            ),
        })

    raw_rows: list[dict[str, object]] = []
    test_owner_scores: dict[str, list[dict[str, object]]] = defaultdict(list)
    speakers_by_dataset: dict[str, list[str]] = defaultdict(list)
    for dataset, speaker in centroids:
        speakers_by_dataset[dataset].append(speaker)
    for row in tests:
        dataset = row["dataset"]
        test_speaker = row["speaker_id"]
        vector = embeddings[row["protocol_sample_id"]]
        owners = sorted(speakers_by_dataset[dataset])
        for owner in owners:
            label = int(owner == test_speaker)
            score = float(centroids[(dataset, owner)] @ vector)
            trial = {
                "dataset": dataset,
                "protocol_sample_id": row["protocol_sample_id"],
                "view_group_id": row["view_group_id"],
                "session_id": row["session_id"],
                "channel": row["channel"],
                "condition": row["condition"],
                "owner_speaker_id": owner,
                "test_speaker_id": test_speaker,
                "label": "target" if label else "nontarget",
                "label_value": label,
                "score": score,
                "vad_coverage": float(row["vad_coverage"]),
                "speech_duration": float(row["speech_duration"]),
                "snr_proxy_db": float(row["snr_proxy_db"]),
                "test_sample_weight": float(row["sample_weight"]),
                "trial_weight": (
                    float(row["sample_weight"])
                    if label else float(row["sample_weight"]) / (len(owners) - 1)
                ),
            }
            raw_rows.append(trial)
            test_owner_scores[row["protocol_sample_id"]].append(trial)

    rank_rows = []
    for sample_id, rows in sorted(test_owner_scores.items()):
        target = next(row for row in rows if row["label_value"] == 1)
        impostor = max(
            (row for row in rows if row["label_value"] == 0),
            key=lambda row: float(row["score"]),
        )
        rank_rows.append({
            "dataset": target["dataset"], "protocol_sample_id": sample_id,
            "view_group_id": target["view_group_id"], "session_id": target["session_id"],
            "channel": target["channel"], "condition": target["condition"],
            "speaker_id": target["test_speaker_id"],
            "target_score": target["score"],
            "hard_impostor_speaker_id": impostor["owner_speaker_id"],
            "hard_impostor_score": impostor["score"],
            "target_margin": float(target["score"]) - float(impostor["score"]),
            "rank_error": float(target["score"]) <= float(impostor["score"]),
            "vad_coverage": target["vad_coverage"],
            "speech_duration": target["speech_duration"],
            "snr_proxy_db": target["snr_proxy_db"],
        })

    grouped_trials: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in raw_rows:
        grouped_trials[(
            str(row["dataset"]), str(row["view_group_id"]), str(row["owner_speaker_id"])
        )].append(row)
    group_rows = []
    for (dataset, group_id, owner), values in sorted(grouped_trials.items()):
        scores = np.asarray([float(row["score"]) for row in values])
        annotated_values = [
            row for row in values
            if dataset != "aishell5_dev" or str(row["channel"]) in {"01", "02", "03", "04"}
        ]
        annotated_scores = np.asarray([float(row["score"]) for row in annotated_values])
        first = values[0]
        group_rows.append({
            "dataset": dataset, "view_group_id": group_id,
            "session_id": first["session_id"], "condition": first["condition"],
            "owner_speaker_id": owner, "test_speaker_id": first["test_speaker_id"],
            "label": first["label"], "label_value": first["label_value"],
            "channel_count": len(values), "score_mean": float(scores.mean()),
            "score_median": float(np.median(scores)), "score_min": float(scores.min()),
            "score_max": float(scores.max()), "score_std": float(scores.std()),
            "annotated_channel_count": len(annotated_values),
            "score_mean_mic01_04": float(annotated_scores.mean()),
            "score_median_mic01_04": float(np.median(annotated_scores)),
            "score_min_mic01_04": float(annotated_scores.min()),
            "score_max_mic01_04": float(annotated_scores.max()),
            "score_std_mic01_04": float(annotated_scores.std()),
            "valid_vad_channel_ratio": float(np.mean([
                float(row["vad_coverage"]) > 0.0 for row in values
            ])),
            "trial_weight": float(sum(float(row["trial_weight"]) for row in values)),
        })

    raw_scopes: dict[str, list[dict[str, object]]] = {"all": raw_rows}
    for dataset in sorted({str(row["dataset"]) for row in raw_rows}):
        raw_scopes[f"dataset={dataset}"] = [row for row in raw_rows if row["dataset"] == dataset]
    for dataset, condition in sorted({
        (str(row["dataset"]), str(row["condition"])) for row in raw_rows
    }):
        raw_scopes[f"dataset={dataset}|condition={condition}"] = [
            row for row in raw_rows
            if row["dataset"] == dataset and row["condition"] == condition
        ]
    for channel in sorted({str(row["channel"]) for row in raw_rows if row["dataset"] == "aishell5_dev"}):
        raw_scopes[f"dataset=aishell5_dev|channel={channel}"] = [
            row for row in raw_rows
            if row["dataset"] == "aishell5_dev" and row["channel"] == channel
        ]

    group_scopes = {
        "aishell5_all": [row for row in group_rows if row["dataset"] == "aishell5_dev"],
        "aishell5_far_clean": [
            row for row in group_rows
            if row["dataset"] == "aishell5_dev" and row["condition"] == "far_clean"
        ],
        "aishell5_far_overlap": [
            row for row in group_rows
            if row["dataset"] == "aishell5_dev" and row["condition"] == "far_overlap"
        ],
    }
    group_rank_audit = {}
    for aggregation in (
        "score_mean", "score_median", "score_max",
        "score_mean_mic01_04", "score_median_mic01_04", "score_max_mic01_04",
    ):
        by_test_group: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in group_scopes["aishell5_all"]:
            by_test_group[str(row["view_group_id"])].append(row)
        margins = []
        for values in by_test_group.values():
            target = next(row for row in values if int(row["label_value"]) == 1)
            impostor = max(
                (row for row in values if int(row["label_value"]) == 0),
                key=lambda row: float(row[aggregation]),
            )
            margins.append(float(target[aggregation]) - float(impostor[aggregation]))
        group_rank_audit[aggregation] = {
            "view_group_count": len(margins),
            "closed_set_rank_error_rate": float(np.mean(np.asarray(margins) <= 0.0)),
            "target_margin": quantiles(margins),
        }
    rank_summary = {}
    for dataset in sorted({str(row["dataset"]) for row in rank_rows}):
        values = [row for row in rank_rows if row["dataset"] == dataset]
        rank_summary[dataset] = {
            "test_view_count": len(values),
            "closed_set_rank_error_rate": float(np.mean([row["rank_error"] for row in values])),
            "target_margin": quantiles([float(row["target_margin"]) for row in values]),
        }
    summary = {
        "schema_version": "sv_new_raw_score_space_audit_v1",
        "status": "RAW_SCORE_SPACE_AUDIT_COMPLETE_NO_FIT_NO_THRESHOLD_TUNING",
        "raw_trial_count": len(raw_rows),
        "group_trial_count": len(group_rows),
        "raw_score_metrics": {
            key: score_metrics(values, "score") for key, values in raw_scopes.items()
        },
        "aishell_group_aggregation_metrics": {
            scope: {
                field: score_metrics(values, field)
                for field in (
                    "score_mean", "score_median", "score_min", "score_max",
                    "score_mean_mic01_04", "score_median_mic01_04",
                    "score_min_mic01_04", "score_max_mic01_04",
                )
            }
            for scope, values in group_scopes.items()
        },
        "aishell_group_closed_set_rank_audit": group_rank_audit,
        "closed_set_rank_audit": rank_summary,
        "enrollment_quality": {
            "rows": enrollment_quality,
            "zero_vad_enrollment_total": sum(
                int(row["zero_vad_enrollment_count"]) for row in enrollment_quality
            ),
        },
        "interpretation_guard": {
            "eer_threshold_is_descriptive_only": True,
            "candidate_selected": False,
            "threshold_tuned": False,
            "resolver_trained": False,
            "promotion_evidence": False,
            "alimeeting_accessed": False,
        },
    }
    write_csv(OUTPUT_DIR / "raw_scores.csv", raw_rows)
    write_csv(OUTPUT_DIR / "synchronized_group_scores.csv", group_rows)
    write_csv(OUTPUT_DIR / "hard_impostor_rank_audit.csv", rank_rows)
    write_csv(OUTPUT_DIR / "enrollment_quality.csv", enrollment_quality)
    write_json(OUTPUT_DIR / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "raw_trials": len(raw_rows), "group_trials": len(group_rows),
        "rank": rank_summary,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
