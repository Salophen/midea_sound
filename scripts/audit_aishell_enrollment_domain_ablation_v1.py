#!/usr/bin/env python3
"""Compare near/far enrollment centroids on locked AISHELL sessions."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BASE = ROOT / "output/sv_new_dev_v1/features/new_frozen_embeddings_v1"
FAR = ROOT / "output/sv_new_dev_v1/features/aishell_far_enrollment_ablation_v1"
DATA = ROOT / "data/manifests/sv_new_dev_v1"
OUT = ROOT / "output/sv_new_dev_v1/aishell_enrollment_domain_ablation_v1"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def normalized(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    return array / max(float(np.linalg.norm(array)), 1e-8)


def metrics(rows: list[dict[str, object]], field: str) -> dict[str, float]:
    labels = np.asarray([int(row["label_value"]) for row in rows])
    scores = np.asarray([float(row[field]) for row in rows])
    weights = np.asarray([float(row["trial_weight"]) for row in rows])
    fpr, tpr, thresholds = roc_curve(labels, scores, sample_weight=weights)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    return {
        "roc_auc": float(roc_auc_score(labels, scores, sample_weight=weights)),
        "eer_descriptive": float((fpr[index] + fnr[index]) / 2.0),
        "eer_threshold_descriptive_not_locked": float(thresholds[index]),
        "target_median": float(np.median(scores[labels == 1])),
        "nontarget_median": float(np.median(scores[labels == 0])),
        "median_separation": float(
            np.median(scores[labels == 1]) - np.median(scores[labels == 0])
        ),
    }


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


def main() -> int:
    base_summary = json.loads((BASE / "summary.json").read_text())
    far_summary = json.loads((FAR / "summary.json").read_text())
    if (
        base_summary["status"] != "FROZEN_FEATURE_EXTRACTION_COMPLETE"
        or far_summary["status"] != "FROZEN_ABLATION_FEATURE_EXTRACTION_COMPLETE"
    ):
        raise ValueError("embedding extraction is incomplete")
    base_embeddings = {}
    for path in sorted((BASE / "shards").glob("embeddings-*.npz")):
        payload = np.load(path, allow_pickle=False)
        base_embeddings.update({
            key: np.asarray(value, dtype=np.float64)
            for key, value in zip(
                payload["sample_ids"].astype(str), payload["embeddings"], strict=True
            )
        })
    base_index = read_csv(BASE / "embedding_index.csv")
    near_rows = [
        row for row in base_index
        if row["dataset"] == "aishell5_dev" and row["role"] == "enrollment"
    ]
    test_rows = [
        row for row in base_index
        if row["dataset"] == "aishell5_dev" and row["role"] == "test"
        and row["channel"] in {"01", "02", "03", "04"}
    ]
    far_protocol = read_csv(DATA / "aishell5_far_enrollment_ablation.csv")
    far_payload = np.load(FAR / "embeddings.npz", allow_pickle=False)
    far_embeddings = {
        key: np.asarray(value, dtype=np.float64)
        for key, value in zip(
            far_payload["sample_ids"].astype(str), far_payload["embeddings"], strict=True
        )
    }

    near_by_speaker_session: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for row in near_rows:
        near_by_speaker_session[(row["speaker_id"], row["session_id"])].append(
            base_embeddings[row["protocol_sample_id"]]
        )
    far_by_speaker_session_group: dict[
        tuple[str, str, str], list[np.ndarray]
    ] = defaultdict(list)
    for row in far_protocol:
        far_by_speaker_session_group[(
            row["speaker_id"], row["session_id"], row["view_group_id"]
        )].append(far_embeddings[row["protocol_sample_id"]])

    speakers = sorted({row["speaker_id"] for row in near_rows})
    centroids: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    enrollment_stats = []
    for speaker in speakers:
        near_sessions = {
            session: values for (owner, session), values in near_by_speaker_session.items()
            if owner == speaker
        }
        near_session_centroids = [
            normalized(np.mean(values, axis=0)) for _, values in sorted(near_sessions.items())
        ]
        near_centroid = normalized(np.mean(near_session_centroids, axis=0))
        far_session_groups: dict[str, list[np.ndarray]] = defaultdict(list)
        for (owner, session, _), values in far_by_speaker_session_group.items():
            if owner == speaker:
                far_session_groups[session].append(normalized(np.mean(values, axis=0)))
        far_session_centroids = [
            normalized(np.mean(values, axis=0))
            for _, values in sorted(far_session_groups.items())
        ]
        far_centroid = normalized(np.mean(far_session_centroids, axis=0))
        centroids["near_session_balanced"][speaker] = near_centroid
        centroids["far_mic01_04_session_balanced"][speaker] = far_centroid
        centroids["near_far_equal_fusion"][speaker] = normalized(near_centroid + far_centroid)
        enrollment_stats.append({
            "speaker_id": speaker, "near_sessions": len(near_session_centroids),
            "near_groups": sum(len(values) for values in near_sessions.values()),
            "far_sessions": len(far_session_centroids),
            "far_groups": sum(len(values) for values in far_session_groups.values()),
            "near_far_centroid_similarity": float(near_centroid @ far_centroid),
        })

    raw_rows = []
    for row in test_rows:
        vector = base_embeddings[row["protocol_sample_id"]]
        for variant, owner_centroids in centroids.items():
            for owner in speakers:
                label = int(owner == row["speaker_id"])
                raw_rows.append({
                    "variant": variant, "protocol_sample_id": row["protocol_sample_id"],
                    "view_group_id": row["view_group_id"], "session_id": row["session_id"],
                    "channel": row["channel"], "condition": row["condition"],
                    "owner_speaker_id": owner, "test_speaker_id": row["speaker_id"],
                    "label_value": label, "score": float(owner_centroids[owner] @ vector),
                    "trial_weight": (
                        float(row["sample_weight"]) if label
                        else float(row["sample_weight"]) / (len(speakers) - 1)
                    ),
                })

    group_rows = []
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in raw_rows:
        grouped[(str(row["variant"]), str(row["view_group_id"]), str(row["owner_speaker_id"]))].append(row)
    for (variant, group, owner), values in sorted(grouped.items()):
        scores = np.asarray([float(row["score"]) for row in values])
        first = values[0]
        group_rows.append({
            "variant": variant, "view_group_id": group, "session_id": first["session_id"],
            "condition": first["condition"], "owner_speaker_id": owner,
            "test_speaker_id": first["test_speaker_id"], "label_value": first["label_value"],
            "score_mean": float(scores.mean()), "score_median": float(np.median(scores)),
            "score_max": float(scores.max()), "score_min": float(scores.min()),
            "trial_weight": float(sum(float(row["trial_weight"]) for row in values)),
        })

    results = {}
    rank_results = {}
    for variant in sorted(centroids):
        variant_rows = [row for row in group_rows if row["variant"] == variant]
        results[variant] = {}
        rank_results[variant] = {}
        for condition in ("all", "far_clean", "far_overlap"):
            scope = variant_rows if condition == "all" else [
                row for row in variant_rows if row["condition"] == condition
            ]
            results[variant][condition] = {
                field: metrics(scope, field)
                for field in ("score_mean", "score_median", "score_max", "score_min")
            }
            by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
            for row in scope:
                by_group[str(row["view_group_id"])].append(row)
            rank_results[variant][condition] = {}
            for field in ("score_mean", "score_median", "score_max"):
                margins = []
                for values in by_group.values():
                    target = next(row for row in values if int(row["label_value"]) == 1)
                    impostor = max(
                        (row for row in values if int(row["label_value"]) == 0),
                        key=lambda row: float(row[field]),
                    )
                    margins.append(float(target[field]) - float(impostor[field]))
                rank_results[variant][condition][field] = {
                    "group_count": len(margins),
                    "closed_set_rank_error_rate": float(np.mean(np.asarray(margins) <= 0)),
                    "margin_median": float(np.median(margins)),
                }

    summary = {
        "schema_version": "aishell_enrollment_domain_ablation_v1",
        "status": "DESCRIPTIVE_ABLATION_COMPLETE_NO_FIT_NO_THRESHOLD_TUNING",
        "test_channel_policy": "annotated_mic01_04_only",
        "test_view_group_count": len({row["view_group_id"] for row in test_rows}),
        "enrollment_stats": enrollment_stats,
        "score_metrics": results,
        "closed_set_rank_metrics": rank_results,
        "interpretation_guard": {
            "candidate_selected": False, "threshold_tuned": False,
            "resolver_trained": False, "promotion_evidence": False,
            "alimeeting_accessed": False,
        },
    }
    write_csv(OUT / "raw_scores.csv", raw_rows)
    write_csv(OUT / "group_scores.csv", group_rows)
    write_csv(OUT / "enrollment_stats.csv", enrollment_stats)
    write_json(OUT / "summary.json", summary)
    compact = {
        variant: {
            "mean_auc": values["all"]["score_mean"]["roc_auc"],
            "mean_eer": values["all"]["score_mean"]["eer_descriptive"],
            "mean_rank_error": rank_results[variant]["all"]["score_mean"][
                "closed_set_rank_error_rate"
            ],
        }
        for variant, values in results.items()
    }
    print(json.dumps({"status": summary["status"], "variants": compact}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
