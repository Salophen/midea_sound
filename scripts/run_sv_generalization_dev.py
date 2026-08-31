#!/usr/bin/env python3
"""Develop robust enrollment and cohort-tail SV scores without new models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv import calibrate_dual_threshold_ucb, conditioned_dual_threshold_metrics
from xh202615.himia_sv_full import extract_embeddings_sharded, gate_decision, load_embedding_shards, shard_inventory
from xh202615.sv_cross_domain import binary_metrics
from xh202615.sv_score_normalization import (
    cohort_normalized_scores,
    normalized_centroid,
    select_session_diverse,
    session_balanced_centroid,
    trimmed_consistency_centroid,
    utterance_session,
)


SCHEMA_VERSION = "sv_generalization_dev_v1"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _metrics(rows: list[dict[str, object]], score_name: str, low: float, high: float) -> dict[str, float]:
    scores = [float(row[score_name]) for row in rows]
    labels = [int(row["label_value"]) for row in rows]
    result = dict(conditioned_dual_threshold_metrics(scores, labels, [low] * len(rows), [high] * len(rows)))
    binary = binary_metrics(scores, labels, 0.5 * (low + high))
    result.update({f"binary_{name}": value for name, value in binary.items() if name not in {"count", "threshold"}})
    return result


def _evaluate_candidate(
    rows: list[dict[str, object]],
    *,
    score_name: str,
    conditions: tuple[str, ...],
    config: dict[str, object],
) -> dict[str, object]:
    train = [row for row in rows if row["split"] == config["calibration_split"]]
    validation = [row for row in rows if row["split"] == config["selection_split"]]
    calibration = dict(calibrate_dual_threshold_ucb(
        [float(row[score_name]) for row in train],
        [int(row["label_value"]) for row in train],
        max_confident_error=float(config["max_confident_error"]),
        confidence=float(config["confidence"]),
    ))
    low = float(calibration["low_reject_threshold"])
    high = float(calibration["high_accept_threshold"])
    by_condition = {
        condition: _metrics(
            [row for row in validation if row["condition"] == condition], score_name, low, high
        )
        for condition in conditions
    }
    all_pass = all(
        values["confident_false_accept_rate"] <= float(config["max_confident_error"])
        and values["confident_false_reject_rate"] <= float(config["max_confident_error"])
        and values["decided_coverage"] >= float(config["minimum_decided_coverage"])
        for values in by_condition.values()
    )
    worst = max(
        by_condition,
        key=lambda condition: (
            max(by_condition[condition]["confident_false_accept_rate"], by_condition[condition]["confident_false_reject_rate"]),
            max(0.0, float(config["minimum_decided_coverage"]) - by_condition[condition]["decided_coverage"]),
            condition,
        ),
    )
    return {
        "score_name": score_name,
        "calibration": calibration,
        "validation": {
            "combined": _metrics(validation, score_name, low, high),
            "by_condition": by_condition,
            "worst_condition": worst,
            "all_condition_gates_pass": all_pass,
        },
    }


def _selection_key(candidate: dict[str, object], minimum_coverage: float) -> tuple[object, ...]:
    validation = candidate["validation"]
    condition_metrics = validation["by_condition"]
    worst_error = max(
        max(value["confident_false_accept_rate"], value["confident_false_reject_rate"])
        for value in condition_metrics.values()
    )
    minimum_condition_coverage = min(value["decided_coverage"] for value in condition_metrics.values())
    coverage_deficit = max(0.0, minimum_coverage - minimum_condition_coverage)
    return (
        bool(validation["all_condition_gates_pass"]),
        -worst_error,
        -coverage_deficit,
        minimum_condition_coverage,
        validation["combined"]["decided_coverage"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/sv_generalization_dev_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected generalization development schema")
    expected_policy = {
        "development_only": True,
        "public_test_not_used_for_selection": True,
        "fresh_holdout_used": False,
        "speaker_encoder_frozen": True,
        "adaptive_snorm_repeated": False,
        "datasetA_used": False,
    }
    if config.get("policy") != expected_policy:
        raise ValueError("development policy boundary changed")
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    conditions = tuple(config["conditions"])

    magic = _rows(REPO_ROOT / config["magicdata_manifest"])
    pairs = _rows(REPO_ROOT / config["base_pairs_manifest"])
    domain = _rows(REPO_ROOT / config["domain_manifest"])
    all_test_ids = {row["test_utterance_id"] for row in pairs}
    frozen_paths: dict[str, list[str]] = {}
    frozen_ids: dict[str, list[str]] = {}
    for row in pairs:
        owner = row["owner_speaker_id"]
        frozen_paths.setdefault(owner, row["enrollment_paths"].split("|"))
        frozen_ids.setdefault(owner, row["enrollment_utterance_ids"].split("|"))
    eligible: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in magic:
        if (
            row["header_valid"].lower() == "true"
            and row["command_like_candidate"].lower() == "true"
            and row["utterance_id"] not in all_test_ids
        ):
            eligible[row["speaker_id"]].append(row)
    speakers = sorted(frozen_paths)
    selections: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(dict)
    enrollment_manifest: list[dict[str, object]] = []
    for speaker in speakers:
        by_id = {row["utterance_id"]: row for row in magic if row["speaker_id"] == speaker}
        frozen = [by_id[value] for value in frozen_ids[speaker]]
        diverse5 = list(select_session_diverse(
            eligible[speaker], count=5, salt=f"{config['selection_salt']}:{speaker}:5"
        ))
        diverse10 = list(select_session_diverse(
            eligible[speaker], count=int(config["enrollment_count"]),
            salt=f"{config['selection_salt']}:{speaker}:10",
        ))
        selections[speaker] = {"frozen5": frozen, "diverse5": diverse5, "diverse10": diverse10}
        for scheme, rows in selections[speaker].items():
            for rank, row in enumerate(rows):
                enrollment_manifest.append({
                    "speaker_id": speaker,
                    "experiment_split": row["experiment_split"],
                    "scheme": scheme,
                    "rank": rank,
                    "utterance_id": row["utterance_id"],
                    "session_date": utterance_session(row["utterance_id"]),
                    "path": row["path"],
                    "excluded_from_all_test_utterances": row["utterance_id"] not in all_test_ids,
                })
    enrollment_path = output_dir / "enrollment_manifest.csv"
    _write_csv(enrollment_path, enrollment_manifest)

    embeddings = dict(load_embedding_shards(REPO_ROOT / config["source_embedding_shards"]))
    selected_audio = sorted({
        (REPO_ROOT / row["path"]).resolve(strict=True)
        for speaker_values in selections.values() for rows in speaker_values.values() for row in rows
    })
    missing = [path for path in selected_audio if str(path) not in embeddings]
    if missing:
        embeddings.update(extract_embeddings_sharded(
            tuple(missing), model_name=config["model_name"],
            shard_dir=output_dir / "enrollment_embedding_shards",
            shard_size=256, workers=4, device=config["device"],
        ))

    centroids: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for speaker in speakers:
        for scheme in ("frozen5", "diverse5", "diverse10"):
            rows = selections[speaker][scheme]
            matrix = np.stack([embeddings[str((REPO_ROOT / row["path"]).resolve())] for row in rows])
            centroids[f"{scheme}_mean"][speaker] = normalized_centroid(matrix)
            if scheme == "diverse10":
                centroids["diverse10_trimmed"][speaker] = trimmed_consistency_centroid(matrix)
                centroids["diverse10_session_balanced"][speaker] = session_balanced_centroid(
                    matrix, [utterance_session(row["utterance_id"]) for row in rows]
                )

    test_embeddings = {
        row["conditioned_test_path"]: embeddings[str((REPO_ROOT / row["conditioned_test_path"]).resolve())]
        for row in domain
    }
    scored_rows: list[dict[str, object]] = []
    for row in domain:
        values: dict[str, object] = {
            **row,
            "label_value": 1 if row["label"] == "target" else 0,
        }
        test_embedding = test_embeddings[row["conditioned_test_path"]]
        for candidate in config["enrollment_candidates"]:
            values[candidate] = float(np.dot(centroids[candidate][row["owner_speaker_id"]], test_embedding))
        scored_rows.append(values)

    enrollment_results = {
        candidate: _evaluate_candidate(
            scored_rows, score_name=candidate, conditions=conditions, config=config
        )
        for candidate in config["enrollment_candidates"]
    }
    selected_enrollment = max(
        enrollment_results,
        key=lambda name: _selection_key(enrollment_results[name], float(config["minimum_decided_coverage"])),
    )

    train_speakers = sorted(
        speaker for speaker in speakers
        if next(row for row in magic if row["speaker_id"] == speaker)["experiment_split"] == config["calibration_split"]
    )
    train_cohort = np.stack([centroids[selected_enrollment][speaker] for speaker in train_speakers])
    train_position = {speaker: index for index, speaker in enumerate(train_speakers)}
    for row in scored_rows:
        cohort = train_cohort
        if row["split"] == config["calibration_split"]:
            excluded = {
                train_position[value]
                for value in (row["owner_speaker_id"], row["test_speaker_id"])
                if value in train_position
            }
            cohort = np.delete(train_cohort, sorted(excluded), axis=0)
        normalized = cohort_normalized_scores(
            float(row[selected_enrollment]),
            test_embeddings[row["conditioned_test_path"]],
            cohort,
            top_k=3,
        )
        row.update(normalized)
    normalization_results = {
        candidate: _evaluate_candidate(
            scored_rows, score_name=candidate, conditions=conditions, config=config
        )
        for candidate in config["normalization_candidates"]
    }
    selected_normalization = max(
        normalization_results,
        key=lambda name: _selection_key(normalization_results[name], float(config["minimum_decided_coverage"])),
    )
    selected_result = normalization_results[selected_normalization]

    selection = {
        "schema_version": "sv_generalization_selection_v1",
        "selection_data": config["selection_split"],
        "public_test_labels_used": False,
        "adaptive_snorm_repeated": False,
        "enrollment_candidates": enrollment_results,
        "selected_enrollment": selected_enrollment,
        "normalization_candidates": normalization_results,
        "selected_normalization": selected_normalization,
        "selection_status": (
            "SELECTED_WITHIN_GATES"
            if selected_result["validation"]["all_condition_gates_pass"]
            else "FALLBACK_NO_CANDIDATE_MET_SIX_CONDITION_GATES"
        ),
    }
    selection_path = output_dir / "selection_summary.json"
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    locked = {
        "schema_version": "sv_generalization_locked_candidate_v1",
        "enrollment": selected_enrollment,
        "score": selected_normalization,
        "calibration": selected_result["calibration"],
        "selection_summary_sha256": sha256_file(selection_path),
        "enrollment_manifest_sha256": sha256_file(enrollment_path),
        "fresh_holdout_validated": False,
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    locked_path = output_dir / "locked_candidate.json"
    locked_path.write_text(json.dumps(locked, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    # The candidate is locked above before labels from the consumed audit split
    # are evaluated. This audit can reject a candidate but cannot select one.
    audit = [row for row in scored_rows if row["split"] == config["audit_split"]]
    low = float(locked["calibration"]["low_reject_threshold"])
    high = float(locked["calibration"]["high_accept_threshold"])
    audit_by_condition = {
        condition: _metrics(
            [row for row in audit if row["condition"] == condition], selected_normalization, low, high
        )
        for condition in conditions
    }
    audit_all_pass = all(
        values["confident_false_accept_rate"] <= float(config["max_confident_error"])
        and values["confident_false_reject_rate"] <= float(config["max_confident_error"])
        and values["decided_coverage"] >= float(config["minimum_decided_coverage"])
        for values in audit_by_condition.values()
    )
    audit_rows = []
    for row in audit:
        score = float(row[selected_normalization])
        audit_rows.append({
            "row_id": row["row_id"], "condition": row["condition"],
            "owner_speaker_id": row["owner_speaker_id"], "test_speaker_id": row["test_speaker_id"],
            "label": row["label"], "enrollment_candidate": selected_enrollment,
            "score_name": selected_normalization, "score": score,
            "cohort_max": row["cohort_max"], "cohort_top3_mean": row["cohort_top3_mean"],
            "low_threshold": low, "high_threshold": high,
            "decision": gate_decision(score, low=low, high=high),
        })
    audit_path = output_dir / "audit_scores.csv"
    _write_csv(audit_path, audit_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "DEVELOPMENT_CANDIDATE_LOCKED_NOT_PROMOTED",
        "selection_status": selection["selection_status"],
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
        "policy": config["policy"],
        "prior_adaptive_snorm_result": "NOT_REPEATED_PRIOR_VALIDATION_CFAR_14.17_TO_16.39_PERCENT",
        "counts": {
            "speakers": len(speakers),
            "new_enrollment_embeddings": len(missing),
            "enrollment_manifest_rows": len(enrollment_manifest),
            "audit_rows": len(audit_rows),
            "session_diverse10_multisession_speakers": sum(
                len({utterance_session(row["utterance_id"]) for row in selections[speaker]["diverse10"]}) > 1
                for speaker in speakers
            ),
        },
        "locked_candidate": locked,
        "validation": selected_result["validation"],
        "development_audit": {
            "combined": _metrics(audit, selected_normalization, low, high),
            "by_condition": audit_by_condition,
            "all_condition_gates_pass": audit_all_pass,
        },
        "artifacts": {
            "enrollment_manifest.csv": {"sha256": sha256_file(enrollment_path)},
            "selection_summary.json": {"sha256": sha256_file(selection_path)},
            "locked_candidate.json": {"sha256": sha256_file(locked_path)},
            "audit_scores.csv": {"sha256": sha256_file(audit_path)},
            "enrollment_embedding_shards": shard_inventory(output_dir / "enrollment_embedding_shards"),
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "summary": str(summary_path),
        "selected_enrollment": selected_enrollment,
        "selected_normalization": selected_normalization,
        "selection_status": selection["selection_status"],
        "validation": selected_result["validation"],
        "development_audit": summary["development_audit"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
