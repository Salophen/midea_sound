#!/usr/bin/env python3
"""Develop a cross-corpus gate on consumed MAGICDATA train/validation splits."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_metadata_free import (
    adaptive_snorm_scores,
    apply_metadata_free_gate,
    audio_quality_features,
    fit_metadata_free_gate,
)
from xh202615.himia_sv import conditioned_dual_threshold_metrics
from xh202615.himia_sv_full import gate_decision, load_embedding_shards

SCHEMA_VERSION = "magicdata_sv_domain_adapt_v1"
CANDIDATES = (
    ("raw_global", "raw", False),
    ("raw_quality", "raw", True),
    ("snorm_global", "snorm", False),
    ("snorm_quality", "snorm", True),
)


def _metrics(rows, score_type, low, high):
    return dict(
        conditioned_dual_threshold_metrics(
            [row[score_type] for row in rows],
            [row["label_value"] for row in rows],
            low,
            high,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/magicdata_sv_domain_adapt_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected MAGICDATA domain adaptation schema")
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    magic_rows = list(csv.DictReader((REPO_ROOT / config["magicdata_manifest"]).open(newline="")))
    speaker_split = {row["speaker_id"]: row["experiment_split"] for row in magic_rows}
    base_pairs = list(csv.DictReader((REPO_ROOT / config["base_pairs_manifest"]).open(newline="")))
    targets = defaultdict(list)
    enrollments = {}
    for row in base_pairs:
        enrollments[row["owner_speaker_id"]] = row["enrollment_paths"]
        if row["label"] == "target":
            targets[row["owner_speaker_id"]].append(row)
    for rows in targets.values():
        rows.sort(key=lambda row: row["test_utterance_id"])
    condition_templates = {}
    with (REPO_ROOT / config["base_conditions_manifest"]).open(newline="") as handle:
        for row in csv.DictReader(handle):
            condition_templates[(row["test_utterance_id"], row["condition"])] = row
    conditions = sorted({key[1] for key in condition_templates})
    domain_rows = []
    for split in sorted(set(speaker_split.values())):
        speakers = sorted(speaker for speaker in targets if speaker_split[speaker] == split)
        for owner_index, owner in enumerate(speakers):
            other = [speaker for speaker in speakers if speaker != owner]
            for label, test_rows in (
                ("target", targets[owner]),
                ("nontarget", [targets[other[index % len(other)]][index % len(targets[other[index % len(other)]])] for index in range(len(targets[owner]))]),
            ):
                for index, test in enumerate(test_rows):
                    for condition in conditions:
                        template = condition_templates[(test["test_utterance_id"], condition)]
                        domain_rows.append(
                            {
                                "row_id": f"domain:{split}:{owner}:{label}:{index:03d}:{condition}",
                                "split": split,
                                "owner_speaker_id": owner,
                                "test_speaker_id": test["test_speaker_id"],
                                "label": label,
                                "enrollment_paths": enrollments[owner],
                                "test_utterance_id": test["test_utterance_id"],
                                "condition": condition,
                                "conditioned_test_path": template["conditioned_test_path"],
                            }
                        )
    domain_manifest = (REPO_ROOT / config["domain_conditions_manifest"]).resolve()
    temp_manifest = domain_manifest.with_suffix(".tmp.csv")
    with temp_manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(domain_rows[0]))
        writer.writeheader(); writer.writerows(domain_rows)
    temp_manifest.replace(domain_manifest)

    embeddings = load_embedding_shards((REPO_ROOT / config["source_embedding_shards"]).resolve(strict=True))
    all_speakers = sorted(targets)
    centroids = {}
    for speaker in all_speakers:
        matrix = np.stack([embeddings[str((REPO_ROOT / path).resolve())] for path in enrollments[speaker].split("|")])
        centroid = matrix.mean(axis=0)
        centroids[speaker] = centroid / np.linalg.norm(centroid)
    train_speakers = sorted(speaker for speaker in all_speakers if speaker_split[speaker] == config["calibration_split"])
    cohort = np.stack([centroids[speaker] for speaker in train_speakers])
    cohort_position = {speaker: index for index, speaker in enumerate(train_speakers)}
    test_paths = sorted({str((REPO_ROOT / row["conditioned_test_path"]).resolve()) for row in domain_rows})
    with ThreadPoolExecutor(max_workers=8) as executor:
        quality_list = list(executor.map(audio_quality_features, map(Path, test_paths)))
    quality = dict(zip(test_paths, quality_list, strict=True))
    enriched = []
    for row in domain_rows:
        test_path = str((REPO_ROOT / row["conditioned_test_path"]).resolve())
        test_embedding = embeddings[test_path]
        raw = float(np.dot(centroids[row["owner_speaker_id"]], test_embedding))
        enroll_cohort = np.asarray([np.dot(centroids[row["owner_speaker_id"]], value) for value in cohort])
        test_cohort = np.asarray([np.dot(test_embedding, value) for value in cohort])
        if row["owner_speaker_id"] in cohort_position:
            enroll_cohort[cohort_position[row["owner_speaker_id"]]] = -np.inf
        if row["test_speaker_id"] in cohort_position:
            test_cohort[cohort_position[row["test_speaker_id"]]] = -np.inf
        snorm = float(
            adaptive_snorm_scores(
                np.asarray([raw]), enroll_cohort[None, :], test_cohort[None, :],
                top_k=int(config["cohort_top_k"]),
            )[0]
        )
        enriched.append(
            {
                **row,
                "raw": raw,
                "snorm": snorm,
                "label_value": 1 if row["label"] == "target" else 0,
                "quality": quality[test_path],
            }
        )
    train = [row for row in enriched if row["split"] == config["calibration_split"]]
    validation = [row for row in enriched if row["split"] == config["selection_split"]]
    audit = [row for row in enriched if row["split"] == config["audit_split"]]
    candidates = {}
    for name, score_type, quality_conditioned in CANDIDATES:
        model = dict(
            fit_metadata_free_gate(
                [row[score_type] for row in train], [row["label_value"] for row in train],
                [row["quality"] for row in train], quality_conditioned=quality_conditioned,
                max_confident_error=float(config["max_confident_error"]), confidence=float(config["confidence"]),
            )
        )
        low, high = apply_metadata_free_gate(model, [row["quality"] for row in validation])
        metrics = _metrics(validation, score_type, low, high)
        eligible = (
            metrics["confident_false_accept_rate"] <= float(config["max_confident_error"])
            and metrics["confident_false_reject_rate"] <= float(config["max_confident_error"])
            and metrics["decided_coverage"] >= float(config["minimum_decided_coverage"])
        )
        candidates[name] = {
            "score_type": score_type, "quality_conditioned": quality_conditioned,
            "eligible": eligible, "validation_metrics": metrics, "model": model,
        }
    eligible = [name for name, value in candidates.items() if value["eligible"]]
    if eligible:
        selected_name = max(eligible, key=lambda name: candidates[name]["validation_metrics"]["decided_coverage"])
        selection_status = "SELECTED_WITHIN_GATES"
    else:
        selected_name = min(
            candidates,
            key=lambda name: (
                max(candidates[name]["validation_metrics"]["confident_false_accept_rate"], candidates[name]["validation_metrics"]["confident_false_reject_rate"]),
                -candidates[name]["validation_metrics"]["decided_coverage"],
            ),
        )
        selection_status = "FALLBACK_NO_CANDIDATE_MET_GATES"
    selected = candidates[selected_name]
    low, high = apply_metadata_free_gate(selected["model"], [row["quality"] for row in audit])
    audit_metrics = _metrics(audit, selected["score_type"], low, high)
    by_condition = {}
    for condition in conditions:
        subset = [row for row in audit if row["condition"] == condition]
        sub_low, sub_high = apply_metadata_free_gate(selected["model"], [row["quality"] for row in subset])
        by_condition[condition] = _metrics(subset, selected["score_type"], sub_low, sub_high)
    gate = {
        "schema_version": "magicdata_domain_gate_v1",
        "score_type": selected["score_type"],
        "cohort_top_k": int(config["cohort_top_k"]),
        "uses_mic_or_distance_metadata": False,
        "calibration": selected["model"],
    }
    gate_path = output_dir / "locked_gate.json"
    gate_path.write_text(json.dumps(gate, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    cohort_path = output_dir / "cohort_centroids.npz"
    np.savez_compressed(cohort_path, speaker_ids=np.asarray(train_speakers), centroids=cohort)
    score_fields = ["row_id", "split", "condition", "owner_speaker_id", "test_speaker_id", "label", "raw", "snorm", "low", "high", "decision"]
    scores_path = output_dir / "audit_scores.csv"
    with scores_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=score_fields); writer.writeheader()
        for row, row_low, row_high in zip(audit, low, high, strict=True):
            score = row[selected["score_type"]]
            writer.writerow({**{name: row[name] for name in score_fields if name in row}, "low": row_low, "high": row_high, "decision": gate_decision(score, low=row_low, high=row_high)})
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": selection_status,
        "policy": {
            "magicdata_prior_global_holdout_was_already_observed": True,
            "this_is_development_not_fresh_promotion_evidence": True,
            "datasetA_used": False,
            "uses_mic_or_distance_metadata": False,
        },
        "counts": {"train_rows": len(train), "validation_rows": len(validation), "audit_rows": len(audit)},
        "candidates": candidates,
        "selected_candidate": selected_name,
        "audit": {"combined": audit_metrics, "by_condition": by_condition},
        "artifacts": {
            "domain_manifest": {"path": config["domain_conditions_manifest"], "sha256": sha256_file(domain_manifest)},
            "locked_gate.json": {"sha256": sha256_file(gate_path)},
            "cohort_centroids.npz": {"sha256": sha256_file(cohort_path)},
            "audit_scores.csv": {"sha256": sha256_file(scores_path)},
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), "status": selection_status, "selected": selected_name, "validation": selected["validation_metrics"], "audit": audit_metrics, "by_condition": by_condition}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
