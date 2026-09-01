#!/usr/bin/env python3
"""Run lightweight speaker-disjoint SV development without reading consumed holdouts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv_full import load_embedding_shards
from xh202615.sv_grouped_development import (
    assert_development_boundary,
    dual_metrics,
    fit_threshold_policy,
    source_group_error_metrics,
    speaker_fold_map,
    thresholds_for_row,
    validate_source_groups,
)
from xh202615.sv_score_normalization import normalized_centroid


SCHEMA_VERSION = "sv_grouped_consistency_dev_v1"


def _read_split(path: Path, split: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for source in csv.DictReader(handle):
            if source["split"] != split:
                continue
            row: dict[str, object] = dict(source)
            row["label_value"] = int(source["label_value"])
            for field in (
                "global_similarity", "snr_proxy_db", "speech_duration",
                "vad_coverage", "window_median", "window_p25", "window_std",
            ):
                row[field] = float(source[field])
            rows.append(row)
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty artifact: {path}")
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_embeddings(paths: list[str]) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for path in paths:
        values.update(load_embedding_shards(REPO_ROOT / path))
    return values


def _build_enrollment(
    manifest_path: Path, embeddings: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    selected: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in _read_csv(manifest_path):
        if row["scheme"] == "diverse5":
            selected[row["speaker_id"]].append(row)
    matrices = {}
    centroids = {}
    for speaker, rows in selected.items():
        ordered = sorted(rows, key=lambda row: int(row["rank"]))
        if len(ordered) != 5:
            raise ValueError(f"diverse5 enrollment count changed: {speaker}")
        matrix = np.stack([
            embeddings[str((REPO_ROOT / row["path"]).resolve(strict=True))]
            for row in ordered
        ])
        matrices[speaker] = matrix
        centroids[speaker] = normalized_centroid(matrix)
    return matrices, centroids


def _add_scores(
    rows: list[dict[str, object]],
    embeddings: dict[str, np.ndarray],
    matrices: dict[str, np.ndarray],
    centroids: dict[str, np.ndarray],
) -> None:
    for row in rows:
        owner = str(row["owner_speaker_id"])
        test = embeddings[str((REPO_ROOT / str(row["conditioned_test_path"])).resolve(strict=True))]
        individual = matrices[owner] @ test
        frozen = float(row["global_similarity"])
        median = float(np.median(individual))
        row["frozen5_centroid"] = frozen
        row["diverse5_centroid"] = float(np.dot(centroids[owner], test))
        row["diverse5_individual_median"] = median
        row["frozen5_diverse5_median_fusion"] = 0.5 * (frozen + median)


def _scored(
    row: dict[str, object], *, candidate: str, score_name: str,
    low: float, high: float, fold: int
) -> dict[str, object]:
    score = float(row[score_name])
    return {
        "row_id": row["row_id"],
        "split": row["split"],
        "owner_speaker_id": row["owner_speaker_id"],
        "test_speaker_id": row["test_speaker_id"],
        "test_utterance_id": row["test_utterance_id"],
        "label": row["label"],
        "label_value": row["label_value"],
        "condition": row["condition"],
        "snr_proxy_db": row["snr_proxy_db"],
        "candidate": candidate,
        "fold": fold,
        "score": score,
        "low_threshold": low,
        "high_threshold": high,
        "decision": "accept" if score >= high else "reject" if score <= low else "route",
    }


def _summarize(
    rows: list[dict[str, object]], conditions: tuple[str, ...], *, error_max: float, coverage_min: float
) -> dict[str, object]:
    by_condition = {
        condition: dual_metrics([row for row in rows if row["condition"] == condition])
        for condition in conditions
    }
    passed = all(
        values["confident_false_accept_rate"] <= error_max
        and values["confident_false_reject_rate"] <= error_max
        and values["decided_coverage"] >= coverage_min
        for values in by_condition.values()
    )
    return {
        "combined": dual_metrics(rows),
        "by_condition": by_condition,
        "source_group_metrics": source_group_error_metrics(rows),
        "all_condition_gates_pass": passed,
    }


def _selection_key(result: dict[str, object], coverage_min: float) -> tuple[object, ...]:
    values = list(result["by_condition"].values())
    worst_error = max(
        max(row["confident_false_accept_rate"], row["confident_false_reject_rate"])
        for row in values
    )
    coverage_deficit = sum(max(0.0, coverage_min - row["decided_coverage"]) for row in values)
    return (
        bool(result["all_condition_gates_pass"]),
        -worst_error,
        -coverage_deficit,
        min(row["decided_coverage"] for row in values),
        result["combined"]["decided_coverage"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=REPO_ROOT / "configs/sv_grouped_consistency_dev_v1.json",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected grouped development schema")
    required_policy = {
        "development_only": True,
        "speaker_grouped_oof": True,
        "source_variants_kept_together": True,
        "public_test_read_allowed": False,
        "alimeeting_read_allowed": False,
        "fresh_holdout_used": False,
        "speaker_encoder_frozen": True,
        "datasetA_used": False,
        "main_inference_modified": False,
        "secondary_resolver_unlock_allowed": False,
    }
    if config.get("policy") != required_policy:
        raise ValueError("development safety policy changed")
    if config["audit_split"] in set(config["forbidden_splits"]):
        raise ValueError("consumed public_test cannot be reused as an audit split")

    source_path = REPO_ROOT / config["source_features"]
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    conditions = tuple(config["conditions"])
    train = _read_split(source_path, config["selection_split"])
    assert_development_boundary(
        train,
        allowed_split=config["selection_split"],
        forbidden_fragments=config["forbidden_path_fragments"],
    )
    train_source_groups = validate_source_groups(train, expected_conditions=conditions)
    embeddings = _load_embeddings(config["embedding_shards"])
    matrices, centroids = _build_enrollment(REPO_ROOT / config["enrollment_manifest"], embeddings)
    _add_scores(train, embeddings, matrices, centroids)

    speakers = sorted(
        {str(row["owner_speaker_id"]) for row in train}
        | {str(row["test_speaker_id"]) for row in train}
    )
    fold_map = speaker_fold_map(
        speakers, fold_count=int(config["fold_count"]), salt=config["fold_salt"]
    )
    candidate_results = {}
    all_oof_rows: list[dict[str, object]] = []
    for score_name in config["score_candidates"]:
        for threshold_policy in config["threshold_policies"]:
            name = f"{score_name}+{threshold_policy}"
            oof_rows: list[dict[str, object]] = []
            for fold in range(int(config["fold_count"])):
                held = {speaker for speaker, value in fold_map.items() if value == fold}
                fit_rows = [
                    row for row in train
                    if row["owner_speaker_id"] not in held and row["test_speaker_id"] not in held
                ]
                validation_rows = [
                    row for row in train
                    if row["owner_speaker_id"] in held and row["test_speaker_id"] in held
                ]
                model = fit_threshold_policy(
                    fit_rows,
                    score_field=score_name,
                    policy=threshold_policy,
                    max_confident_error=float(config["max_confident_error"]),
                    confidence=float(config["confidence"]),
                )
                for row in validation_rows:
                    low, high = thresholds_for_row(model, row)
                    oof_rows.append(_scored(
                        row, candidate=name, score_name=score_name,
                        low=low, high=high, fold=fold
                    ))
            result = _summarize(
                oof_rows, conditions,
                error_max=float(config["max_confident_error"]),
                coverage_min=float(config["minimum_decided_coverage"]),
            )
            result["score_name"] = score_name
            result["threshold_policy"] = threshold_policy
            result["oof_rows"] = len(oof_rows)
            result["dropped_cross_fold_rows"] = len(train) - len(oof_rows)
            candidate_results[name] = result
            all_oof_rows.extend(oof_rows)

    selected = max(
        candidate_results,
        key=lambda name: _selection_key(
            candidate_results[name], float(config["minimum_decided_coverage"])
        ),
    )
    selected_result = candidate_results[selected]
    selected_score = selected_result["score_name"]
    selected_policy = selected_result["threshold_policy"]
    final_thresholds = fit_threshold_policy(
        train,
        score_field=selected_score,
        policy=selected_policy,
        max_confident_error=float(config["max_confident_error"]),
        confidence=float(config["confidence"]),
    )
    _write_csv(output_dir / "oof_scores.csv", all_oof_rows)
    selection = {
        "schema_version": "sv_grouped_consistency_selection_v1",
        "selection_split": config["selection_split"],
        "audit_labels_read": False,
        "public_test_read": False,
        "alimeeting_read": False,
        "fold_map": fold_map,
        "strict_fold_rule": "both owner_speaker_id and test_speaker_id must belong to the held-out fold",
        "source_group_count": train_source_groups,
        "candidates": candidate_results,
        "selected_candidate": selected,
        "selection_status": (
            "OOF_SIX_CONDITION_PASS"
            if selected_result["all_condition_gates_pass"]
            else "OOF_NO_CANDIDATE_MET_SIX_CONDITION_GATES"
        ),
    }
    selection_path = output_dir / "selection_summary.json"
    _write_json(selection_path, selection)
    locked = {
        "schema_version": "sv_grouped_consistency_locked_candidate_v1",
        "candidate": selected,
        "score_name": selected_score,
        "threshold_policy": selected_policy,
        "thresholds": final_thresholds,
        "selection_summary_sha256": sha256_file(selection_path),
        "source_features_sha256": sha256_file(source_path),
        "oof_all_condition_gates_pass": selected_result["all_condition_gates_pass"],
        "candidate_eligible_for_fresh_holdout": selected_result["all_condition_gates_pass"],
        "designation": "best development fallback for validation audit only",
        "fresh_holdout_validated": False,
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    locked_path = output_dir / "locked_candidate.json"
    _write_json(locked_path, locked)

    # Only now, after the candidate is locked, read the already separate
    # public_validation split. public_test and AliMeeting remain unread.
    audit = _read_split(source_path, config["audit_split"])
    assert_development_boundary(
        audit,
        allowed_split=config["audit_split"],
        forbidden_fragments=config["forbidden_path_fragments"],
    )
    audit_source_groups = validate_source_groups(audit, expected_conditions=conditions)
    if ({row["owner_speaker_id"] for row in train} | {row["test_speaker_id"] for row in train}) & (
        {row["owner_speaker_id"] for row in audit} | {row["test_speaker_id"] for row in audit}
    ):
        raise ValueError("selection/audit speakers overlap")
    _add_scores(audit, embeddings, matrices, centroids)
    audit_rows = []
    for row in audit:
        low, high = thresholds_for_row(final_thresholds, row)
        audit_rows.append(_scored(
            row, candidate=selected, score_name=selected_score,
            low=low, high=high, fold=-1
        ))
    audit_result = _summarize(
        audit_rows, conditions,
        error_max=float(config["max_confident_error"]),
        coverage_min=float(config["minimum_decided_coverage"]),
    )
    _write_csv(output_dir / "validation_audit_scores.csv", audit_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": (
            "DEVELOPMENT_NO_ROBUST_OOF_CANDIDATE"
            if not selected_result["all_condition_gates_pass"]
            else "DEVELOPMENT_CANDIDATE_AUDIT_PASS_NOT_PROMOTED"
            if audit_result["all_condition_gates_pass"]
            else "DEVELOPMENT_CANDIDATE_REJECTED_BY_VALIDATION_AUDIT"
        ),
        "selected_candidate": selected,
        "oof_selection": selected_result,
        "validation_audit": audit_result,
        "counts": {
            "selection_rows": len(train),
            "selection_source_groups": train_source_groups,
            "audit_rows": len(audit),
            "audit_source_groups": audit_source_groups,
        },
        "policy": config["policy"],
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
        "public_test_read": False,
        "alimeeting_read": False,
        "main_inference_modified": False,
        "artifacts": {
            "selection_summary.json": {"sha256": sha256_file(selection_path)},
            "locked_candidate.json": {"sha256": sha256_file(locked_path)},
            "oof_scores.csv": {"sha256": sha256_file(output_dir / "oof_scores.csv")},
            "validation_audit_scores.csv": {
                "sha256": sha256_file(output_dir / "validation_audit_scores.csv")
            },
        },
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "selected_candidate": selected,
        "oof_pass": selected_result["all_condition_gates_pass"],
        "validation_audit_pass": audit_result["all_condition_gates_pass"],
        "promotion_status": summary["promotion_status"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
