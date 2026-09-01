#!/usr/bin/env python3
"""Validate cross-view low-rank SV OOF artifacts and reject unsafe candidates."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sv_expanded_public_dev import (
    _himia_pool,
    _load_embeddings,
    _magicdata_pool,
    _metric_summary,
)
from xh202615.experiment_freeze import sha256_file
from xh202615.sv_cross_view_metric import (
    apply_bounded_low_rank_projection,
    apply_low_rank_projection,
)


def _rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows: list[dict[str, object]] = list(csv.DictReader(handle))
    numeric = (
        "label_value", "speech_duration", "snr_proxy_db", "hard_negative_rank",
        "projected_centroid", "projected_individual_median", "score", "fold",
        "low_threshold", "high_threshold",
    )
    for row in rows:
        for field in numeric:
            row[field] = float(row[field])
    return rows


def _assert_close(actual: object, expected: object, context: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"mapping mismatch: {context}")
        for key, value in expected.items():
            _assert_close(actual[key], value, f"{context}.{key}")
    elif isinstance(expected, float):
        if not isinstance(actual, (float, int)) or not math.isclose(
            float(actual), expected, rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError(f"numeric mismatch: {context}")
    elif actual != expected:
        raise ValueError(f"value mismatch: {context}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=REPO_ROOT / "configs/sv_cross_view_metric_v1.json",
    )
    args = parser.parse_args(argv)
    config_path = args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = REPO_ROOT / config["output_dir"]
    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    source_config_path = REPO_ROOT / config["source_config"]
    source = json.loads(source_config_path.read_text(encoding="utf-8"))
    source_summary_path = REPO_ROOT / source["output_dir"] / "summary.json"
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    scores_path = output_dir / "oof_scores.csv"
    models_path = output_dir / "fold_models.json"
    artifacts = summary["artifacts"]
    path_checks = {
        "config": config_path,
        "source_config": source_config_path,
        "source_summary": source_summary_path,
        "balanced_trial_manifest": REPO_ROOT / config["balanced_trial_manifest"],
        "balanced_manifest_report": REPO_ROOT / source["output_dir"] / "training_manifest_report.json",
        "balanced_manifest_validation": REPO_ROOT / source["output_dir"] / "training_manifest_validation.json",
        "cross_view_manifest": REPO_ROOT / config["cross_view_manifest"],
        "cross_view_manifest_report": REPO_ROOT / config.get(
            "cross_view_manifest_report",
            str(Path(config["output_dir"]) / "cross_view_manifest_report.json"),
        ),
        "cross_view_manifest_validation": REPO_ROOT / config.get(
            "cross_view_manifest_validation",
            str(Path(config["output_dir"]) / "cross_view_manifest_validation.json"),
        ),
        "oof_scores.csv": scores_path,
        "fold_models.json": models_path,
    }
    for name, path in path_checks.items():
        if sha256_file(path) != artifacts[name]["sha256"]:
            raise ValueError(f"artifact changed: {name}")
    for name in ("balanced_manifest_validation", "cross_view_manifest_validation"):
        payload = json.loads(path_checks[name].read_text(encoding="utf-8"))
        if payload["artifact_validation"] != "PASS":
            raise ValueError(f"upstream validation is not PASS: {name}")
    if summary["policy"] != config["policy"]:
        raise ValueError("cross-view metric policy mismatch")
    if summary["secondary_resolver_unlock_allowed"] is not False:
        raise ValueError("cross-view metric illegally unlocks resolver")
    if summary["promotion_status"] != "BLOCKED_FRESH_HOLDOUT_REQUIRED":
        raise ValueError("promotion boundary changed")

    rows = _rows(scores_path)
    if len(rows) != summary["counts"]["oof_rows"]:
        raise ValueError("OOF row count mismatch")
    flattened = "\n".join(str(value).lower() for row in rows for value in row.values())
    if "alimeeting" in flattened or "dataset/dataseta" in flattened or "public_test" in flattened:
        raise ValueError("forbidden data reached cross-view OOF")
    fold_map = {key: int(value) for key, value in source_summary["fold_map"].items()}
    for index, row in enumerate(rows):
        fold = int(row["fold"])
        if fold_map[str(row["owner_speaker_id"])] != fold:
            raise ValueError(f"owner is not held out at row {index}")
        if fold_map[str(row["test_speaker_id"])] != fold:
            raise ValueError(f"test speaker is not held out at row {index}")
        expected_score = 0.5 * (
            float(row["projected_centroid"]) + float(row["projected_individual_median"])
        )
        if not math.isclose(float(row["score"]), expected_score, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"score fusion mismatch at row {index}")
        score = float(row["score"])
        expected_decision = (
            "accept" if score >= float(row["high_threshold"])
            else "reject" if score <= float(row["low_threshold"])
            else "route"
        )
        if row["decision"] != expected_decision:
            raise ValueError(f"decision mismatch at row {index}")
    recomputed = _metric_summary(
        rows,
        tuple(source_summary["conditions"]),
        error_max=float(config["max_confident_error"]),
        coverage_min=float(config["minimum_decided_coverage"]),
    )
    _assert_close(recomputed, summary["result"], "result")
    eligible = bool(recomputed["all_condition_gates_pass"])
    if eligible != summary["candidate_eligible_for_new_fresh_holdout"]:
        raise ValueError("cross-view candidate eligibility mismatch")
    bounded = "bounded_residual_scale" in config["projection"]
    status_prefix = "CROSS_VIEW_BOUNDED_METRIC" if bounded else "CROSS_VIEW_METRIC"
    expected_status = (
        f"{status_prefix}_CANDIDATE_READY_FOR_NEW_FRESH_HOLDOUT"
        if eligible else f"{status_prefix}_NO_ROBUST_CANDIDATE"
    )
    if summary["status"] != expected_status:
        raise ValueError("cross-view candidate status mismatch")

    model_payload = json.loads(models_path.read_text(encoding="utf-8"))
    if bounded and not 0.0 < float(config["projection"]["bounded_residual_scale"]) <= 0.1:
        raise ValueError("bounded residual scale exceeds the safety contract")
    drift = []
    model_by_fold = {}
    for model in model_payload["fold_models"]:
        left = np.asarray(model["left"], dtype=np.float64)
        right = np.asarray(model["right"], dtype=np.float64)
        if left.shape != (256, int(config["projection"]["rank"])) or right.shape != left.shape:
            raise ValueError("fold projection shape mismatch")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("non-finite fold projection")
        residual = right @ left.T
        drift.append({
            "fold": int(model["fold"]),
            "initial_loss": float(model["initial_loss"]),
            "final_loss": float(model["final_loss"]),
            "residual_frobenius_norm": float(np.linalg.norm(residual)),
            "residual_spectral_norm": float(np.linalg.svd(residual, compute_uv=False)[0]),
        })
        if float(model["final_loss"]) >= float(model["initial_loss"]):
            raise ValueError("fold optimization did not reduce its training objective")
        model_by_fold[int(model["fold"])] = (left, right)

    _, himia_matrices, _ = _himia_pool(source)
    _, magic_matrices, _ = _magicdata_pool(source)
    matrices = {**himia_matrices, **magic_matrices}
    embeddings = _load_embeddings(
        source["himia"]["embedding_shards"] + source["magicdata"]["embedding_shards"]
    )
    projected_enrollment = {}
    projected_test = {}
    with path_checks["balanced_trial_manifest"].open(encoding="utf-8", newline="") as handle:
        trial_manifest_rows = list(csv.DictReader(handle))
    view_paths = {}
    for trial_row in trial_manifest_rows:
        view_id = str(trial_row["view_id"])
        path = str(trial_row["path"])
        if view_id in view_paths and view_paths[view_id] != path:
            raise ValueError(f"trial view maps to multiple paths: {view_id}")
        view_paths[view_id] = path

    def project(values: np.ndarray, fold: int) -> np.ndarray:
        left, right = model_by_fold[fold]
        if bounded:
            return apply_bounded_low_rank_projection(
                values,
                left,
                right,
                residual_scale=float(config["projection"]["bounded_residual_scale"]),
            )
        return apply_low_rank_projection(values, left, right)

    for index, row in enumerate(rows):
        fold = int(row["fold"])
        owner = str(row["owner_speaker_id"])
        enrollment_key = (fold, owner)
        if enrollment_key not in projected_enrollment:
            matrix = project(matrices[owner], fold)
            centroid = matrix.mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
            projected_enrollment[enrollment_key] = (matrix, centroid)
        path = str((REPO_ROOT / view_paths[str(row["view_id"])]).resolve(strict=True))
        test_key = (fold, path)
        if test_key not in projected_test:
            projected_test[test_key] = project(embeddings[path], fold)[0]
        matrix, centroid = projected_enrollment[enrollment_key]
        vector = projected_test[test_key]
        expected_centroid = float(centroid @ vector)
        expected_median = float(np.median(matrix @ vector))
        if not math.isclose(
            float(row["projected_centroid"]), expected_centroid,
            rel_tol=1e-8, abs_tol=1e-9,
        ):
            raise ValueError(f"fold-model centroid score mismatch at row {index}")
        if not math.isclose(
            float(row["projected_individual_median"]), expected_median,
            rel_tol=1e-8, abs_tol=1e-9,
        ):
            raise ValueError(f"fold-model median score mismatch at row {index}")

    validation = {
        "schema_version": "sv_cross_view_metric_validation_v1",
        "artifact_validation": "PASS",
        "status": summary["status"],
        "candidate_eligible_for_new_fresh_holdout": eligible,
        "strict_speaker_oof_validated": True,
        "scores_recomputed_from_fold_models": True,
        "score_and_decisions_recomputed": True,
        "fold_projection_drift": drift,
        "bounded_residual_scale": (
            float(config["projection"]["bounded_residual_scale"]) if bounded else None
        ),
        "diagnosis": (
            "NO_FAILURE_DIAGNOSIS" if eligible
            else "BOUNDED_METRIC_IMPROVES_COVERAGE_BUT_CONDITION_GATES_FAIL" if bounded
            else "TRAINING_OBJECTIVE_FIT_BUT_UNSEEN_SPEAKER_GEOMETRY_FAILED"
        ),
        "forbidden_data_absent": True,
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    validation_path = output_dir / "validation_report.json"
    validation_path.write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "artifact_validation": "PASS",
        "status": summary["status"],
        "eligible": eligible,
        "diagnosis": validation["diagnosis"],
        "drift": drift,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
