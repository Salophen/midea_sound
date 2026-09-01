#!/usr/bin/env python3
"""Run one balanced, quality-aware SV calibration candidate in strict OOF."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sv_expanded_public_dev import (
    _himia_pool,
    _load_embeddings,
    _magicdata_pool,
    _metric_summary,
    _trial_pool,
)
from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv import calibrate_dual_threshold_ucb
from xh202615.sv_balanced_calibration import (
    FEATURE_NAMES,
    apply_standardizer,
    calibration_features,
    weighted_standardizer,
)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/sv_balanced_quality_calibration_v1.json",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["schema_version"] != "sv_balanced_quality_calibration_v1":
        raise ValueError("unexpected balanced calibration schema")
    if tuple(config["features"]) != FEATURE_NAMES:
        raise ValueError("feature contract changed")
    expected_policy = {
        "development_only": True,
        "single_preregistered_candidate": True,
        "balanced_sample_weight_required": True,
        "speaker_encoder_frozen": True,
        "new_embedding_extraction_allowed": False,
        "alimeeting_read_allowed": False,
        "magicdata_public_test_read_allowed": False,
        "datasetA_used": False,
        "fresh_holdout_used": False,
        "main_inference_modified": False,
        "secondary_resolver_unlock_allowed": False,
    }
    if config["policy"] != expected_policy:
        raise ValueError("balanced calibration safety policy changed")

    source_config_path = REPO_ROOT / config["source_config"]
    source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    source_summary = json.loads(
        (REPO_ROOT / source_config["output_dir"] / "summary.json").read_text(encoding="utf-8")
    )
    training_report_path = REPO_ROOT / config["training_manifest_report"]
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
    validation_path = REPO_ROOT / config["training_manifest_validation"]
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    training_path = REPO_ROOT / config["training_manifest"]
    if validation["artifact_validation"] != "PASS":
        raise ValueError("balanced training manifest has not passed independent validation")
    if sha256_file(training_path) != training_report["training_manifest_sha256"]:
        raise ValueError("balanced training manifest changed")

    himia_views, himia_matrices, himia_centroids = _himia_pool(source_config)
    magic_views, magic_matrices, magic_centroids = _magicdata_pool(source_config)
    embeddings = _load_embeddings(
        source_config["himia"]["embedding_shards"]
        + source_config["magicdata"]["embedding_shards"]
    )
    matrices = {**himia_matrices, **magic_matrices}
    trials = _trial_pool(
        himia_views + magic_views,
        matrices,
        {**himia_centroids, **magic_centroids},
        embeddings,
        hard_negative_count=int(source_config["hard_negatives_per_source"]),
    )
    training = _rows(training_path)
    if len(trials) != len(training):
        raise ValueError("reconstructed trials do not match training manifest")
    feature_rows = []
    identity_fields = (
        "dataset", "source_group_id", "view_id", "owner_speaker_id",
        "test_speaker_id", "label", "condition", "path",
    )
    for index, (trial, row) in enumerate(zip(trials, training, strict=True)):
        if any(str(trial[field]) != row[field] for field in identity_fields):
            raise ValueError(f"reconstructed trial mismatch at row {index}")
        vector = embeddings[str((REPO_ROOT / row["path"]).resolve(strict=True))]
        features = calibration_features(
            matrices[row["owner_speaker_id"]],
            vector,
            speech_duration=float(row["speech_duration"]),
            snr_proxy_db=float(row["snr_proxy_db"]),
        )
        feature_rows.append({
            **row,
            "label_value": 1 if row["label"] == "target" else 0,
            **features,
        })

    fold_map = {key: int(value) for key, value in source_summary["fold_map"].items()}
    classifier = config["classifier"]
    oof = []
    fold_models = []
    for fold in range(int(source_config["fold_count"])):
        held = {speaker for speaker, value in fold_map.items() if value == fold}
        fit = [
            row for row in feature_rows
            if row["owner_speaker_id"] not in held and row["test_speaker_id"] not in held
        ]
        evaluate = [
            row for row in feature_rows
            if row["owner_speaker_id"] in held and row["test_speaker_id"] in held
        ]
        fit_x = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in fit])
        fit_y = np.asarray([int(row["label_value"]) for row in fit])
        fit_w = np.asarray([float(row["sample_weight"]) for row in fit])
        mean, scale = weighted_standardizer(fit_x, fit_w)
        model = LogisticRegression(
            C=float(classifier["C"]),
            solver=classifier["solver"],
            max_iter=int(classifier["max_iter"]),
            random_state=int(classifier["random_state"]),
        ).fit(apply_standardizer(fit_x, mean, scale), fit_y, sample_weight=fit_w / fit_w.mean())
        target_index = int(np.flatnonzero(model.classes_ == 1)[0])
        fit_probability = model.predict_proba(apply_standardizer(fit_x, mean, scale))[:, target_index]
        thresholds = dict(calibrate_dual_threshold_ucb(
            fit_probability,
            fit_y,
            max_confident_error=float(config["max_confident_error"]),
            confidence=float(config["confidence"]),
        ))
        low = float(thresholds["low_reject_threshold"])
        high = float(thresholds["high_accept_threshold"])
        evaluate_x = np.asarray([
            [float(row[name]) for name in FEATURE_NAMES] for row in evaluate
        ])
        probabilities = model.predict_proba(
            apply_standardizer(evaluate_x, mean, scale)
        )[:, target_index]
        for row, probability in zip(evaluate, probabilities, strict=True):
            oof.append({
                **row,
                "fold": fold,
                "score": float(probability),
                "low_threshold": low,
                "high_threshold": high,
                "decision": (
                    "accept" if probability >= high
                    else "reject" if probability <= low
                    else "route"
                ),
            })
        fold_models.append({
            "fold": fold,
            "held_speakers": sorted(held),
            "fit_rows": len(fit),
            "evaluation_rows": len(evaluate),
            "feature_mean": mean.tolist(),
            "feature_scale": scale.tolist(),
            "coefficient": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]),
            "classes": model.classes_.tolist(),
            "thresholds": thresholds,
        })

    conditions = tuple(source_summary["conditions"])
    result = _metric_summary(
        oof,
        conditions,
        error_max=float(config["max_confident_error"]),
        coverage_min=float(config["minimum_decided_coverage"]),
    )
    eligible = bool(result["all_condition_gates_pass"])
    output_dir = REPO_ROOT / config["output_dir"]
    scores_path = output_dir / "oof_scores.csv"
    model_path = output_dir / "fold_models.json"
    score_fields = (
        "dataset", "source_group_id", "view_id", "owner_speaker_id", "test_speaker_id",
        "label", "label_value", "condition", "speech_duration", "snr_proxy_db",
        *FEATURE_NAMES, "sample_weight", "fold", "score", "low_threshold",
        "high_threshold", "decision",
    )
    _write_csv(scores_path, [{field: row[field] for field in score_fields} for row in oof])
    _write_json(model_path, {
        "schema_version": "sv_balanced_quality_calibration_fold_models_v1",
        "features": list(FEATURE_NAMES),
        "classifier": classifier,
        "fold_models": fold_models,
        "development_only": True,
        "fresh_holdout_validated": False,
    })
    summary = {
        "schema_version": config["schema_version"],
        "status": (
            "BALANCED_QUALITY_CANDIDATE_READY_FOR_NEW_FRESH_HOLDOUT"
            if eligible else "BALANCED_QUALITY_NO_ROBUST_CANDIDATE"
        ),
        "candidate": "balanced_logistic_quality_v1",
        "candidate_eligible_for_new_fresh_holdout": eligible,
        "result": result,
        "counts": {
            "training_pool_rows": len(feature_rows),
            "oof_rows": len(oof),
            "speakers": len(fold_map),
            "source_groups": len({row["source_group_id"] for row in feature_rows}),
        },
        "features": list(FEATURE_NAMES),
        "policy": config["policy"],
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
        "fresh_holdout_validated": False,
        "inference_cost": {
            "new_encoder_forwards": 0,
            "added_parameters": len(FEATURE_NAMES) + 1,
            "description": "five enrollment dot products, summary statistics, one linear sigmoid",
        },
        "artifacts": {
            "oof_scores.csv": {"sha256": sha256_file(scores_path)},
            "fold_models.json": {"sha256": sha256_file(model_path)},
            "training_manifest": {"sha256": sha256_file(training_path)},
            "training_manifest_report": {"sha256": sha256_file(training_report_path)},
            "training_manifest_validation": {"sha256": sha256_file(validation_path)},
            "config": {"sha256": sha256_file(args.config)},
            "source_config": {"sha256": sha256_file(source_config_path)},
        },
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "eligible_for_new_fresh_holdout": eligible,
        "combined": result["combined"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
