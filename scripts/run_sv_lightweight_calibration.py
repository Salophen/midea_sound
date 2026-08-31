#!/usr/bin/env python3
"""Fit one preregistered development-only logistic SV quality calibrator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv import calibrate_dual_threshold_ucb, conditioned_dual_threshold_metrics


FEATURES = (
    "global_similarity",
    "window_median",
    "window_p25",
    "window_std",
    "valid_window_ratio",
    "vad_coverage",
    "speech_duration",
    "snr_proxy_db",
)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _metrics(rows: list[dict[str, object]], low: float, high: float) -> dict[str, float]:
    return dict(conditioned_dual_threshold_metrics(
        [float(row["owner_probability"]) for row in rows],
        [int(row["label_value"]) for row in rows],
        [low] * len(rows),
        [high] * len(rows),
    ))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/sv_cross_domain_diagnosis_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["policy"].get("diagnosis_only_not_promotion") is not True:
        raise ValueError("calibration requires the consumed-data diagnosis boundary")
    source_dir = (REPO_ROOT / config["output_dir"]).resolve(strict=True)
    source_summary = json.loads((source_dir / "summary.json").read_text())
    if source_summary["status"] != "DIAGNOSIS_COMPLETE_NOT_PROMOTION_EVIDENCE":
        raise ValueError("aggregation and threshold diagnosis must complete first")
    if source_summary["threshold_tradeoff"]["any_six_condition_binary_threshold_pass"] is not False:
        raise ValueError("fixed threshold already passes; calibration is not justified")
    rows = _rows(source_dir / "domain_features.csv")
    splits = {
        key: [row for row in rows if row["split"] == value]
        for key, value in (
            ("train", config["calibration_split"]),
            ("validation", config["selection_split"]),
            ("audit", config["audit_split"]),
        )
    }
    if {key: len(value) for key, value in splits.items()} != {"train": 3360, "validation": 720, "audit": 720}:
        raise ValueError("unexpected development split counts")

    def matrix(items: list[dict[str, str]]) -> np.ndarray:
        values = np.asarray([[float(row[name]) for name in FEATURES] for row in items], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("calibration features must be finite")
        return values

    train_x = matrix(splits["train"])
    train_y = np.asarray([int(row["label_value"]) for row in splits["train"]], dtype=np.int64)
    scaler = StandardScaler().fit(train_x)
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        random_state=20260831,
        solver="lbfgs",
    ).fit(scaler.transform(train_x), train_y)
    class_index = int(np.flatnonzero(model.classes_ == 1)[0])
    for items in splits.values():
        probabilities = model.predict_proba(scaler.transform(matrix(items)))[:, class_index]
        for row, probability in zip(items, probabilities, strict=True):
            row["owner_probability"] = float(probability)
    calibration = dict(calibrate_dual_threshold_ucb(
        [float(row["owner_probability"]) for row in splits["train"]],
        [int(row["label_value"]) for row in splits["train"]],
        max_confident_error=float(config["max_confident_error"]),
        confidence=float(config["confidence"]),
    ))
    low = float(calibration["low_reject_threshold"])
    high = float(calibration["high_accept_threshold"])
    conditions = tuple(config["conditions"])
    results = {}
    score_rows = []
    for split_name in ("validation", "audit"):
        items = splits[split_name]
        by_condition = {
            condition: _metrics([row for row in items if row["condition"] == condition], low, high)
            for condition in conditions
        }
        worst = max(
            by_condition,
            key=lambda name: (
                max(by_condition[name]["confident_false_accept_rate"], by_condition[name]["confident_false_reject_rate"]),
                max(0.0, float(config["minimum_decided_coverage"]) - by_condition[name]["decided_coverage"]),
                name,
            ),
        )
        results[split_name] = {
            "combined": _metrics(items, low, high),
            "by_condition": by_condition,
            "worst_condition": worst,
            "all_condition_gates_pass": all(
                value["confident_false_accept_rate"] <= float(config["max_confident_error"])
                and value["confident_false_reject_rate"] <= float(config["max_confident_error"])
                and value["decided_coverage"] >= float(config["minimum_decided_coverage"])
                for value in by_condition.values()
            ),
        }
        score_rows.extend({
            "row_id": row["row_id"],
            "split": row["split"],
            "condition": row["condition"],
            "label": row["label"],
            "owner_probability": row["owner_probability"],
            "low_threshold": low,
            "high_threshold": high,
            "decision": (
                "accept" if float(row["owner_probability"]) >= high
                else "reject" if float(row["owner_probability"]) <= low
                else "route"
            ),
        } for row in items)

    output_dir = REPO_ROOT / "output/sv_lightweight_calibration_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "scores.csv"
    temporary = scores_path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    temporary.replace(scores_path)
    model_payload = {
        "schema_version": "sv_logistic_quality_calibrator_v1",
        "features": list(FEATURES),
        "standard_scaler_mean": scaler.mean_.tolist(),
        "standard_scaler_scale": scaler.scale_.tolist(),
        "coefficient": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "classes": model.classes_.tolist(),
        "hyperparameters": {
            "C": 1.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "random_state": 20260831,
        },
        "dual_threshold_calibration": calibration,
        "training_split": config["calibration_split"],
        "fresh_holdout_validated": False,
        "capability_gate_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
    }
    model_path = output_dir / "calibrator.json"
    model_path.write_text(json.dumps(model_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    summary = {
        "schema_version": "sv_lightweight_calibration_v1",
        "status": "DEVELOPMENT_ONLY_NOT_PROMOTED",
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
        "policy": {
            "development_only": True,
            "fresh_holdout_used": False,
            "external_labels_already_observed": True,
            "datasetA_used": False,
            "speaker_encoder_changed": False,
        },
        "results": results,
        "artifacts": {
            "calibrator.json": {"sha256": sha256_file(model_path)},
            "scores.csv": {"sha256": sha256_file(scores_path)},
            "source_domain_features.csv": {"sha256": sha256_file(source_dir / "domain_features.csv")},
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), "results": results}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
