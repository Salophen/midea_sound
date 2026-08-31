#!/usr/bin/env python3
"""Run distance-conditioned, confidence-bounded HI-MIA dual-gate validation."""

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

from xh202615.himia_sv import (
    build_dev_trials,
    calibrate_dual_threshold_ucb,
    conditioned_dual_threshold_metrics,
    dual_threshold_metrics,
    score_trials,
)
from xh202615.himia_sv_full import extract_embeddings_sharded, gate_decision, sha256_file, shard_inventory
from xh202615.public_data_inventory import parse_himia_filename

SCHEMA_VERSION = "himia_sv_robust_distance_ucb_v2"


def _writer(path: Path, fields: list[str]):
    temp = path.with_suffix(path.suffix + ".tmp")
    handle = temp.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer, temp


def _metrics(values: dict[str, list[float]]) -> dict[str, float]:
    return dict(
        conditioned_dual_threshold_metrics(
            np.asarray(values["scores"]),
            np.asarray(values["labels"], dtype=np.int64),
            np.asarray(values["low"]),
            np.asarray(values["high"]),
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/himia_sv_robust_v2.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected robust HI-MIA schema")
    root = (REPO_ROOT / config["hi_mia_root"]).resolve(strict=True)
    if root != (REPO_ROOT / "data/raw_public/hi_mia").resolve(strict=True):
        raise ValueError("HI-MIA root must remain under raw_public")
    source_dir = (REPO_ROOT / config["source_full_run"]).resolve(strict=True)
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    protocols = tuple(config["protocols"])
    mics = tuple(config["mics"])
    points = tuple(config["test_points"])

    dev_groups = {
        (protocol, mic, point): build_dev_trials(
            root / "dev/SPEECHDATA/wav",
            tests_per_speaker=int(config["dev_tests_per_speaker_per_point"]),
            protocol_style=protocol,
            test_mic=mic,
            test_point=point,
        )
        for protocol in protocols
        for mic in mics
        for point in points
    }
    dev_paths = tuple(
        sorted({path for trials in dev_groups.values() for trial in trials for path in (trial.enroll_path, trial.test_path)})
    )
    seed_caches = tuple(
        path.resolve()
        for pattern in config["seed_cache_globs"]
        for path in sorted(REPO_ROOT.glob(pattern))
    )
    embeddings = extract_embeddings_sharded(
        dev_paths,
        model_name=config["model_name"],
        shard_dir=output_dir / "dev_embedding_shards",
        seed_caches=seed_caches,
        shard_size=int(config["shard_size"]),
        workers=int(config["workers"]),
        device=config["device"],
    )

    thresholds: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    dev_summary = {}
    calibration_fields = [
        "protocol", "mic", "test_point", "trials", "low_reject_threshold",
        "high_accept_threshold", "allowed_false_accepts", "allowed_false_rejects",
        "false_accept_upper_bound", "false_reject_upper_bound", "route_rate",
        "decided_accuracy",
    ]
    calibration_path = output_dir / "dev_calibration.csv"
    calibration_handle, calibration_writer, calibration_temp = _writer(calibration_path, calibration_fields)
    for protocol in protocols:
        thresholds[protocol] = {}
        dev_summary[protocol] = {}
        for mic in mics:
            thresholds[protocol][mic] = {}
            dev_summary[protocol][mic] = {}
            for point in points:
                trials = dev_groups[(protocol, mic, point)]
                scores = score_trials(trials, embeddings)
                labels = np.asarray([trial.label for trial in trials], dtype=np.int64)
                calibration = dict(
                    calibrate_dual_threshold_ucb(
                        scores,
                        labels,
                        max_confident_error=float(config["max_confident_error"]),
                        confidence=float(config["confidence"]),
                    )
                )
                low = float(calibration["low_reject_threshold"])
                high = float(calibration["high_accept_threshold"])
                metrics = dict(dual_threshold_metrics(scores, labels, low=low, high=high))
                thresholds[protocol][mic][point] = {
                    "low_reject_threshold": low,
                    "high_accept_threshold": high,
                }
                dev_summary[protocol][mic][point] = {"calibration": calibration, "dual": metrics}
                calibration_writer.writerow(
                    {
                        "protocol": protocol,
                        "mic": mic,
                        "test_point": point,
                        "trials": len(trials),
                        "low_reject_threshold": low,
                        "high_accept_threshold": high,
                        "allowed_false_accepts": calibration["allowed_false_accepts"],
                        "allowed_false_rejects": calibration["allowed_false_rejects"],
                        "false_accept_upper_bound": calibration["false_accept_upper_bound"],
                        "false_reject_upper_bound": calibration["false_reject_upper_bound"],
                        "route_rate": metrics["route_rate"],
                        "decided_accuracy": metrics["decided_accuracy"],
                    }
                )
    calibration_handle.close()
    calibration_temp.replace(calibration_path)
    thresholds_path = output_dir / "locked_thresholds.json"
    thresholds_path.write_text(json.dumps(thresholds, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    source_scores = source_dir / "test_scores.csv"
    score_fields = [
        "trial_id", "protocol", "mic", "test_point", "enroll_ref", "test_ref",
        "enroll_speaker", "test_speaker", "official_label", "cosine_score",
        "low_threshold", "high_threshold", "decision", "baseline_decision",
        "calibration_method",
    ]
    route_fields = score_fields + ["route_reason"]
    scores_path = output_dir / "test_scores.csv"
    routes_path = output_dir / "gray_zone_routes.csv"
    score_handle, score_writer, score_temp = _writer(scores_path, score_fields)
    route_handle, route_writer, route_temp = _writer(routes_path, route_fields)
    accumulators = defaultdict(lambda: {"scores": [], "labels": [], "low": [], "high": []})
    decision_counts = {"accept": 0, "reject": 0, "route": 0}
    with source_scores.open(encoding="utf-8", newline="") as source_handle:
        for row in csv.DictReader(source_handle):
            parsed = parse_himia_filename(row["test_ref"])
            if parsed is None or parsed["point"] not in points:
                raise ValueError(f"cannot resolve test point: {row['test_ref']}")
            protocol, mic, point = row["protocol"], row["mic"], parsed["point"]
            locked = thresholds[protocol][mic][point]
            score = float(row["cosine_score"])
            low, high = locked["low_reject_threshold"], locked["high_accept_threshold"]
            decision = gate_decision(score, low=low, high=high)
            output_row = {
                "trial_id": row["trial_id"],
                "protocol": protocol,
                "mic": mic,
                "test_point": point,
                "enroll_ref": row["enroll_ref"],
                "test_ref": row["test_ref"],
                "enroll_speaker": row["enroll_speaker"],
                "test_speaker": row["test_speaker"],
                "official_label": row["official_label"],
                "cosine_score": score,
                "low_threshold": low,
                "high_threshold": high,
                "decision": decision,
                "baseline_decision": row["decision"],
                "calibration_method": "distance_conditioned_clopper_pearson_95",
            }
            score_writer.writerow(output_row)
            if decision == "route":
                route_writer.writerow(
                    {**output_row, "route_reason": "score_between_protocol_mic_distance_ucb_thresholds"}
                )
            decision_counts[decision] += 1
            label = 1 if row["official_label"] == "target" else 0
            for key in (("combined",), (protocol,), (protocol, mic), (protocol, mic, point)):
                values = accumulators[key]
                values["scores"].append(score)
                values["labels"].append(label)
                values["low"].append(low)
                values["high"].append(high)
    score_handle.close()
    route_handle.close()
    score_temp.replace(scores_path)
    route_temp.replace(routes_path)

    test_summary = {
        "combined": _metrics(accumulators[("combined",)]),
        "by_protocol": {protocol: _metrics(accumulators[(protocol,)]) for protocol in protocols},
        "by_protocol_mic": {
            protocol: {mic: _metrics(accumulators[(protocol, mic)]) for mic in mics}
            for protocol in protocols
        },
        "by_protocol_mic_point": {
            protocol: {
                mic: {point: _metrics(accumulators[(protocol, mic, point)]) for point in points}
                for mic in mics
            }
            for protocol in protocols
        },
    }
    source_summary = json.loads((source_dir / "summary.json").read_text())
    baseline = source_summary["test"]["combined"]["dual"]
    robust = test_summary["combined"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "config": config,
        "policy": {
            "competition_data_used": False,
            "downloads_performed": False,
            "encoder_frozen": True,
            "test_used_for_selection": False,
            "threshold_source": "HI-MIA dev only, by protocol, microphone and distance point",
            "calibration": "one-sided 95% Clopper-Pearson upper bound <= 1%",
            "gray_zone_action": "route; never force accept/reject",
        },
        "counts": {
            "dev_unique_audio": len(dev_paths),
            "dev_trials": sum(len(value) for value in dev_groups.values()),
            "test_trials": sum(decision_counts.values()),
            "decision_counts": decision_counts,
        },
        "dev": dev_summary,
        "test": test_summary,
        "baseline_comparison": {
            "baseline": baseline,
            "robust": robust,
            "route_rate_delta": robust["route_rate"] - baseline["route_rate"],
            "decided_accuracy_delta": robust["decided_accuracy"] - baseline["decided_accuracy"],
            "confident_far_delta": robust["confident_false_accept_rate"] - baseline["confident_false_accept_rate"],
            "confident_frr_delta": robust["confident_false_reject_rate"] - baseline["confident_false_reject_rate"],
        },
        "artifacts": {
            "dev_embedding_shards": shard_inventory(output_dir / "dev_embedding_shards"),
            "dev_calibration.csv": {"sha256": sha256_file(calibration_path)},
            "locked_thresholds.json": {"sha256": sha256_file(thresholds_path)},
            "test_scores.csv": {"sha256": sha256_file(scores_path)},
            "gray_zone_routes.csv": {"sha256": sha256_file(routes_path)},
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), "counts": summary["counts"], "test": test_summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
