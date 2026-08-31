#!/usr/bin/env python3
"""Run full 16-microphone HI-MIA dual-gate validation and gray routing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.himia_sv import (
    build_dev_trials,
    calibrate_dual_threshold,
    conditioned_dual_threshold_metrics,
    conditioned_threshold_metrics,
    dual_threshold_metrics,
    score_trials,
    verification_metrics,
)
from xh202615.himia_sv_full import (
    FULL_SCHEMA_VERSION,
    build_official_trials_for_mic,
    extract_embeddings_sharded,
    gate_decision,
    sha256_file,
    shard_inventory,
)


def _writer(path: Path, fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.with_suffix(path.suffix + ".tmp").open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/himia_sv_full_multimic_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != FULL_SCHEMA_VERSION:
        raise ValueError("unexpected full HI-MIA config schema")
    root = (REPO_ROOT / config["hi_mia_root"]).resolve(strict=True)
    if root != (REPO_ROOT / "data/raw_public/hi_mia").resolve(strict=True):
        raise ValueError("HI-MIA root must remain under raw_public")
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    mics = tuple(str(value) for value in config["mics"])
    protocols = tuple(str(value) for value in config["protocols"])

    dev_groups = {
        (protocol, mic): build_dev_trials(
            root / "dev/SPEECHDATA/wav",
            tests_per_speaker=int(config["dev_tests_per_speaker"]),
            protocol_style=protocol,
            test_mic=mic,
        )
        for protocol in protocols
        for mic in mics
    }
    dev_paths = {path for trials in dev_groups.values() for trial in trials for path in (trial.enroll_path, trial.test_path)}
    test_paths = set((root / "test/wav").glob("*.wav"))
    all_paths = tuple(sorted(dev_paths | test_paths))
    seed_caches = tuple((REPO_ROOT / value).resolve() for value in config.get("seed_caches", []))
    shard_dir = output_dir / "embedding_shards"
    embeddings = extract_embeddings_sharded(
        all_paths,
        model_name=str(config["model_name"]),
        shard_dir=shard_dir,
        seed_caches=seed_caches,
        shard_size=int(config["shard_size"]),
        workers=int(config["workers"]),
        device=str(config["device"]),
    )

    thresholds = {}
    dev_summary = {}
    dev_path = output_dir / "dev_calibration.csv"
    dev_handle, dev_writer = _writer(
        dev_path,
        ["protocol", "mic", "trials", "auc", "eer", "single_threshold", "low_reject_threshold", "high_accept_threshold", "dual_coverage", "dual_decided_accuracy"],
    )
    for protocol in protocols:
        thresholds[protocol] = {}
        dev_summary[protocol] = {}
        for mic in mics:
            trials = dev_groups[(protocol, mic)]
            scores = score_trials(trials, embeddings)
            labels = np.asarray([trial.label for trial in trials], dtype=np.int64)
            single = verification_metrics(scores, labels)
            dual = calibrate_dual_threshold(
                scores, labels, max_confident_error=float(config["max_confident_error"])
            )
            low = float(dual["low_reject_threshold"])
            high = float(dual["high_accept_threshold"])
            dual_metrics = dual_threshold_metrics(scores, labels, low=low, high=high)
            thresholds[protocol][mic] = {
                "single_threshold": float(single["eer_threshold"]),
                "low_reject_threshold": low,
                "high_accept_threshold": high,
            }
            dev_summary[protocol][mic] = {
                "single": single,
                "dual_calibration": dual,
                "dual": dual_metrics,
            }
            dev_writer.writerow(
                {
                    "protocol": protocol,
                    "mic": mic,
                    "trials": len(trials),
                    "auc": single["auc"],
                    "eer": single["eer"],
                    "single_threshold": single["eer_threshold"],
                    "low_reject_threshold": low,
                    "high_accept_threshold": high,
                    "dual_coverage": dual_metrics["decided_coverage"],
                    "dual_decided_accuracy": dual_metrics["decided_accuracy"],
                }
            )
    dev_handle.close()
    dev_path.with_suffix(dev_path.suffix + ".tmp").replace(dev_path)

    thresholds_path = output_dir / "locked_thresholds.json"
    thresholds_path.write_text(json.dumps(thresholds, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    scores_path = output_dir / "test_scores.csv"
    routes_path = output_dir / "gray_zone_routes.csv"
    score_fields = [
        "trial_id", "protocol", "mic", "enroll_ref", "test_ref", "enroll_speaker",
        "test_speaker", "official_label", "cosine_score", "low_threshold", "high_threshold", "decision",
    ]
    route_fields = score_fields + ["route_reason"]
    score_handle, score_writer = _writer(scores_path, score_fields)
    route_handle, route_writer = _writer(routes_path, route_fields)
    test_summary = {}
    all_scores, all_labels, all_single, all_low, all_high = [], [], [], [], []
    gray_count = 0
    for protocol in protocols:
        test_summary[protocol] = {}
        for mic in mics:
            trials = build_official_trials_for_mic(root / "test", protocol=protocol, mic=mic)
            scores = score_trials(trials, embeddings)
            labels = np.asarray([trial.label for trial in trials], dtype=np.int64)
            locked = thresholds[protocol][mic]
            single_threshold = float(locked["single_threshold"])
            low, high = float(locked["low_reject_threshold"]), float(locked["high_accept_threshold"])
            single = verification_metrics(scores, labels, threshold=single_threshold)
            dual = dual_threshold_metrics(scores, labels, low=low, high=high)
            test_summary[protocol][mic] = {"single": single, "dual": dual}
            for trial, score in zip(trials, scores, strict=True):
                decision = gate_decision(float(score), low=low, high=high)
                row = {
                    "trial_id": trial.trial_id,
                    "protocol": protocol,
                    "mic": mic,
                    "enroll_ref": trial.enroll_path.name,
                    "test_ref": trial.test_path.name,
                    "enroll_speaker": trial.enroll_speaker,
                    "test_speaker": trial.test_speaker,
                    "official_label": "target" if trial.label else "nontarget",
                    "cosine_score": float(score),
                    "low_threshold": low,
                    "high_threshold": high,
                    "decision": decision,
                }
                score_writer.writerow(row)
                if decision == "route":
                    route_writer.writerow({**row, "route_reason": "speaker_score_between_protocol_mic_thresholds"})
                    gray_count += 1
            all_scores.append(scores)
            all_labels.append(labels)
            all_single.append(np.full(scores.shape, single_threshold))
            all_low.append(np.full(scores.shape, low))
            all_high.append(np.full(scores.shape, high))
            print(f"scored {protocol} mic={mic} rows={len(trials)} gray={int(dual['route_rate'] * len(trials))}", flush=True)
    score_handle.close()
    route_handle.close()
    scores_path.with_suffix(scores_path.suffix + ".tmp").replace(scores_path)
    routes_path.with_suffix(routes_path.suffix + ".tmp").replace(routes_path)

    score_array = np.concatenate(all_scores)
    label_array = np.concatenate(all_labels)
    combined = {
        "ranking": verification_metrics(score_array, label_array),
        "single": conditioned_threshold_metrics(score_array, label_array, np.concatenate(all_single)),
        "dual": conditioned_dual_threshold_metrics(
            score_array, label_array, np.concatenate(all_low), np.concatenate(all_high)
        ),
    }
    summary = {
        "schema_version": FULL_SCHEMA_VERSION,
        "config": config,
        "policy": {
            "competition_data_used": False,
            "downloads_performed": False,
            "encoder_frozen": True,
            "threshold_source": "HI-MIA dev only, separately by protocol and microphone",
            "test_used_for_selection": False,
            "wildcard_expansion": "same mic ID substitutes every {} within one compact trial row",
            "gray_zone_action": "route to downstream difficult-sample handler; never force accept/reject",
        },
        "counts": {
            "microphones": len(mics),
            "unique_audio": len(all_paths),
            "dev_unique_audio": len(dev_paths),
            "test_unique_audio": len(test_paths),
            "dev_trials": sum(len(value) for value in dev_groups.values()),
            "test_trials": int(score_array.size),
            "gray_routes": gray_count,
        },
        "dev": dev_summary,
        "test": {"combined": combined, "by_protocol_mic": test_summary},
        "artifacts": {
            "embedding_shards": shard_inventory(shard_dir),
            "locked_thresholds.json": {"sha256": sha256_file(thresholds_path)},
            "dev_calibration.csv": {"sha256": sha256_file(dev_path)},
            "test_scores.csv": {"sha256": sha256_file(scores_path)},
            "gray_zone_routes.csv": {"sha256": sha256_file(routes_path)},
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "counts": summary["counts"], "combined": combined}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
