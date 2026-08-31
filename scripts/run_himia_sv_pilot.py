#!/usr/bin/env python3
"""Run an offline, frozen-encoder HI-MIA speaker-verification pilot."""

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
    SCHEMA_VERSION,
    build_dev_trials,
    build_test_trial_slice,
    calibrate_dual_threshold,
    conditioned_dual_threshold_metrics,
    conditioned_threshold_metrics,
    config_digest,
    dual_threshold_metrics,
    extract_embeddings,
    score_trials,
    trial_rows,
    unique_audio_paths,
    verification_metrics,
)


def _write_csv(path: Path, rows) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"no rows for {path}")
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(materialized[0]))
        writer.writeheader()
        writer.writerows(materialized)
    temp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/himia_sv_pilot_v1.json")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output/public_himia_sv_v1")
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected HI-MIA SV config schema")
    raw_root = (REPO_ROOT / config["hi_mia_root"]).resolve(strict=True)
    allowed_root = (REPO_ROOT / "data/raw_public/hi_mia").resolve(strict=True)
    if raw_root != allowed_root:
        raise ValueError("HI-MIA root must be data/raw_public/hi_mia")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    allowed_output = (REPO_ROOT / "output").resolve(strict=True)
    output_dir.relative_to(allowed_output)

    calibration_mode = str(config.get("calibration_mode", "global_mixed"))
    if calibration_mode == "global_mixed":
        dev_trials_by_protocol = {
            "global": build_dev_trials(
                raw_root / "dev/SPEECHDATA/wav",
                tests_per_speaker=int(config["dev_tests_per_speaker"]),
            )
        }
    elif calibration_mode == "protocol_matched":
        dev_trials_by_protocol = {
            protocol: build_dev_trials(
                raw_root / "dev/SPEECHDATA/wav",
                tests_per_speaker=int(config["dev_tests_per_speaker"]),
                protocol_style=protocol,
            )
            for protocol in config["test_protocols"]
        }
    else:
        raise ValueError("unsupported calibration_mode")
    dev_trials = tuple(trial for rows in dev_trials_by_protocol.values() for trial in rows)
    test_trials = build_test_trial_slice(
        raw_root / "test",
        protocols=tuple(config["test_protocols"]),
        per_label=int(config["test_pairs_per_label_per_protocol"]),
        wildcard_mic=str(config["wildcard_mic"]),
    )
    all_paths = unique_audio_paths((*dev_trials, *test_trials))
    cache_path = output_dir / "embeddings.npz"
    if not args.reuse_cache and cache_path.exists():
        cache_path.unlink()
    embeddings = extract_embeddings(
        all_paths,
        model_name=str(config["model_name"]),
        cache_path=cache_path,
        device=str(config["device"]),
    )
    dev_scores = score_trials(dev_trials, embeddings)
    test_scores = score_trials(test_trials, embeddings)
    dev_labels = np.asarray([trial.label for trial in dev_trials])
    test_labels = np.asarray([trial.label for trial in test_trials])

    dev_score_offset = 0
    calibrations = {}
    for key, protocol_trials in dev_trials_by_protocol.items():
        count = len(protocol_trials)
        protocol_scores = dev_scores[dev_score_offset : dev_score_offset + count]
        protocol_labels = dev_labels[dev_score_offset : dev_score_offset + count]
        baseline = verification_metrics(protocol_scores, protocol_labels)
        dual = calibrate_dual_threshold(
            protocol_scores,
            protocol_labels,
            max_confident_error=float(config["max_confident_error"]),
        )
        calibrations[key] = {
            "single_threshold": baseline,
            "dual_threshold_calibration": dual,
            "dual_threshold": dual_threshold_metrics(
                protocol_scores,
                protocol_labels,
                low=float(dual["low_reject_threshold"]),
                high=float(dual["high_accept_threshold"]),
            ),
        }
        dev_score_offset += count

    def calibration_for(protocol: str):
        return calibrations["global" if calibration_mode == "global_mixed" else protocol]

    test_by_protocol = {}
    applied_single = np.empty_like(test_scores)
    applied_low = np.empty_like(test_scores)
    applied_high = np.empty_like(test_scores)
    for protocol in config["test_protocols"]:
        indices = np.asarray([trial.protocol == protocol for trial in test_trials])
        calibration = calibration_for(protocol)
        locked_threshold = float(calibration["single_threshold"]["eer_threshold"])
        dual = calibration["dual_threshold_calibration"]
        low = float(dual["low_reject_threshold"])
        high = float(dual["high_accept_threshold"])
        applied_single[indices] = locked_threshold
        applied_low[indices] = low
        applied_high[indices] = high
        test_by_protocol[protocol] = {
            "single_threshold": verification_metrics(
                test_scores[indices], test_labels[indices], threshold=locked_threshold
            ),
            "dual_threshold": dual_threshold_metrics(
                test_scores[indices], test_labels[indices], low=low, high=high
            ),
        }

    dev_csv = output_dir / "dev_scores.csv"
    test_csv = output_dir / "test_scores.csv"
    _write_csv(dev_csv, trial_rows(dev_trials, dev_scores))
    _write_csv(test_csv, trial_rows(test_trials, test_scores))
    summary = {
        "schema_version": SCHEMA_VERSION,
        "config": config,
        "config_sha256": config_digest(config),
        "policy": {
            "encoder_frozen": True,
            "offline_only": True,
            "downloads_performed": False,
            "competition_data_used": False,
            "threshold_source": "HI-MIA dev calibration pairs only",
            "test_used_for_selection": False,
            "test_slice_note": "deterministic balanced slice of official rows; wildcard uses one fixed mic, not the full 16-channel protocol",
        },
        "counts": {
            "unique_audio": len(all_paths),
            "dev_trials": len(dev_trials),
            "test_trials": len(test_trials),
        },
        "dev": calibrations,
        "locked": {
            protocol: {
                "single_threshold": float(calibration_for(protocol)["single_threshold"]["eer_threshold"]),
                "low_reject_threshold": float(calibration_for(protocol)["dual_threshold_calibration"]["low_reject_threshold"]),
                "high_accept_threshold": float(calibration_for(protocol)["dual_threshold_calibration"]["high_accept_threshold"]),
            }
            for protocol in config["test_protocols"]
        },
        "test": {
            "combined": {
                "ranking": verification_metrics(test_scores, test_labels),
                "single_threshold": conditioned_threshold_metrics(test_scores, test_labels, applied_single),
                "dual_threshold": conditioned_dual_threshold_metrics(
                    test_scores, test_labels, applied_low, applied_high
                ),
            },
            "by_protocol": test_by_protocol,
        },
        "artifacts": {
            "dev_scores.csv": {"sha256": _sha256(dev_csv)},
            "test_scores.csv": {"sha256": _sha256(test_csv)},
        },
    }
    summary_path = output_dir / "summary.json"
    temp = summary_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(summary_path)
    print(
        json.dumps(
            {
                "summary": str(summary_path),
                "dev_eer": {
                    key: value["single_threshold"]["eer"] for key, value in summary["dev"].items()
                },
                "test_eer": summary["test"]["combined"]["ranking"]["eer"],
                "test_far_locked": summary["test"]["combined"]["single_threshold"]["false_accept_rate"],
                "test_frr_locked": summary["test"]["combined"]["single_threshold"]["false_reject_rate"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
