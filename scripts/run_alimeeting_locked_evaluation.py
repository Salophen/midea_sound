#!/usr/bin/env python3
"""Run the one-shot frozen AliMeeting SV evaluation after explicit approval."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_metadata_free import apply_metadata_free_gate
from xh202615.himia_sv_full import gate_decision
from xh202615.speaker_score import build_wespeaker_encoder


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty evaluation artifact: {path}")
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_segment(path: Path, start: float, end: float, channel: int) -> np.ndarray:
    with sf.SoundFile(path) as handle:
        first = int(round(start * handle.samplerate))
        last = int(round(end * handle.samplerate))
        handle.seek(first)
        audio = handle.read(last - first, dtype="float32", always_2d=True)
    if not 0 <= channel < audio.shape[1]:
        raise ValueError(f"invalid channel {channel}: {path}")
    values = np.ascontiguousarray(audio[:, channel])
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"invalid evaluation segment: {path}:{start}-{end}:ch{channel}")
    return values


def _quality(audio: np.ndarray) -> dict[str, float]:
    frame = 400
    count = max(1, math.ceil(audio.size / frame))
    padded = np.pad(audio, (0, count * frame - audio.size))
    framed = padded.reshape(count, frame)
    frame_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1) + 1e-12)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))
    floor, ceiling = np.quantile(frame_rms, [0.1, 0.9])
    return {
        "duration_seconds": audio.size / 16000.0,
        "rms_dbfs": 20.0 * math.log10(max(rms, 1e-8)),
        "dynamic_range_db": 20.0 * math.log10(max(float(ceiling), 1e-8) / max(float(floor), 1e-8)),
        "silence_fraction": float(np.mean(frame_rms < max(float(ceiling) * 0.0316228, 1e-6))),
        "clipping_fraction": float(np.mean(np.abs(audio) >= 0.99)),
        "peak": float(np.max(np.abs(audio))),
    }


def _eer(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    thresholds = np.r_[np.inf, np.unique(score_array)[::-1], -np.inf]
    best = None
    for threshold in thresholds:
        accepted = score_array >= threshold
        far = float(np.mean(accepted[label_array == 0]))
        frr = float(np.mean(~accepted[label_array == 1]))
        candidate = (abs(far - frr), 0.5 * (far + frr))
        if best is None or candidate < best:
            best = candidate
    return best[1]


def _metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    labels = np.asarray([int(row["label_value"]) for row in rows])
    scores = np.asarray([float(row["score"]) for row in rows])
    low = np.asarray([float(row["low_threshold"]) for row in rows])
    high = np.asarray([float(row["high_threshold"]) for row in rows])
    midpoint = 0.5 * (low + high)
    positive = labels == 1
    negative = ~positive
    accepted = scores >= high
    rejected = scores <= low
    decided = accepted | rejected
    binary_accept = scores >= midpoint
    return {
        "count": len(rows),
        "target_n": int(np.sum(positive)),
        "impostor_n": int(np.sum(negative)),
        "far": float(np.mean(binary_accept[negative])) if np.any(negative) else None,
        "frr": float(np.mean(~binary_accept[positive])) if np.any(positive) else None,
        "cfar": float(np.mean(accepted[negative])) if np.any(negative) else None,
        "cfrr": float(np.mean(rejected[positive])) if np.any(positive) else None,
        "coverage": float(np.mean(decided)),
        "route_rate": float(np.mean(~decided)),
        "eer": _eer(scores.tolist(), labels.tolist()),
    }


def _passes(metrics: dict[str, object], limits: dict[str, float]) -> bool:
    return (
        metrics["cfar"] is not None
        and metrics["cfrr"] is not None
        and metrics["cfar"] <= limits["confident_far_max"]
        and metrics["cfrr"] <= limits["confident_frr_max"]
        and metrics["coverage"] >= limits["decided_coverage_min"]
    )


def _verify_pre_evaluation(output_dir: Path) -> None:
    validation = json.loads((output_dir / "pre_evaluation_validation.json").read_text(encoding="utf-8"))
    if validation.get("status") != "PRE_EVALUATION_PASS":
        raise ValueError("pre-evaluation validation has not passed")
    seal_path = output_dir / "freeze/freeze_seal.json"
    if sha256_file(seal_path) != validation.get("freeze_seal_sha256"):
        raise ValueError("pre-evaluation validation does not bind the current freeze seal")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    for relative, expected in seal["sealed_files"].items():
        path = REPO_ROOT / relative
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"frozen input changed: {relative}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/alimeeting_fresh_holdout_v1.json")
    parser.add_argument("--confirm-locked-evaluation", action="store_true")
    args = parser.parse_args(argv)
    if not args.confirm_locked_evaluation:
        raise SystemExit(
            "locked evaluation is disabled until the user approves STEP 10; "
            "rerun with --confirm-locked-evaluation only after PRE_EVALUATION_PASS"
        )
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output_dir = REPO_ROOT / config["output_dir"]
    _verify_pre_evaluation(output_dir)
    evaluation_dir = output_dir / "evaluation"
    if (evaluation_dir / "metrics.json").exists():
        raise ValueError("locked evaluation has already been completed")
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    manifest_dir = REPO_ROOT / config["manifest_dir"]
    enrollment_rows = _rows(manifest_dir / "enrollment_manifest.csv")
    trial_rows = _rows(manifest_dir / "target_trials.csv") + _rows(manifest_dir / "impostor_trials.csv")
    encoder = build_wespeaker_encoder(config["model"]["name"], torch.device("cpu"))

    embeddings: dict[str, np.ndarray] = {}
    enrollment_by_owner: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in enrollment_rows:
        identity = row["enrollment_id"]
        if identity not in embeddings:
            audio = _load_segment(
                REPO_ROOT / row["near_path"], float(row["start"]), float(row["end"]), 0
            )
            vector = encoder.embed_audio(audio)
            embeddings[identity] = vector / max(float(np.linalg.norm(vector)), 1e-8)
        enrollment_by_owner[row["owner_id"]].append(embeddings[identity])
    centroids = {}
    for owner, values in enrollment_by_owner.items():
        centroid = np.mean(np.stack(values), axis=0)
        centroids[owner] = centroid / max(float(np.linalg.norm(centroid)), 1e-8)

    test_rows = {}
    test_embeddings = {}
    quality = {}
    for row in trial_rows:
        test_id = row["test_id"]
        if test_id in test_embeddings:
            continue
        audio = _load_segment(
            REPO_ROOT / row["far_path"], float(row["start"]), float(row["end"]), int(row["channel"])
        )
        vector = encoder.embed_audio(audio)
        test_embeddings[test_id] = vector / max(float(np.linalg.norm(vector)), 1e-8)
        quality[test_id] = _quality(audio)
        test_rows[test_id] = row

    official_gate = json.loads((REPO_ROOT / config["systems"]["CURRENT_OFFICIAL_GATE"]["locked_gate"]).read_text())
    challenger = json.loads((REPO_ROOT / config["systems"]["diverse5_mean_raw"]["locked_candidate"]).read_text())
    challenger_low = float(challenger["calibration"]["low_reject_threshold"])
    challenger_high = float(challenger["calibration"]["high_accept_threshold"])
    scored = []
    for row in trial_rows:
        score = float(np.dot(centroids[row["owner_id"]], test_embeddings[row["test_id"]]))
        official_low, official_high = apply_metadata_free_gate(official_gate, [quality[row["test_id"]]])
        for system, low, high in (
            ("CURRENT_OFFICIAL_GATE", float(official_low[0]), float(official_high[0])),
            ("diverse5_mean_raw", challenger_low, challenger_high),
        ):
            duration = float(row["duration"])
            duration_bin = "short" if duration < 3.0 else "medium" if duration < 8.0 else "long"
            scored.append({
                **row,
                "system": system,
                "label_value": 1 if row["label"] == "target" else 0,
                "score": score,
                "low_threshold": low,
                "high_threshold": high,
                "decision": gate_decision(score, low=low, high=high),
                "duration_bin": duration_bin,
                **quality[row["test_id"]],
            })

    limits = config["acceptance"]
    systems = ("CURRENT_OFFICIAL_GATE", "diverse5_mean_raw")
    overall = {}
    by_channel = {}
    by_meeting = {}
    decisions = {}
    for system in systems:
        system_rows = [row for row in scored if row["system"] == system]
        overall[system] = _metrics(system_rows)
        by_channel[system] = {
            str(channel): _metrics([row for row in system_rows if int(row["channel"]) == channel])
            for channel in config["channel_policy"]["channels"]
        }
        by_meeting[system] = {
            meeting: _metrics([row for row in system_rows if row["meeting_id"] == meeting])
            for meeting in sorted({row["meeting_id"] for row in system_rows})
        }
        if not _passes(overall[system], limits):
            decisions[system] = "FAIL"
        elif all(_passes(value, limits) for value in by_channel[system].values()) and all(
            _passes(value, limits) for value in by_meeting[system].values()
        ):
            decisions[system] = "PASS"
        else:
            decisions[system] = "PARTIAL_PASS"

    condition_rows = []
    channel_rows = []
    meeting_rows = []
    speaker_rows = []
    for system in systems:
        system_rows = [row for row in scored if row["system"] == system]
        for name, subset in (
            ("near_to_far", system_rows),
            *[(value, [row for row in system_rows if row["duration_bin"] == value]) for value in ("short", "medium", "long")],
        ):
            condition_rows.append({"system": system, "condition": name, **_metrics(subset)})
        for channel, values in by_channel[system].items():
            channel_rows.append({"system": system, "channel": channel, **values})
        for meeting, values in by_meeting[system].items():
            meeting_rows.append({"system": system, "meeting_id": meeting, **values})
        for owner in sorted({row["owner_id"] for row in system_rows}):
            speaker_rows.append({
                "system": system, "group_kind": "owner", "speaker_id": owner,
                **_metrics([row for row in system_rows if row["owner_id"] == owner]),
            })
        for speaker in sorted({row["test_speaker_id"] for row in system_rows}):
            speaker_rows.append({
                "system": system, "group_kind": "test_speaker", "speaker_id": speaker,
                **_metrics([row for row in system_rows if row["test_speaker_id"] == speaker]),
            })

    distribution_rows = [{
        key: row[key] for key in (
            "system", "trial_id", "owner_id", "test_id", "source_group_id", "test_speaker_id",
            "label", "meeting_id", "channel", "duration", "duration_bin", "score",
            "low_threshold", "high_threshold", "decision", "rms_dbfs", "dynamic_range_db",
        )
    } for row in scored]
    errors = [row for row in distribution_rows if (
        row["label"] == "impostor" and row["decision"] == "accept"
    ) or (
        row["label"] == "target" and row["decision"] == "reject"
    )]
    _write_csv(evaluation_dir / "condition_metrics.csv", condition_rows)
    _write_csv(evaluation_dir / "speaker_metrics.csv", speaker_rows)
    _write_csv(evaluation_dir / "meeting_metrics.csv", meeting_rows)
    _write_csv(evaluation_dir / "channel_metrics.csv", channel_rows)
    _write_csv(evaluation_dir / "score_distribution.csv", distribution_rows)
    _write_csv(evaluation_dir / "errors.csv", errors or [{
        "system": "", "trial_id": "", "owner_id": "", "test_id": "", "source_group_id": "",
        "test_speaker_id": "", "label": "", "meeting_id": "", "channel": "", "duration": "",
        "duration_bin": "", "score": "", "low_threshold": "", "high_threshold": "",
        "decision": "", "rms_dbfs": "", "dynamic_range_db": "",
    }])
    metrics = {
        "schema_version": "alimeeting_locked_evaluation_v1",
        "status": decisions,
        "overall": overall,
        "by_channel": by_channel,
        "by_meeting": by_meeting,
        "counts": {
            "target_trials": sum(row["label"] == "target" for row in trial_rows),
            "impostor_trials": sum(row["label"] == "impostor" for row in trial_rows),
            "unique_test_channel_segments": len(test_embeddings),
        },
        "policy": config["decision_policy"],
        "fresh_holdout_used_for_tuning": False,
        "main_inference_modified": False,
        "secondary_resolver_unlock_allowed": False,
        "secondary_resolver_next_step_allowed": decisions["CURRENT_OFFICIAL_GATE"] == "PASS",
    }
    (evaluation_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = f"""# AliMeeting final locked evaluation

This file was generated by the one-shot frozen evaluation. No thresholds, speakers, segments, channels, VAD, calibration, or models were changed using AliMeeting results.

- CURRENT_OFFICIAL_GATE: `{decisions['CURRENT_OFFICIAL_GATE']}`
- diverse5_mean_raw: `{decisions['diverse5_mean_raw']}`
- Main Overall=0.81 system modified: `NO`

See `metrics.json` and the CSV breakdowns for the full evidence.
"""
    (output_dir / "FINAL_LOCKED_EVALUATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": decisions, "metrics": str(evaluation_dir / "metrics.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
