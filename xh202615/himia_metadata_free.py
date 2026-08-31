"""Metadata-free speaker-gate helpers using observable audio quality and cohort scores."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import soundfile as sf

from .himia_sv import calibrate_dual_threshold_ucb


def audio_quality_features(path: Path) -> Mapping[str, float]:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if int(rate) != 16000:
        raise ValueError(f"expected 16 kHz audio: {path}")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError(f"invalid audio: {path}")
    frame = 400
    count = max(1, math.ceil(mono.size / frame))
    padded = np.pad(mono, (0, count * frame - mono.size))
    framed = padded.reshape(count, frame)
    frame_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1) + 1e-12)
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64)) + 1e-12))
    peak = float(np.max(np.abs(mono)))
    floor, ceiling = np.quantile(frame_rms, [0.1, 0.9])
    return {
        "duration_seconds": mono.size / 16000.0,
        "rms_dbfs": 20.0 * math.log10(max(rms, 1e-8)),
        "dynamic_range_db": 20.0 * math.log10(max(float(ceiling), 1e-8) / max(float(floor), 1e-8)),
        "silence_fraction": float(np.mean(frame_rms < max(float(ceiling) * 0.0316228, 1e-6))),
        "clipping_fraction": float(np.mean(np.abs(mono) >= 0.99)),
        "peak": peak,
    }


def quality_cuts(features: Sequence[Mapping[str, float]]) -> Mapping[str, float]:
    if not features:
        raise ValueError("quality features are required")
    return {
        "rms_dbfs": float(np.median([row["rms_dbfs"] for row in features])),
        "dynamic_range_db": float(np.median([row["dynamic_range_db"] for row in features])),
    }


def quality_bin(feature: Mapping[str, float], cuts: Mapping[str, float]) -> str:
    energy = "low_energy" if feature["rms_dbfs"] < cuts["rms_dbfs"] else "high_energy"
    dynamics = (
        "low_dynamics"
        if feature["dynamic_range_db"] < cuts["dynamic_range_db"]
        else "high_dynamics"
    )
    return f"{energy}:{dynamics}"


def adaptive_snorm_scores(
    raw_scores: np.ndarray,
    enrollment_cohort_scores: np.ndarray,
    test_cohort_scores: np.ndarray,
    *,
    top_k: int = 10,
) -> np.ndarray:
    """Symmetric adaptive score normalization from top-k cohort similarities."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    enroll = np.asarray(enrollment_cohort_scores, dtype=np.float64)
    test = np.asarray(test_cohort_scores, dtype=np.float64)
    if enroll.ndim != 2 or test.ndim != 2 or enroll.shape != test.shape or enroll.shape[0] != raw.size:
        raise ValueError("raw and cohort score arrays must align")
    if not 2 <= top_k <= enroll.shape[1]:
        raise ValueError("top_k must be between 2 and cohort size")
    enroll_top = np.partition(enroll, -top_k, axis=1)[:, -top_k:]
    test_top = np.partition(test, -top_k, axis=1)[:, -top_k:]
    enroll_std = np.maximum(enroll_top.std(axis=1), 1e-6)
    test_std = np.maximum(test_top.std(axis=1), 1e-6)
    return 0.5 * (
        (raw - enroll_top.mean(axis=1)) / enroll_std
        + (raw - test_top.mean(axis=1)) / test_std
    )


def fit_metadata_free_gate(
    scores: Sequence[float],
    labels: Sequence[int],
    feature_rows: Sequence[Mapping[str, float]],
    *,
    quality_conditioned: bool,
    max_confident_error: float,
    confidence: float,
) -> Mapping[str, object]:
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    if score_array.size != len(feature_rows) or label_array.shape != score_array.shape:
        raise ValueError("scores, labels and quality features must align")
    cuts = quality_cuts(feature_rows) if quality_conditioned else {}
    bins = (
        np.asarray([quality_bin(row, cuts) for row in feature_rows])
        if quality_conditioned
        else np.asarray(["global"] * score_array.size)
    )
    thresholds = {}
    for name in sorted(set(bins.tolist())):
        mask = bins == name
        thresholds[name] = dict(
            calibrate_dual_threshold_ucb(
                score_array[mask],
                label_array[mask],
                max_confident_error=max_confident_error,
                confidence=confidence,
            )
        )
    return {"quality_conditioned": quality_conditioned, "quality_cuts": cuts, "thresholds": thresholds}


def apply_metadata_free_gate(
    model: Mapping[str, object], feature_rows: Sequence[Mapping[str, float]]
) -> tuple[np.ndarray, np.ndarray]:
    conditioned = bool(model["quality_conditioned"])
    cuts = model["quality_cuts"]
    bins = [quality_bin(row, cuts) if conditioned else "global" for row in feature_rows]
    low = np.asarray([model["thresholds"][name]["low_reject_threshold"] for name in bins])
    high = np.asarray([model["thresholds"][name]["high_accept_threshold"] for name in bins])
    return low, high
