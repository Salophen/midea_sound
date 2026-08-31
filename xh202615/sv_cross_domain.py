"""Pure helpers for cross-domain speaker-verification diagnosis."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def sliding_window_spans(
    sample_count: int,
    *,
    sample_rate: int = 16_000,
    window_seconds: float = 1.5,
    hop_seconds: float = 0.75,
    minimum_window_seconds: float = 0.5,
) -> tuple[tuple[int, int], ...]:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if window_seconds <= 0 or hop_seconds <= 0 or minimum_window_seconds <= 0:
        raise ValueError("window durations must be positive")
    window = int(round(window_seconds * sample_rate))
    hop = int(round(hop_seconds * sample_rate))
    minimum = int(round(minimum_window_seconds * sample_rate))
    if sample_count <= window:
        if sample_count < minimum:
            return ()
        return ((0, sample_count),)
    starts = list(range(0, sample_count - window + 1, hop))
    final_start = sample_count - window
    if starts[-1] != final_start:
        starts.append(final_start)
    return tuple((start, start + window) for start in starts)


def energy_vad_features(audio: np.ndarray, *, sample_rate: int = 16_000) -> dict[str, object]:
    """Deterministic energy-VAD and SNR proxy using observable waveform data."""
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("audio must be non-empty and finite")
    frame = int(round(0.025 * sample_rate))
    hop = int(round(0.010 * sample_rate))
    starts = np.arange(0, max(values.size - frame + 1, 1), hop, dtype=np.int64)
    if starts.size == 0:
        starts = np.asarray([0], dtype=np.int64)
    rms = []
    centers = []
    for start in starts:
        chunk = values[int(start): int(start) + frame]
        if chunk.size < frame:
            chunk = np.pad(chunk, (0, frame - chunk.size))
        rms.append(math.sqrt(float(np.mean(np.square(chunk, dtype=np.float64))) + 1e-12))
        centers.append((float(start) + frame / 2.0) / sample_rate)
    db = 20.0 * np.log10(np.maximum(np.asarray(rms), 1e-8))
    noise_floor = float(np.quantile(db, 0.10))
    speech_level = float(np.quantile(db, 0.90))
    threshold = max(noise_floor + 10.0, -45.0)
    speech = db >= threshold
    duration = values.size / sample_rate
    speech_duration = min(duration, float(speech.sum()) * hop / sample_rate)
    return {
        "frame_centers": np.asarray(centers, dtype=np.float64),
        "speech_mask": speech,
        "speech_duration": speech_duration,
        "vad_coverage": float(np.mean(speech)),
        "snr_proxy_db": speech_level - noise_floor,
        "energy_vad_threshold_dbfs": threshold,
    }


def window_vad_coverages(
    spans: Sequence[tuple[int, int]],
    vad: Mapping[str, object],
    *,
    sample_rate: int = 16_000,
) -> np.ndarray:
    centers = np.asarray(vad["frame_centers"], dtype=np.float64)
    speech = np.asarray(vad["speech_mask"], dtype=bool)
    result = []
    for start, stop in spans:
        mask = (centers >= start / sample_rate) & (centers < stop / sample_rate)
        result.append(float(np.mean(speech[mask])) if np.any(mask) else 0.0)
    return np.asarray(result, dtype=np.float64)


def robust_topk_mean(values: Sequence[float], *, top_k: int = 3) -> float:
    """Top-k mean with the largest value winsorized to the second largest."""
    array = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    if array.size == 0:
        raise ValueError("window scores are required")
    selected = array[: min(top_k, array.size)].copy()
    if selected.size >= 2:
        selected[0] = selected[1]
    return float(np.mean(selected))


def window_score_statistics(scores: Sequence[float], *, top_k: int = 3) -> dict[str, float]:
    array = np.asarray(scores, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("finite window scores are required")
    return {
        "window_max": float(np.max(array)),
        "window_mean": float(np.mean(array)),
        "window_median": float(np.median(array)),
        "window_p25": float(np.quantile(array, 0.25)),
        "window_std": float(np.std(array)),
        "window_topk_robust_mean": robust_topk_mean(array, top_k=top_k),
    }


def binary_metrics(scores: Sequence[float], labels: Sequence[int], threshold: float) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or truth.shape != values.shape:
        raise ValueError("scores and labels must be aligned")
    positive = truth == 1
    negative = truth == 0
    if not np.any(positive) or not np.any(negative):
        raise ValueError("both classes are required")
    accepted = values >= float(threshold)
    return {
        "count": int(values.size),
        "threshold": float(threshold),
        "far": float(np.mean(accepted[negative])),
        "frr": float(np.mean(~accepted[positive])),
        "coverage": 1.0,
        "accuracy": float(np.mean(accepted == positive)),
    }


def roc_det_rows(
    scores: Sequence[float], labels: Sequence[int], *, max_points: int = 401
) -> tuple[dict[str, float], ...]:
    values = np.asarray(scores, dtype=np.float64)
    unique = np.unique(values)
    if unique.size > max_points - 2:
        indices = np.linspace(0, unique.size - 1, max_points - 2).astype(int)
        unique = np.unique(unique[indices])
    thresholds = np.r_[np.nextafter(unique[0], -np.inf), unique, np.nextafter(unique[-1], np.inf)]
    rows = []
    for threshold in thresholds:
        metrics = binary_metrics(values, labels, float(threshold))
        rows.append(
            {
                **metrics,
                "tpr": 1.0 - metrics["frr"],
                "fnr": metrics["frr"],
                "fpr": metrics["far"],
            }
        )
    return tuple(rows)


def distribution_summary(scores: Sequence[float]) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    quantiles = np.quantile(values, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        **{name: float(value) for name, value in zip(
            ("p01", "p05", "p25", "p50", "p75", "p95", "p99"), quantiles, strict=True
        )},
    }
