"""Feature and weighted-scaling helpers for lightweight SV calibration."""

from __future__ import annotations

from typing import Sequence

import numpy as np


FEATURE_NAMES = (
    "centroid_similarity",
    "individual_median",
    "individual_p25",
    "individual_max",
    "individual_std",
    "individual_range",
    "enrollment_pair_mean",
    "enrollment_pair_min",
    "log_speech_duration",
    "snr_proxy_db",
)


def _normalized_rows(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or not np.isfinite(matrix).all():
        raise ValueError("finite 2-D enrollment embeddings are required")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("zero-norm enrollment embedding")
    return matrix / norms


def calibration_features(
    enrollment_embeddings: np.ndarray,
    test_embedding: np.ndarray,
    *,
    speech_duration: float,
    snr_proxy_db: float,
) -> dict[str, float]:
    enrollment = _normalized_rows(enrollment_embeddings)
    test = np.asarray(test_embedding, dtype=np.float64).reshape(-1)
    if test.size != enrollment.shape[1] or not np.isfinite(test).all():
        raise ValueError("test embedding must be finite and aligned")
    test_norm = float(np.linalg.norm(test))
    if test_norm <= 1e-8:
        raise ValueError("zero-norm test embedding")
    test /= test_norm
    centroid = enrollment.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    individual = enrollment @ test
    pairwise = enrollment @ enrollment.T
    pair_values = pairwise[np.triu_indices(enrollment.shape[0], k=1)]
    values = {
        "centroid_similarity": float(centroid @ test),
        "individual_median": float(np.median(individual)),
        "individual_p25": float(np.percentile(individual, 25)),
        "individual_max": float(np.max(individual)),
        "individual_std": float(np.std(individual)),
        "individual_range": float(np.max(individual) - np.min(individual)),
        "enrollment_pair_mean": float(np.mean(pair_values)),
        "enrollment_pair_min": float(np.min(pair_values)),
        "log_speech_duration": float(np.log1p(max(float(speech_duration), 0.0))),
        "snr_proxy_db": float(snr_proxy_db),
    }
    if not np.isfinite(list(values.values())).all():
        raise ValueError("calibration features must be finite")
    return values


def weighted_standardizer(
    matrix: np.ndarray, weights: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(matrix, dtype=np.float64)
    weight = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values.ndim != 2 or values.shape[0] != weight.size or values.shape[0] == 0:
        raise ValueError("feature matrix and weights must align")
    if not np.isfinite(values).all() or not np.isfinite(weight).all() or np.any(weight <= 0):
        raise ValueError("finite features and positive weights are required")
    normalized = weight / weight.sum()
    mean = np.sum(values * normalized[:, None], axis=0)
    variance = np.sum((values - mean) ** 2 * normalized[:, None], axis=0)
    scale = np.sqrt(np.maximum(variance, 1e-12))
    return mean, scale


def apply_standardizer(
    matrix: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    return (values - np.asarray(mean, dtype=np.float64)) / np.asarray(scale, dtype=np.float64)
