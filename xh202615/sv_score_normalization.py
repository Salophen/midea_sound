"""Lightweight enrollment and cohort-normalization helpers for SV development."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def utterance_session(utterance_id: str) -> str:
    stamp = str(utterance_id).rsplit("_", 1)[-1]
    if len(stamp) < 8 or not stamp[:8].isdigit():
        raise ValueError(f"cannot parse session date from utterance: {utterance_id}")
    return stamp[:8]


def select_session_diverse(
    rows: Sequence[Mapping[str, str]], *, count: int, salt: str
) -> tuple[Mapping[str, str], ...]:
    """Round-robin deterministic utterances across recording dates."""
    if count <= 0:
        raise ValueError("count must be positive")
    by_session: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        by_session[utterance_session(row["utterance_id"])].append(row)
    if not by_session:
        raise ValueError("eligible enrollment rows are required")
    for session, values in by_session.items():
        values.sort(key=lambda row: (
            stable_hash(f"{salt}:{session}:{row['utterance_id']}"), row["utterance_id"]
        ))
    sessions = sorted(by_session, key=lambda value: (stable_hash(f"{salt}:session:{value}"), value))
    selected = []
    offset = 0
    while len(selected) < count:
        added = False
        for session in sessions:
            values = by_session[session]
            if offset < len(values):
                selected.append(values[offset])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        offset += 1
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} eligible enrollment rows for requested {count}")
    return tuple(selected)


def normalized_centroid(embeddings: np.ndarray) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise ValueError("finite 2-D embeddings are required")
    norms = np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
    centroid = (matrix / norms).mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-8:
        raise ValueError("centroid norm is zero")
    return (centroid / norm).astype(np.float32)


def trimmed_consistency_centroid(embeddings: np.ndarray, *, keep_fraction: float = 0.8) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if not 0.5 <= keep_fraction <= 1.0:
        raise ValueError("keep_fraction must be between 0.5 and 1")
    normalized = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
    consistency = (normalized @ normalized.T).mean(axis=1)
    keep = max(2, int(math.ceil(matrix.shape[0] * keep_fraction)))
    indices = np.argsort(consistency, kind="stable")[-keep:]
    return normalized_centroid(matrix[indices])


def session_balanced_centroid(
    embeddings: np.ndarray, sessions: Sequence[str]
) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.shape[0] != len(sessions):
        raise ValueError("embeddings and sessions must align")
    session_vectors = []
    for session in sorted(set(sessions)):
        indices = [index for index, value in enumerate(sessions) if value == session]
        session_vectors.append(normalized_centroid(matrix[indices]))
    return normalized_centroid(np.stack(session_vectors))


def cohort_normalized_scores(
    raw_score: float,
    test_embedding: np.ndarray,
    cohort_centroids: np.ndarray,
    *,
    top_k: int = 3,
) -> dict[str, float]:
    test = np.asarray(test_embedding, dtype=np.float64).reshape(-1)
    cohort = np.asarray(cohort_centroids, dtype=np.float64)
    if cohort.ndim != 2 or cohort.shape[1] != test.size or cohort.shape[0] < top_k:
        raise ValueError("cohort must contain enough aligned centroids")
    similarities = cohort @ test
    top = np.sort(similarities)[-top_k:]
    return {
        "raw": float(raw_score),
        "cohort_max_margin": float(raw_score - top[-1]),
        "cohort_top3_residual": float(raw_score - np.mean(top)),
        "cohort_max": float(top[-1]),
        "cohort_top3_mean": float(np.mean(top)),
    }
