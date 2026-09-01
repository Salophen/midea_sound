"""Helpers for leakage-safe cross-device/view SV metric development."""

from __future__ import annotations

from typing import Mapping

import numpy as np


def himia_capture_slot(metadata: Mapping[str, str]) -> int:
    """Return the synchronized capture slot inside an 80-file microphone block."""
    utterance = int(metadata["utterance"])
    if utterance <= 0:
        raise ValueError("HI-MIA utterance index must be positive")
    slot = (utterance - 1) % 80 + 1
    expected_speed = "F" if 21 <= slot <= 40 else "S" if 41 <= slot <= 60 else "N"
    if metadata["speed"] != expected_speed:
        raise ValueError(
            f"HI-MIA speed/slot mismatch: {metadata['speed']} at local slot {slot}"
        )
    return slot


def cross_view_weights(rows: list[Mapping[str, object]]) -> tuple[float, ...]:
    """Balance dataset, speaker, distance stratum, capture and acoustic view."""
    if not rows:
        raise ValueError("cross-view rows are required")
    datasets = sorted({str(row["dataset"]) for row in rows})
    speakers = {
        dataset: sorted({str(row["speaker_id"]) for row in rows if row["dataset"] == dataset})
        for dataset in datasets
    }
    strata: dict[tuple[str, str], set[str]] = {}
    groups: dict[tuple[str, str, str], set[str]] = {}
    views: dict[tuple[str, str, str, str], int] = {}
    for row in rows:
        dataset = str(row["dataset"])
        speaker = str(row["speaker_id"])
        stratum = str(row["stratum"])
        group = str(row["source_group_id"])
        strata.setdefault((dataset, speaker), set()).add(stratum)
        groups.setdefault((dataset, speaker, stratum), set()).add(group)
        key = (dataset, speaker, stratum, group)
        views[key] = views.get(key, 0) + 1
    weights = []
    for row in rows:
        dataset = str(row["dataset"])
        speaker = str(row["speaker_id"])
        stratum = str(row["stratum"])
        group = str(row["source_group_id"])
        key = (dataset, speaker, stratum, group)
        weights.append(
            1.0 / len(datasets)
            / len(speakers[dataset])
            / len(strata[(dataset, speaker)])
            / len(groups[(dataset, speaker, stratum)])
            / views[key]
        )
    return tuple(weights)


def apply_low_rank_projection(
    embeddings: np.ndarray, left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """Apply x -> normalize(x + (x @ right) @ left.T)."""
    values = np.asarray(embeddings, dtype=np.float64)
    left_matrix = np.asarray(left, dtype=np.float64)
    right_matrix = np.asarray(right, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if (
        left_matrix.ndim != 2
        or right_matrix.shape != left_matrix.shape
        or values.shape[1] != left_matrix.shape[0]
    ):
        raise ValueError("low-rank projection shapes do not align")
    projected = values + (values @ right_matrix) @ left_matrix.T
    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    if np.any(norms <= 1e-8) or not np.isfinite(projected).all():
        raise ValueError("invalid projected embedding")
    return projected / norms


def apply_bounded_low_rank_projection(
    embeddings: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    *,
    residual_scale: float,
) -> np.ndarray:
    """Apply a low-rank residual with a per-embedding bounded magnitude."""
    if not 0.0 < residual_scale <= 0.1:
        raise ValueError("bounded residual_scale must be in (0, 0.1]")
    values = np.asarray(embeddings, dtype=np.float64)
    left_matrix = np.asarray(left, dtype=np.float64)
    right_matrix = np.asarray(right, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if (
        left_matrix.ndim != 2
        or right_matrix.shape != left_matrix.shape
        or values.shape[1] != left_matrix.shape[0]
    ):
        raise ValueError("bounded low-rank projection shapes do not align")
    base = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    residual = (base @ right_matrix) @ left_matrix.T
    residual_norm = np.linalg.norm(residual, axis=1, keepdims=True)
    direction = residual / np.maximum(residual_norm, 1e-8)
    projected = base + residual_scale * direction
    return projected / np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-8)
