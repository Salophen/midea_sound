"""Wake-command speaker-similarity sequence features (R13 E5).

The R12 gate only saw *enrollment-conditioned cosines of the TSE stage*
(``enhanced_cosine`` / ``mixture_cosine`` / ``max_cosine``) — pooled scalars
over the whole (enhanced) command utterance.  Those were built to detect
"the enhanced stream still contains the enrolled wake speaker", not "does the
person issuing the command sound like the person who woke the device".

This module adds the missing second view: the wake clip and the raw command
clip are embedded with the same frozen WeSpeaker encoder used for TSE, and the
command is additionally split into equal-length chunks whose similarities to
the wake embedding form a short *sequence*.  The hypothesis behind the R12
error decomposition is that falsely-rejected positives are far-field /
multi-speaker commands whose similarity profile differs from clean negatives
sitting in the same gate-score band; sequence statistics (min / slope /
spread) capture commands that start enrolled-sounding and drift away, which a
single pooled cosine averages away.

The encoder is injected (the :class:`xh202615.speaker_score.SpeakerEncoder`
protocol), so aggregation is fully unit-testable; live callers pass the same
frozen WeSpeaker instance that TSE already holds, adding no new weights to the
submission image.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .speaker_score import SAMPLE_RATE, cosine_similarity

SPEAKER_SEQ_FIELDS: tuple[str, ...] = (
    "wake_command_sim",
    "chunk_sim_mean",
    "chunk_sim_std",
    "chunk_sim_min",
    "chunk_sim_max",
    "chunk_sim_topk_mean",
    "chunk_sim_slope",
    "n_chunks",
)
_TOP_K = 3


def _chunk_spans(n_samples: int, *, chunk_sec: float, max_chunks: int, min_chunk_sec: float) -> list[tuple[int, int]]:
    """Equal-length non-overlapping spans of ~``chunk_sec`` (tail folded in)."""

    if chunk_sec <= 0.0 or max_chunks < 1 or min_chunk_sec <= 0.0:
        raise ValueError("chunk_sec/min_chunk_sec must be positive and max_chunks >= 1")
    min_samples = int(min_chunk_sec * SAMPLE_RATE)
    chunk_len = int(chunk_sec * SAMPLE_RATE)
    if chunk_len < 1:
        raise ValueError("chunk_sec is shorter than one sample")
    k = max(1, min(max_chunks, math.ceil(n_samples / chunk_len)))
    while k > 1 and n_samples / k < min_samples:
        k -= 1
    edges = np.linspace(0, n_samples, k + 1)
    starts = edges[:-1].astype(np.int64)
    stops = edges[1:].astype(np.int64)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops) if stop > start]


def _ols_slope(values: np.ndarray) -> float:
    """Ordinary-least-squares slope over chunk index 0..n-1 (0.0 when flat)."""

    n = values.size
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_centered = x - x.mean()
    denominator = float((x_centered ** 2).sum())
    if denominator <= 0.0:
        return 0.0
    return float((x_centered * (values - values.mean())).sum() / denominator)


def speaker_sequence_features(
    encoder,
    wake_audio: str | Path,
    command_audio: str | Path,
    *,
    chunk_sec: float = 1.0,
    max_chunks: int = 8,
    min_chunk_sec: float = 0.25,
) -> dict[str, float]:
    """Compute the E5 feature dict for one wake/command audio pair.

    ``encoder`` is a :class:`xh202615.speaker_score.SpeakerEncoder` (the frozen
    WeSpeaker instance shared with TSE in live inference).  Fails closed on
    unreadable audio via the encoder/loader, and on empty chunk spans via the
    span builder, so a malformed pair can never yield a silently neutral score.
    """

    from .speaker_score import _load_mono_16k

    wake_embedding = np.asarray(encoder.embed_path(wake_audio), dtype=np.float64).reshape(-1)
    command = _load_mono_16k(command_audio)

    command_embedding = np.asarray(encoder.embed_audio(command), dtype=np.float64).reshape(-1)
    global_sim = cosine_similarity(wake_embedding, command_embedding)

    spans = _chunk_spans(
        command.shape[0],
        chunk_sec=chunk_sec,
        max_chunks=max_chunks,
        min_chunk_sec=min_chunk_sec,
    )
    sims = np.asarray(
        [
            cosine_similarity(wake_embedding, np.asarray(encoder.embed_audio(command[start:stop]), dtype=np.float64))
            for start, stop in spans
        ],
        dtype=np.float64,
    )
    top_k = min(_TOP_K, sims.size)
    topk_mean = float(np.sort(sims)[::-1][:top_k].mean())

    return {
        "wake_command_sim": global_sim,
        "chunk_sim_mean": float(sims.mean()),
        "chunk_sim_std": float(sims.std()),
        "chunk_sim_min": float(sims.min()),
        "chunk_sim_max": float(sims.max()),
        "chunk_sim_topk_mean": topk_mean,
        "chunk_sim_slope": _ols_slope(sims),
        "n_chunks": float(sims.size),
    }


def speaker_sequence_fields(source: str) -> tuple[str, ...]:
    """Source-prefixed E5 feature names (mirrors asr_confidence convention)."""

    return tuple(f"{source}_{name}" for name in SPEAKER_SEQ_FIELDS)
