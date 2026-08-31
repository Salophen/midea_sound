"""Robust threshold policies for HI-MIA multi-microphone gates."""

from __future__ import annotations

from typing import Mapping, Sequence


def cross_microphone_envelope(
    thresholds: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    *,
    protocol: str,
    points: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Return the conservative dev-only threshold envelope across microphones."""
    microphones = thresholds[protocol]
    if not microphones:
        raise ValueError("at least one microphone is required")
    envelope = {}
    for point in points:
        lows = [float(values[point]["low_reject_threshold"]) for values in microphones.values()]
        highs = [float(values[point]["high_accept_threshold"]) for values in microphones.values()]
        envelope[point] = {
            "low_reject_threshold": min(lows),
            "high_accept_threshold": max(highs),
        }
    return envelope


def effective_threshold(
    thresholds: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    envelopes: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    protocol: str,
    mic: str,
    point: str,
    target_protocol: str,
    target_mics: Sequence[str],
) -> tuple[float, float, str]:
    if protocol == target_protocol and mic in target_mics:
        selected = envelopes[protocol][point]
        source = "cross_microphone_dev_envelope"
    else:
        selected = thresholds[protocol][mic][point]
        source = "protocol_mic_distance_ucb"
    return (
        float(selected["low_reject_threshold"]),
        float(selected["high_accept_threshold"]),
        source,
    )
