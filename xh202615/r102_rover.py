"""Decorrelated character-level ROVER utilities for R102."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from rapidfuzz.distance import Levenshtein

from .r97_lightweight_channel import _alignment
from .text import normalize_text


def family_medoid(texts: Sequence[str]) -> str:
    values = sorted({normalize_text(text) for text in texts if normalize_text(text)})
    if not values:
        return ""
    return min(
        values,
        key=lambda value: (
            sum(Levenshtein.distance(value, other) for other in values),
            len(value), value,
        ),
    )


def family_representatives(
    source_texts: Mapping[str, str], families: Mapping[str, Sequence[str]]
) -> dict[str, str]:
    return {
        family: family_medoid([source_texts.get(source, "") for source in sources])
        for family, sources in families.items()
    }


def _aligned_votes(anchor: str, hypothesis: str) -> tuple[list[str], list[str]]:
    """Return hypothesis tokens at anchor characters and insertion boundaries."""
    character_votes = [""] * len(anchor)
    insertion_votes = [""] * (len(anchor) + 1)
    anchor_index = 0
    for edit, _, hyp_char, _, _ in _alignment(anchor, hypothesis):
        if edit in {"M", "S"}:
            character_votes[anchor_index] = hyp_char
            anchor_index += 1
        elif edit == "D":
            character_votes[anchor_index] = ""
            anchor_index += 1
        elif edit == "I":
            insertion_votes[anchor_index] += hyp_char
    return character_votes, insertion_votes


def _vote(votes: Sequence[tuple[str, float]], anchor_token: str, min_margin: float) -> tuple[str, float]:
    totals: dict[str, float] = defaultdict(float)
    for token, weight in votes:
        totals[token] += float(weight)
    ordered = sorted(totals.items(), key=lambda item: (-item[1], item[0] != anchor_token, item[0]))
    top_token, top_weight = ordered[0]
    second_weight = ordered[1][1] if len(ordered) > 1 else 0.0
    total_weight = sum(totals.values())
    margin = (top_weight - second_weight) / max(total_weight, 1e-12)
    return (anchor_token if margin < min_margin else top_token), margin


def rover_consensus(
    anchor: str,
    representatives: Mapping[str, str],
    family_weights: Mapping[str, float],
    *,
    anchor_weight: float,
    min_vote_margin: float,
) -> tuple[str, float]:
    anchor = normalize_text(anchor)
    if not anchor:
        return "", 0.0
    aligned = {
        family: _aligned_votes(anchor, normalize_text(text))
        for family, text in representatives.items() if normalize_text(text)
    }
    output: list[str] = []
    margins: list[float] = []
    for boundary in range(len(anchor) + 1):
        insertion_votes = [("", anchor_weight)]
        insertion_votes.extend(
            (inserts[boundary], float(family_weights.get(family, 1.0)))
            for family, (_, inserts) in aligned.items()
        )
        insertion, margin = _vote(insertion_votes, "", min_vote_margin)
        output.append(insertion)
        margins.append(margin)
        if boundary < len(anchor):
            character_votes = [(anchor[boundary], anchor_weight)]
            character_votes.extend(
                (characters[boundary], float(family_weights.get(family, 1.0)))
                for family, (characters, _) in aligned.items()
            )
            character, margin = _vote(character_votes, anchor[boundary], min_vote_margin)
            output.append(character)
            margins.append(margin)
    return "".join(output), min(margins) if margins else 0.0


def normalized_edit_ratio(left: str, right: str) -> float:
    left, right = normalize_text(left), normalize_text(right)
    return Levenshtein.distance(left, right) / max(1, len(left), len(right))
