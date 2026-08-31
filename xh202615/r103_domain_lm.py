"""Constrained character n-gram language model utilities for R103."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

from rapidfuzz.distance import Levenshtein

from .r97_lightweight_l0b import generate_l0b_candidates
from .r102_rover import family_representatives
from .text import normalize_text


@dataclass(frozen=True)
class DomainCandidate:
    text: str
    family_agreement: int
    source_origin_count: int
    edit_ratio: float
    is_retain: bool


class CharNGramLM:
    def __init__(self, order: int, alpha: float = 0.5) -> None:
        if order < 2:
            raise ValueError("character LM order must be at least 2")
        self.order = int(order)
        self.alpha = float(alpha)
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.context_totals: Counter[str] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, weighted_texts: Iterable[tuple[str, int]]) -> "CharNGramLM":
        prefix = "^" * (self.order - 1)
        for raw_text, raw_weight in weighted_texts:
            text = normalize_text(raw_text)
            weight = int(raw_weight)
            if not text or weight <= 0:
                continue
            sequence = prefix + text + "$"
            self.vocabulary.update(text)
            self.vocabulary.add("$")
            for index in range(self.order - 1, len(sequence)):
                context = sequence[index - self.order + 1 : index]
                char = sequence[index]
                self.counts[context][char] += weight
                self.context_totals[context] += weight
        return self

    def score(self, raw_text: str) -> float:
        text = normalize_text(raw_text)
        if not text or not self.vocabulary:
            return -1e6
        prefix = "^" * (self.order - 1)
        sequence = prefix + text + "$"
        vocabulary_size = len(self.vocabulary) + 1
        total = 0.0
        steps = 0
        for index in range(self.order - 1, len(sequence)):
            context = sequence[index - self.order + 1 : index]
            char = sequence[index]
            numerator = self.counts.get(context, {}).get(char, 0) + self.alpha
            denominator = self.context_totals.get(context, 0) + self.alpha * vocabulary_size
            total += math.log(numerator / denominator)
            steps += 1
        return total / max(1, steps)


def build_domain_candidates(
    retain: str,
    source_texts: Mapping[str, str],
    families: Mapping[str, Sequence[str]],
    channel_model: Mapping[str, object],
    channel_hyperparameters: Mapping[str, int],
    *,
    candidate_cap: int,
) -> tuple[list[DomainCandidate], dict[str, str]]:
    retain_norm = normalize_text(retain)
    representatives = family_representatives(source_texts, families)
    named_sources = [retain_norm, *(normalize_text(text) for text in source_texts.values())]
    existing = {text for text in named_sources if text}
    generated_origins: Counter[str] = Counter()
    for source in sorted(existing):
        generated = set(generate_l0b_candidates([source], channel_model, **channel_hyperparameters))
        for candidate in generated - existing:
            generated_origins[candidate] += 1
    all_candidates = set(existing) | set(generated_origins)
    family_counts = Counter(
        normalize_text(text) for text in representatives.values() if normalize_text(text)
    )
    ordered = sorted(
        all_candidates,
        key=lambda text: (
            text != retain_norm,
            -family_counts[text],
            -generated_origins[text],
            Levenshtein.distance(text, retain_norm),
            len(text), text,
        ),
    )
    retained_ordered = ([retain_norm] if retain_norm else []) + [
        text for text in ordered if text != retain_norm
    ][: max(0, candidate_cap - int(bool(retain_norm)))]
    rows = [
        DomainCandidate(
            text=text,
            family_agreement=int(family_counts[text]),
            source_origin_count=int(generated_origins[text]),
            edit_ratio=Levenshtein.distance(text, retain_norm) / max(1, len(text), len(retain_norm)),
            is_retain=text == retain_norm,
        )
        for text in retained_ordered
    ]
    return rows, representatives


def consensus_text(
    representatives: Mapping[str, str], *, minimum_families: int
) -> str:
    counts = Counter(normalize_text(text) for text in representatives.values() if normalize_text(text))
    if not counts:
        return ""
    text, count = min(counts.items(), key=lambda item: (-item[1], len(item[0]), item[0]))
    return text if count >= minimum_families else ""
