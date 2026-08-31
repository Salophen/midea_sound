"""Sparse source-aware text model for ASR candidate character errors."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import pickle
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from .metrics import cer_stats
from .r10_selector import CandidateRow
from .r12_candidate_router import ROUTER_ACTIONS
from .text import normalize_text


_ALPHA = 0.3
_MAX_FEATURES = 12_000
_NGRAM_RANGE = (1, 4)


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _similarity(left: str, right: str) -> float:
    return 1.0 - cer_stats(left, right).errors / max(len(left), len(right), 1)


def _numeric_features(row: CandidateRow, action: str) -> list[float]:
    texts = [normalize_text(row.texts[name]) for name in ROUTER_ACTIONS]
    text = normalize_text(row.texts[action])
    similarities = [_similarity(text, other) for other in texts]
    return [
        len(text) / 20.0,
        float(not text),
        float(np.mean(similarities)),
        float(np.max(similarities)),
        float(np.min(similarities)),
        float(np.std(similarities)),
        sum(text == other for other in texts) / len(ROUTER_ACTIONS),
        sum(bool(other) for other in texts) / len(ROUTER_ACTIONS),
    ]


@dataclass(frozen=True)
class TrainTextErrorRanker:
    vectorizer: TfidfVectorizer
    model: Ridge
    fit_positive_rows: int
    fit_groups: int

    def to_public_dict(self) -> dict[str, object]:
        parameters = {
            "alpha": _ALPHA,
            "max_features": _MAX_FEATURES,
            "ngram_range": _NGRAM_RANGE,
            "actions": ROUTER_ACTIONS,
        }
        return {
            "parameters_digest": _digest(parameters),
            "vocabulary_digest": _digest(
                {key: int(value) for key, value in self.vectorizer.vocabulary_.items()}
            ),
            "model_digest": hashlib.sha256(pickle.dumps(self.model, protocol=5)).hexdigest(),
            "fit_positive_rows": self.fit_positive_rows,
            "fit_groups": self.fit_groups,
        }


def _matrix(
    ranker_vectorizer: TfidfVectorizer, rows: Sequence[CandidateRow]
) -> sparse.csr_matrix:
    texts = [normalize_text(row.texts[action]) for row in rows for action in ROUTER_ACTIONS]
    text_matrix = ranker_vectorizer.transform(texts).tocsr()
    actions = np.tile(np.arange(len(ROUTER_ACTIONS)), len(rows))
    source_blocks = [
        text_matrix.multiply((actions == action_index)[:, None])
        for action_index in range(len(ROUTER_ACTIONS))
    ]
    source_one_hot = sparse.csr_matrix(np.eye(len(ROUTER_ACTIONS))[actions])
    numeric = sparse.csr_matrix(
        np.asarray(
            [
                _numeric_features(row, action)
                for row in rows
                for action in ROUTER_ACTIONS
            ],
            dtype=np.float64,
        )
    )
    result = sparse.hstack(
        [text_matrix, *source_blocks, source_one_hot, numeric], format="csr"
    )
    if result.shape[0] != len(rows) * len(ROUTER_ACTIONS):
        raise ValueError("R28 feature expansion drift")
    return result


def fit_text_error_ranker(
    rows: Sequence[CandidateRow],
    labels: Mapping[str, str | None],
    groups: Sequence[str],
) -> TrainTextErrorRanker:
    if not rows or len(rows) != len(groups):
        raise ValueError("R28 rows and groups must be nonempty and aligned")
    if set(labels) != {row.id for row in rows}:
        raise ValueError("R28 labels must exactly cover rows")
    positive = [index for index, row in enumerate(rows) if labels[row.id] is not None]
    if not positive:
        raise ValueError("R28 requires positive rows")
    fit_rows = [rows[index] for index in positive]
    fit_groups = [groups[index] for index in positive]
    corpus = [
        normalize_text(row.texts[action])
        for row in fit_rows
        for action in ROUTER_ACTIONS
    ] + [normalize_text(str(labels[row.id])) for row in fit_rows]
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=_NGRAM_RANGE,
        min_df=2,
        max_features=_MAX_FEATURES,
        sublinear_tf=True,
    ).fit(corpus)
    matrix = _matrix(vectorizer, fit_rows)
    targets = np.asarray(
        [
            min(20.0, float(cer_stats(str(labels[row.id]), row.texts[action]).errors))
            for row in fit_rows
            for action in ROUTER_ACTIONS
        ],
        dtype=np.float64,
    )
    group_sizes = Counter(fit_groups)
    weights = np.repeat(
        np.asarray([1.0 / group_sizes[group] for group in fit_groups]),
        len(ROUTER_ACTIONS),
    )
    model = Ridge(alpha=_ALPHA, solver="lsqr").fit(
        matrix, targets, sample_weight=weights
    )
    return TrainTextErrorRanker(vectorizer, model, len(fit_rows), len(group_sizes))


def predict_text_errors(
    ranker: TrainTextErrorRanker, rows: Sequence[CandidateRow]
) -> np.ndarray:
    values = np.asarray(ranker.model.predict(_matrix(ranker.vectorizer, rows))).reshape(
        len(rows), len(ROUTER_ACTIONS)
    )
    for row_index, row in enumerate(rows):
        for action_index, action in enumerate(ROUTER_ACTIONS):
            if not row.texts[action].strip():
                values[row_index, action_index] = np.inf
    if np.isnan(values).any():
        raise ValueError("R28 predictions contain NaN")
    return values


def apply_text_error_ranker(
    incumbents: Sequence[str], predictions: np.ndarray, *, margin: float
) -> tuple[str, ...]:
    if predictions.shape != (len(incumbents), len(ROUTER_ACTIONS)):
        raise ValueError("R28 prediction shape is invalid")
    actions: list[str] = []
    for incumbent, values in zip(incumbents, predictions):
        incumbent_index = ROUTER_ACTIONS.index(incumbent)
        best_index = int(np.argmin(values))
        if not np.isfinite(values[best_index]) or not np.isfinite(
            values[incumbent_index]
        ):
            actions.append(incumbent)
            continue
        gain = float(values[incumbent_index] - values[best_index])
        actions.append(
            ROUTER_ACTIONS[best_index]
            if gain > margin
            else incumbent
        )
    return tuple(actions)


__all__ = [
    "TrainTextErrorRanker",
    "apply_text_error_ranker",
    "fit_text_error_ranker",
    "predict_text_errors",
]
