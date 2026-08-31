"""Selective Whisper override on top of the frozen R14 five-way router.

The R15-A six-way router changed every candidate's relative feature surface
and degraded routing despite real Whisper oracle value.  This module keeps the
R14 router untouched and learns only one decision: whether Whisper is expected
to save more reference characters than the incumbent R14 action.

All inference features are label-free.  Reference text is used only to build
the train target ``incumbent_errors - whisper_errors``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import pickle
import re
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import cer_stats
from .r10_selector import CandidateRow
from .r11_pvad_oracle import JoinedPvadRow
from .r12_candidate_router import R14_ROUTER_ACTIONS


WHISPER_ACTION = "whisper"
_MODEL_PARAMETERS = {
    "max_leaf_nodes": 7,
    "min_samples_leaf": 20,
    "l2_regularization": 2.0,
    "loss": "squared_error",
}
_PVAD_FEATURES = (
    "command_duration_sec",
    "raw_mean",
    "raw_std",
    "raw_max",
    "raw_fraction_ge_0_3",
    "raw_fraction_ge_0_5",
    "ema_mean",
    "ema_std",
    "ema_max",
    "ema_fraction_ge_0_3",
    "ema_fraction_ge_0_5",
    "ema_fraction_ge_0_7",
)
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
_DIGIT_RE = re.compile(r"\d")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _finite(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _similarity(left: str, right: str) -> float:
    denominator = max(len(left), len(right), 1)
    return 1.0 - cer_stats(left, right).errors / denominator


def _fraction(pattern: re.Pattern[str], text: str) -> float:
    return len(pattern.findall(text)) / max(len(text), 1)


def _repeat_fraction(text: str) -> float:
    if not text:
        return 0.0
    return 1.0 - len(set(text)) / len(text)


def _row_features(
    row: CandidateRow,
    joined: JoinedPvadRow,
    incumbent_action: str,
) -> dict[str, float]:
    if incumbent_action not in R14_ROUTER_ACTIONS:
        raise ValueError("Whisper override incumbent must come from the frozen R14 action order")
    texts = row.texts
    whisper = texts[WHISPER_ACTION]
    incumbent = texts[incumbent_action]
    baseline_texts = [texts[action] for action in R14_ROUTER_ACTIONS]
    whisper_similarities = [_similarity(whisper, text) for text in baseline_texts]
    incumbent_similarities = [
        _similarity(incumbent, texts[action])
        for action in R14_ROUTER_ACTIONS
        if action != incumbent_action
    ]
    nonempty_lengths = [len(text) for text in baseline_texts if text]
    features: dict[str, float] = {
        **{
            f"incumbent_{action}": float(incumbent_action == action)
            for action in R14_ROUTER_ACTIONS
        },
        "whisper_empty": float(not whisper),
        "incumbent_empty": float(not incumbent),
        "whisper_length": float(len(whisper)),
        "incumbent_length": float(len(incumbent)),
        "length_delta": float(len(whisper) - len(incumbent)),
        "length_abs_delta": float(abs(len(whisper) - len(incumbent))),
        "length_ratio": float(len(whisper) / max(len(incumbent), 1)),
        "baseline_length_mean": float(np.mean(nonempty_lengths)) if nonempty_lengths else 0.0,
        "baseline_length_range": float(max(nonempty_lengths) - min(nonempty_lengths))
        if nonempty_lengths
        else 0.0,
        "whisper_similarity_incumbent": _similarity(whisper, incumbent),
        "whisper_similarity_mean": float(np.mean(whisper_similarities)),
        "whisper_similarity_min": float(np.min(whisper_similarities)),
        "whisper_similarity_max": float(np.max(whisper_similarities)),
        "whisper_similarity_std": float(np.std(whisper_similarities)),
        "whisper_agreement_count": float(sum(whisper == text for text in baseline_texts)),
        "incumbent_similarity_mean": float(np.mean(incumbent_similarities)),
        "incumbent_similarity_max": float(np.max(incumbent_similarities)),
        "baseline_nonempty_count": float(sum(bool(text) for text in baseline_texts)),
        "whisper_chinese_fraction": _fraction(_CHINESE_RE, whisper),
        "incumbent_chinese_fraction": _fraction(_CHINESE_RE, incumbent),
        "whisper_digit_fraction": _fraction(_DIGIT_RE, whisper),
        "incumbent_digit_fraction": _fraction(_DIGIT_RE, incumbent),
        "whisper_ascii_fraction": _fraction(_ASCII_ALPHA_RE, whisper),
        "incumbent_ascii_fraction": _fraction(_ASCII_ALPHA_RE, incumbent),
        "whisper_repeat_fraction": _repeat_fraction(whisper),
        "incumbent_repeat_fraction": _repeat_fraction(incumbent),
    }
    for action, similarity in zip(R14_ROUTER_ACTIONS, whisper_similarities):
        features[f"whisper_similarity_{action}"] = similarity
    for name in sorted(row.audio_features):
        features[f"audio_{name}"] = _finite(row.audio_features[name])
    for name in _PVAD_FEATURES:
        features[f"pvad_{name}"] = _finite(joined.pvad.get(name, 0.0))
    return features


def build_whisper_override_matrix(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    incumbent_actions: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    if not rows:
        raise ValueError("Whisper override requires at least one row")
    if len(rows) != len(joined_rows) or len(rows) != len(incumbent_actions):
        raise ValueError("rows, joined rows, and incumbent actions must align")
    if [row.id for row in rows] != [row.id for row in joined_rows]:
        raise ValueError("rows and joined rows must have matching ordered IDs")
    raw = [
        _row_features(row, joined, action)
        for row, joined, action in zip(rows, joined_rows, incumbent_actions)
    ]
    schema = tuple(raw[0])
    if any(tuple(features) != schema for features in raw):
        raise ValueError("Whisper override feature schema drift")
    matrix = np.asarray(
        [[features[name] for name in schema] for features in raw], dtype=np.float64
    )
    if not np.isfinite(matrix).all():
        raise ValueError("Whisper override matrix must be finite")
    return matrix, schema


@dataclass(frozen=True)
class TrainWhisperOverride:
    feature_schema: tuple[str, ...]
    model: object
    fit_row_count: int
    fit_group_count: int
    seed: int

    def to_public_dict(self) -> dict[str, object]:
        return {
            "base_action_order": list(R14_ROUTER_ACTIONS),
            "override_action": WHISPER_ACTION,
            "feature_schema": list(self.feature_schema),
            "feature_schema_digest": _digest(self.feature_schema),
            "parameters_digest": _digest({**_MODEL_PARAMETERS, "random_state": self.seed}),
            "model_digest": hashlib.sha256(pickle.dumps(self.model, protocol=5)).hexdigest(),
            "fit_row_count": self.fit_row_count,
            "fit_group_count": self.fit_group_count,
        }


def character_gain(label: str, incumbent_text: str, whisper_text: str) -> int:
    """Positive means replacing the incumbent with Whisper saves characters."""

    return cer_stats(label, incumbent_text).errors - cer_stats(label, whisper_text).errors


def fit_train_whisper_override(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    labels: Mapping[str, str | None],
    incumbent_actions: Sequence[str],
    *,
    seed: int,
) -> TrainWhisperOverride:
    if set(labels) != {row.id for row in rows}:
        raise ValueError("Whisper override labels must exactly cover train rows")
    positive_indices = [index for index, row in enumerate(rows) if labels[row.id] is not None]
    if not positive_indices:
        raise ValueError("Whisper override requires positive train rows")
    positive_rows = [rows[index] for index in positive_indices]
    positive_joined = [joined_rows[index] for index in positive_indices]
    positive_actions = [incumbent_actions[index] for index in positive_indices]
    groups = {row.group for row in positive_joined}
    if len(groups) < 3:
        raise ValueError("Whisper override requires positive samples from at least three groups")
    matrix, schema = build_whisper_override_matrix(
        positive_rows, positive_joined, positive_actions
    )
    targets = np.asarray(
        [
            character_gain(
                str(labels[row.id]),
                row.texts[action],
                row.texts[WHISPER_ACTION],
            )
            for row, action in zip(positive_rows, positive_actions)
        ],
        dtype=np.float64,
    )
    # Large negative hallucinations must count more than harmless ties, while
    # clipping prevents a single pathological long output from owning the fit.
    targets = np.clip(targets, -8.0, 8.0)
    sample_weight = 1.0 + np.minimum(np.abs(targets), 4.0)
    model = HistGradientBoostingRegressor(
        **_MODEL_PARAMETERS, random_state=seed
    ).fit(matrix, targets, sample_weight=sample_weight)
    return TrainWhisperOverride(schema, model, len(positive_rows), len(groups), seed)


def predict_whisper_gain(
    override: TrainWhisperOverride,
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    incumbent_actions: Sequence[str],
) -> np.ndarray:
    matrix, schema = build_whisper_override_matrix(rows, joined_rows, incumbent_actions)
    if schema != override.feature_schema:
        raise ValueError("Whisper override feature schema drift")
    scores = np.asarray(override.model.predict(matrix), dtype=np.float64)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("Whisper override scores must be finite and complete")
    return scores


def apply_whisper_override(
    incumbent_actions: Sequence[str],
    predicted_gain: Sequence[float],
    rows: Sequence[CandidateRow],
    *,
    margin: float,
) -> tuple[str, ...]:
    if not math.isfinite(margin):
        raise ValueError("Whisper override margin must be finite")
    if len(incumbent_actions) != len(predicted_gain) or len(rows) != len(predicted_gain):
        raise ValueError("Whisper override actions, scores, and rows must align")
    result: list[str] = []
    for action, score, row in zip(incumbent_actions, predicted_gain, rows):
        if action not in R14_ROUTER_ACTIONS:
            raise ValueError("Whisper override incumbent is outside the R14 action order")
        if not math.isfinite(float(score)):
            raise ValueError("Whisper override score must be finite")
        use_whisper = bool(row.whisper_text.strip()) and float(score) > margin
        result.append(WHISPER_ACTION if use_whisper else action)
    return tuple(result)


__all__ = [
    "TrainWhisperOverride",
    "WHISPER_ACTION",
    "apply_whisper_override",
    "build_whisper_override_matrix",
    "character_gain",
    "fit_train_whisper_override",
    "predict_whisper_gain",
]
