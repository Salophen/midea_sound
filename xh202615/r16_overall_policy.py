"""R16 Overall-first action routing and bidirectional gate correction.

The policy is deliberately layered on top of the frozen R14/R15 decision
stack.  The first model predicts the *character gain* of replacing the
incumbent router action with each candidate.  The second model predicts the
character-equivalent Overall utility of flipping the frozen gate decision.

Every inference feature is label-free.  References are used only for train
targets, and callers are responsible for supplying group-disjoint OOF inputs
when fitting the flip policy.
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
from .r12_candidate_router import R14_ROUTER_ACTIONS, ROUTER_ACTIONS


# Energy has zero marginal oracle value on the frozen validation audit.  It can
# remain an incumbent for backward compatibility, but is not an override
# destination until new train-OOF evidence justifies reopening it.
ACTION_VALUE_CANDIDATES: tuple[str, ...] = (
    "primary",
    "r3",
    "tse",
    "sensevoice",
    "whisper",
)

_ACTION_MODEL_PARAMETERS = {
    "max_leaf_nodes": 15,
    "min_samples_leaf": 30,
    "l2_regularization": 2.0,
    "loss": "squared_error",
}
_UTILITY_MODEL_PARAMETERS = {
    "max_leaf_nodes": 15,
    "min_samples_leaf": 30,
    "l2_regularization": 3.0,
    "loss": "squared_error",
}
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
_DIGIT_RE = re.compile(r"\d")
_ASCII_RE = re.compile(r"[A-Za-z]")


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _finite(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _similarity(left: str, right: str) -> float:
    return 1.0 - cer_stats(left, right).errors / max(len(left), len(right), 1)


def _fraction(pattern: re.Pattern[str], text: str) -> float:
    return len(pattern.findall(text)) / max(len(text), 1)


def _repeat_fraction(text: str) -> float:
    return 0.0 if not text else 1.0 - len(set(text)) / len(text)


def _text_shape(prefix: str, text: str) -> dict[str, float]:
    return {
        f"{prefix}_empty": float(not text),
        f"{prefix}_length": float(len(text)),
        f"{prefix}_chinese_fraction": _fraction(_CHINESE_RE, text),
        f"{prefix}_digit_fraction": _fraction(_DIGIT_RE, text),
        f"{prefix}_ascii_fraction": _fraction(_ASCII_RE, text),
        f"{prefix}_repeat_fraction": _repeat_fraction(text),
    }


def _shared_row_features(row: CandidateRow, joined: JoinedPvadRow) -> dict[str, float]:
    texts = [row.texts[action] for action in ROUTER_ACTIONS]
    lengths = [len(text) for text in texts if text]
    result = {
        "candidate_nonempty_count": float(sum(bool(text) for text in texts)),
        "candidate_unique_count": float(len(set(texts))),
        "candidate_length_mean": float(np.mean(lengths)) if lengths else 0.0,
        "candidate_length_range": float(max(lengths) - min(lengths)) if lengths else 0.0,
    }
    for prefix, mapping in (
        ("audio", row.audio_features),
        ("pvad", joined.pvad),
        ("e0", joined.e0),
        ("extra", joined.extra),
    ):
        for name in sorted(mapping):
            # Whisper teacher-forced confidence describes one destination,
            # not the sample or every ASR candidate.  It is added below only
            # in the action/selection context where Whisper is being judged.
            if prefix == "extra" and name.startswith("whisper_tf_"):
                continue
            result[f"{prefix}_{name}"] = _finite(mapping[name])
    return result


def _whisper_confidence(joined: JoinedPvadRow) -> dict[str, float]:
    return {
        name.removeprefix("whisper_tf_"): _finite(value)
        for name, value in sorted(joined.extra.items())
        if name.startswith("whisper_tf_")
    }


def _action_features(
    row: CandidateRow,
    joined: JoinedPvadRow,
    incumbent_action: str,
    candidate_action: str,
) -> dict[str, float]:
    if incumbent_action not in R14_ROUTER_ACTIONS:
        raise ValueError("action-value incumbent must come from the frozen R14 router")
    if candidate_action not in ACTION_VALUE_CANDIDATES:
        raise ValueError("unsupported action-value candidate")
    incumbent = row.texts[incumbent_action]
    candidate = row.texts[candidate_action]
    candidate_sims = [_similarity(candidate, row.texts[action]) for action in ROUTER_ACTIONS]
    incumbent_sims = [_similarity(incumbent, row.texts[action]) for action in ROUTER_ACTIONS]
    features: dict[str, float] = {
        **{f"incumbent_{action}": float(incumbent_action == action) for action in R14_ROUTER_ACTIONS},
        **{f"candidate_{action}": float(candidate_action == action) for action in ACTION_VALUE_CANDIDATES},
        **_text_shape("candidate_text", candidate),
        **_text_shape("incumbent_text", incumbent),
        "length_delta": float(len(candidate) - len(incumbent)),
        "length_abs_delta": float(abs(len(candidate) - len(incumbent))),
        "length_ratio": float(len(candidate) / max(len(incumbent), 1)),
        "candidate_similarity_incumbent": _similarity(candidate, incumbent),
        "candidate_similarity_mean": float(np.mean(candidate_sims)),
        "candidate_similarity_min": float(np.min(candidate_sims)),
        "candidate_similarity_max": float(np.max(candidate_sims)),
        "candidate_similarity_std": float(np.std(candidate_sims)),
        "incumbent_similarity_mean": float(np.mean(incumbent_sims)),
        "incumbent_similarity_min": float(np.min(incumbent_sims)),
        "incumbent_similarity_max": float(np.max(incumbent_sims)),
        "candidate_agreement_count": float(sum(candidate == text for text in row.texts.values())),
        "incumbent_agreement_count": float(sum(incumbent == text for text in row.texts.values())),
    }
    for action in ROUTER_ACTIONS:
        features[f"candidate_similarity_{action}"] = _similarity(candidate, row.texts[action])
        features[f"incumbent_similarity_{action}"] = _similarity(incumbent, row.texts[action])
    for name, value in _whisper_confidence(joined).items():
        # Make the interaction explicit: these columns vary only on the
        # Whisper destination rows.  This prevents limited train data from
        # learning spurious confidence effects for primary/R3/TSE/SenseVoice.
        features[f"candidate_whisper_tf_{name}"] = (
            value if candidate_action == "whisper" else 0.0
        )
    features.update(_shared_row_features(row, joined))
    return features


def build_action_value_matrix(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    incumbent_actions: Sequence[str],
) -> tuple[np.ndarray, tuple[tuple[str, str], ...], tuple[str, ...]]:
    """Expand every row into one feature row per override destination."""

    if not rows:
        raise ValueError("action-value router requires at least one row")
    if len(rows) != len(joined_rows) or len(rows) != len(incumbent_actions):
        raise ValueError("action-value inputs must align")
    if [row.id for row in rows] != [row.id for row in joined_rows]:
        raise ValueError("action-value rows and joined rows must have matching IDs")
    raw: list[dict[str, float]] = []
    keys: list[tuple[str, str]] = []
    for row, joined, incumbent in zip(rows, joined_rows, incumbent_actions):
        for candidate in ACTION_VALUE_CANDIDATES:
            raw.append(_action_features(row, joined, incumbent, candidate))
            keys.append((row.id, candidate))
    schema = tuple(raw[0])
    if any(tuple(item) != schema for item in raw):
        raise ValueError("action-value feature schema drift")
    matrix = np.asarray([[item[name] for name in schema] for item in raw], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("action-value feature matrix must be finite")
    return matrix, tuple(keys), schema


@dataclass(frozen=True)
class TrainActionValueRouter:
    feature_schema: tuple[str, ...]
    model: object
    fit_row_count: int
    fit_group_count: int
    seed: int

    def to_public_dict(self) -> dict[str, object]:
        return {
            "candidate_actions": list(ACTION_VALUE_CANDIDATES),
            "feature_schema": list(self.feature_schema),
            "feature_schema_digest": _digest(self.feature_schema),
            "parameters_digest": _digest({**_ACTION_MODEL_PARAMETERS, "random_state": self.seed}),
            "model_digest": hashlib.sha256(pickle.dumps(self.model, protocol=5)).hexdigest(),
            "fit_row_count": self.fit_row_count,
            "fit_group_count": self.fit_group_count,
        }


def fit_train_action_value_router(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    labels: Mapping[str, str | None],
    incumbent_actions: Sequence[str],
    *,
    seed: int,
) -> TrainActionValueRouter:
    if set(labels) != {row.id for row in rows}:
        raise ValueError("action-value labels must exactly cover rows")
    indices = [index for index, row in enumerate(rows) if labels[row.id] is not None]
    if not indices:
        raise ValueError("action-value router requires positive rows")
    positive_rows = [rows[index] for index in indices]
    positive_joined = [joined_rows[index] for index in indices]
    positive_actions = [incumbent_actions[index] for index in indices]
    groups = {item.group for item in positive_joined}
    if len(groups) < 3:
        raise ValueError("action-value router requires at least three positive groups")
    matrix, keys, schema = build_action_value_matrix(
        positive_rows, positive_joined, positive_actions
    )
    row_by_id = {row.id: row for row in positive_rows}
    incumbent_by_id = {
        row.id: action for row, action in zip(positive_rows, positive_actions)
    }
    targets = np.asarray(
        [
            cer_stats(
                str(labels[sample_id]), row_by_id[sample_id].texts[incumbent_by_id[sample_id]]
            ).errors
            - cer_stats(
                str(labels[sample_id]), row_by_id[sample_id].texts[candidate]
            ).errors
            for sample_id, candidate in keys
        ],
        dtype=np.float64,
    )
    targets = np.clip(targets, -10.0, 10.0)
    sample_weight = 1.0 + np.minimum(np.abs(targets), 4.0)
    model = HistGradientBoostingRegressor(
        **_ACTION_MODEL_PARAMETERS, random_state=seed
    ).fit(matrix, targets, sample_weight=sample_weight)
    return TrainActionValueRouter(schema, model, len(positive_rows), len(groups), seed)


def predict_action_values(
    model: TrainActionValueRouter,
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    incumbent_actions: Sequence[str],
) -> np.ndarray:
    matrix, _keys, schema = build_action_value_matrix(rows, joined_rows, incumbent_actions)
    if schema != model.feature_schema:
        raise ValueError("action-value feature schema drift")
    values = np.asarray(model.model.predict(matrix), dtype=np.float64).reshape(
        len(rows), len(ACTION_VALUE_CANDIDATES)
    )
    if not np.isfinite(values).all():
        raise ValueError("action-value predictions must be finite")
    # An empty candidate or the incumbent itself cannot be an override.
    for index, (row, incumbent) in enumerate(zip(rows, incumbent_actions)):
        for action_index, candidate in enumerate(ACTION_VALUE_CANDIDATES):
            if candidate == incumbent or not row.texts[candidate].strip():
                values[index, action_index] = -np.inf
    return values


def apply_action_value_router(
    incumbent_actions: Sequence[str],
    predicted_values: np.ndarray,
    *,
    margin: float,
) -> tuple[str, ...]:
    values = np.asarray(predicted_values, dtype=np.float64)
    if values.shape != (len(incumbent_actions), len(ACTION_VALUE_CANDIDATES)):
        raise ValueError("action-value predictions have invalid shape")
    if not math.isfinite(float(margin)):
        raise ValueError("action-value margin must be finite")
    result: list[str] = []
    for incumbent, row_values in zip(incumbent_actions, values):
        if incumbent not in R14_ROUTER_ACTIONS:
            raise ValueError("action-value incumbent is outside the R14 action order")
        candidate_index = int(np.argmax(row_values))
        score = float(row_values[candidate_index])
        result.append(
            ACTION_VALUE_CANDIDATES[candidate_index]
            if math.isfinite(score) and score > margin
            else incumbent
        )
    return tuple(result)


def build_utility_matrix(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    gate_scores: Sequence[float],
    base_decisions: Sequence[bool],
    incumbent_actions: Sequence[str],
    final_actions: Sequence[str],
    action_values: np.ndarray,
    *,
    gate_threshold: float,
    action_margin: float,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """One row per sample for the bidirectional gate-flip policy."""

    n = len(rows)
    if not (
        len(joined_rows)
        == len(gate_scores)
        == len(base_decisions)
        == len(incumbent_actions)
        == len(final_actions)
        == n
    ):
        raise ValueError("utility-policy inputs must align")
    values = np.asarray(action_values, dtype=np.float64)
    if values.shape != (n, len(ACTION_VALUE_CANDIDATES)):
        raise ValueError("utility action-value matrix has invalid shape")
    raw: list[dict[str, float]] = []
    for index, (row, joined) in enumerate(zip(rows, joined_rows)):
        incumbent = incumbent_actions[index]
        action = final_actions[index]
        if incumbent not in R14_ROUTER_ACTIONS or action not in ROUTER_ACTIONS:
            raise ValueError("utility policy received an unsupported action")
        finite_values = [float(value) for value in values[index] if math.isfinite(float(value))]
        ordered = sorted(finite_values, reverse=True)
        selected_text = row.texts[action]
        similarities = [_similarity(selected_text, row.texts[name]) for name in ROUTER_ACTIONS]
        features: dict[str, float] = {
            "base_accepted": float(bool(base_decisions[index])),
            "gate_score": _finite(gate_scores[index]),
            "gate_signed_margin": _finite(gate_scores[index]) - float(gate_threshold),
            "gate_abs_margin": abs(_finite(gate_scores[index]) - float(gate_threshold)),
            **{f"incumbent_{name}": float(incumbent == name) for name in R14_ROUTER_ACTIONS},
            **{f"selected_{name}": float(action == name) for name in ROUTER_ACTIONS},
            "action_overridden": float(action != incumbent),
            "action_value_top1": ordered[0] if ordered else -10.0,
            "action_value_top2": ordered[1] if len(ordered) > 1 else -10.0,
            "action_value_spread": ordered[0] - ordered[1] if len(ordered) > 1 else 0.0,
            "action_value_above_margin": (ordered[0] - action_margin) if ordered else -10.0,
            **_text_shape("selected_text", selected_text),
            "selected_similarity_mean": float(np.mean(similarities)),
            "selected_similarity_min": float(np.min(similarities)),
            "selected_similarity_max": float(np.max(similarities)),
            "selected_similarity_std": float(np.std(similarities)),
            "selected_agreement_count": float(sum(selected_text == text for text in row.texts.values())),
        }
        for action_index, candidate in enumerate(ACTION_VALUE_CANDIDATES):
            value = float(values[index, action_index])
            features[f"action_value_{candidate}"] = value if math.isfinite(value) else -10.0
            features[f"action_value_{candidate}_missing"] = float(not math.isfinite(value))
        for name, value in _whisper_confidence(joined).items():
            features[f"selected_whisper_tf_{name}"] = (
                value if action == "whisper" else 0.0
            )
        features.update(_shared_row_features(row, joined))
        raw.append(features)
    schema = tuple(raw[0])
    if any(tuple(item) != schema for item in raw):
        raise ValueError("utility-policy feature schema drift")
    matrix = np.asarray([[item[name] for name in schema] for item in raw], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("utility-policy feature matrix must be finite")
    return matrix, schema


def utility_flip_targets(
    rows: Sequence[CandidateRow],
    labels: Mapping[str, str | None],
    base_decisions: Sequence[bool],
    final_actions: Sequence[str],
) -> np.ndarray:
    """Return character-equivalent Overall gain from flipping each decision."""

    if set(labels) != {row.id for row in rows}:
        raise ValueError("utility labels must exactly cover rows")
    if len(rows) != len(base_decisions) or len(rows) != len(final_actions):
        raise ValueError("utility target inputs must align")
    total_ref = sum(
        cer_stats(str(labels[row.id]), "").ref_chars
        for row in rows
        if labels[row.id] is not None
    )
    negative_count = sum(labels[row.id] is None for row in rows)
    if total_ref <= 0 or negative_count <= 0:
        raise ValueError("utility targets require positive reference chars and negatives")
    negative_penalty = total_ref / negative_count
    targets = np.zeros(len(rows), dtype=np.float64)
    for index, (row, accepted, action) in enumerate(
        zip(rows, base_decisions, final_actions)
    ):
        label = labels[row.id]
        if label is None:
            targets[index] = negative_penalty if accepted else -negative_penalty
            continue
        ref = cer_stats(str(label), "").ref_chars
        error = cer_stats(str(label), row.texts[action]).errors
        accept_gain = ref - error
        targets[index] = -accept_gain if accepted else accept_gain
    return np.clip(targets, -30.0, 30.0)


@dataclass(frozen=True)
class TrainUtilityFlipPolicy:
    feature_schema: tuple[str, ...]
    accepted_model: object
    rejected_model: object
    fit_row_count: int
    fit_group_count: int
    seed: int

    def to_public_dict(self) -> dict[str, object]:
        return {
            "feature_schema": list(self.feature_schema),
            "feature_schema_digest": _digest(self.feature_schema),
            "parameters_digest": _digest({**_UTILITY_MODEL_PARAMETERS, "random_state": self.seed}),
            "accepted_model_digest": hashlib.sha256(
                pickle.dumps(self.accepted_model, protocol=5)
            ).hexdigest(),
            "rejected_model_digest": hashlib.sha256(
                pickle.dumps(self.rejected_model, protocol=5)
            ).hexdigest(),
            "fit_row_count": self.fit_row_count,
            "fit_group_count": self.fit_group_count,
        }


def fit_train_utility_flip_policy(
    matrix: np.ndarray,
    schema: Sequence[str],
    targets: Sequence[float],
    base_decisions: Sequence[bool],
    groups: Sequence[str],
    *,
    seed: int,
) -> TrainUtilityFlipPolicy:
    X = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    decisions = np.asarray(base_decisions, dtype=np.bool_)
    if X.ndim != 2 or X.shape[0] != len(y) or len(y) != len(decisions) or len(y) != len(groups):
        raise ValueError("utility-policy fit inputs must align")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("utility-policy fit inputs must be finite")
    if not decisions.any() or decisions.all():
        raise ValueError("utility-policy fit requires accepted and rejected rows")
    accepted_model = HistGradientBoostingRegressor(
        **_UTILITY_MODEL_PARAMETERS, random_state=seed
    ).fit(X[decisions], y[decisions])
    rejected_model = HistGradientBoostingRegressor(
        **_UTILITY_MODEL_PARAMETERS, random_state=seed + 1
    ).fit(X[~decisions], y[~decisions])
    return TrainUtilityFlipPolicy(
        tuple(schema), accepted_model, rejected_model, len(y), len(set(groups)), seed
    )


def predict_flip_utility(
    policy: TrainUtilityFlipPolicy,
    matrix: np.ndarray,
    schema: Sequence[str],
    base_decisions: Sequence[bool],
) -> np.ndarray:
    X = np.asarray(matrix, dtype=np.float64)
    decisions = np.asarray(base_decisions, dtype=np.bool_)
    if tuple(schema) != policy.feature_schema:
        raise ValueError("utility-policy feature schema drift")
    if X.shape[0] != len(decisions):
        raise ValueError("utility-policy prediction inputs must align")
    scores = np.empty(len(decisions), dtype=np.float64)
    scores[decisions] = policy.accepted_model.predict(X[decisions])
    scores[~decisions] = policy.rejected_model.predict(X[~decisions])
    if not np.isfinite(scores).all():
        raise ValueError("utility-policy scores must be finite")
    return scores


def apply_utility_flips(
    base_decisions: Sequence[bool],
    flip_scores: Sequence[float],
    *,
    accepted_threshold: float,
    rejected_threshold: float,
) -> np.ndarray:
    decisions = np.asarray(base_decisions, dtype=np.bool_)
    scores = np.asarray(flip_scores, dtype=np.float64)
    if decisions.shape != scores.shape or decisions.ndim != 1:
        raise ValueError("utility flip decisions and scores must align")
    if not np.isfinite(scores).all():
        raise ValueError("utility flip scores must be finite")
    result = decisions.copy()
    result[decisions & (scores > accepted_threshold)] = False
    result[(~decisions) & (scores > rejected_threshold)] = True
    return result


__all__ = [
    "ACTION_VALUE_CANDIDATES",
    "TrainActionValueRouter",
    "TrainUtilityFlipPolicy",
    "apply_action_value_router",
    "apply_utility_flips",
    "build_action_value_matrix",
    "build_utility_matrix",
    "fit_train_action_value_router",
    "fit_train_utility_flip_policy",
    "predict_action_values",
    "predict_flip_utility",
    "utility_flip_targets",
]
