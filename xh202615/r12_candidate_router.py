"""Label-free inference features for the deployable R12 candidate router."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import pickle
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import cer_stats
from .r10_selector import CandidateRow
from .r11_pvad_oracle import JoinedPvadRow


R14_ROUTER_ACTIONS = ("primary", "r3", "tse", "energy", "sensevoice")
ROUTER_ACTIONS = (*R14_ROUTER_ACTIONS, "whisper")
_ROUTER_PARAMETERS = {
    "max_leaf_nodes": 7,
    "l2_regularization": 1.0,
    "loss": "squared_error",
}

# R14-B candidate-specific decoder-confidence surface (from the R13 extra
# family; ``candidate_has_confidence`` doubles as the explicit missing flag).
# Sources without a decoder profile (r3, sensevoice) — and candidates whose
# profile is absent from the extra cache — must score the whole block as 0.0
# instead of a silently imputed confidence (fail-honest, per the R14 brief).
_CONF_FLAG_FEATURE = "candidate_has_confidence"
_ROUTER_CONF_FEATURES: tuple[str, ...] = (
    _CONF_FLAG_FEATURE,
    "candidate_entropy_mean",
    "candidate_top1_mean",
    "candidate_margin_mean",
    "candidate_low_conf_ratio",
)
_CONF_SOURCE_BY_ACTION = {"primary": "primary", "energy": "energy", "tse": "tse"}


@dataclass(frozen=True)
class RouterRowKey:
    id: str
    action: str


@dataclass(frozen=True)
class TrainCandidateRouter:
    feature_schema: tuple[str, ...]
    model: object
    fit_row_count: int
    fit_group_count: int
    seed: int

    def to_public_dict(self) -> dict[str, object]:
        """Return a label-free, deterministic identity for the frozen router."""
        parameters = {**_ROUTER_PARAMETERS, "random_state": self.seed}
        return {
            "action_order": list(router_action_order(self)),
            "feature_schema": list(self.feature_schema),
            "feature_schema_digest": _digest(self.feature_schema),
            "parameters_digest": _digest(parameters),
            "model_digest": hashlib.sha256(pickle.dumps(self.model, protocol=5)).hexdigest(),
        }


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _validated_action_order(action_order: Sequence[str] | None) -> tuple[str, ...]:
    actions = tuple(ROUTER_ACTIONS if action_order is None else action_order)
    if not actions or len(actions) != len(set(actions)):
        raise ValueError("router action order must be nonempty and unique")
    unsupported = set(actions) - set(ROUTER_ACTIONS)
    if unsupported:
        raise ValueError(f"router action order contains unsupported actions: {sorted(unsupported)}")
    return actions


def router_action_order(router: TrainCandidateRouter) -> tuple[str, ...]:
    """Recover the frozen action order from the fitted feature schema.

    Action one-hot columns are deliberately the first router features, so the
    schema is the deployable source of truth.  This lets a five-way R14 model
    and an experimental six-way R15 model coexist under the same code without
    silently changing either model's feature surface at prediction time.
    """

    actions = tuple(
        name[len("action_") :]
        for name in router.feature_schema
        if name.startswith("action_")
    )
    return _validated_action_order(actions)


def _finite(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _similarity(left: str, right: str) -> float:
    denominator = max(len(left), len(right), 1)
    return 1.0 - cer_stats(left, right).errors / denominator


def _candidate_conf_features(joined: JoinedPvadRow, action: str) -> dict[str, float]:
    """Per-candidate decoder-confidence block from the R13 extra family.

    ``{source}_entropy_mean_missing`` is the explicit cache missing flag; an
    empty extra dict (plain v2 rows) therefore degrades to the all-zero block.
    """

    source = _CONF_SOURCE_BY_ACTION.get(action)
    extra = joined.extra or {}
    if source is None or float(extra.get(f"{source}_entropy_mean_missing", 1.0)) != 0.0:
        return {name: 0.0 for name in _ROUTER_CONF_FEATURES}
    return {
        _CONF_FLAG_FEATURE: 1.0,
        "candidate_entropy_mean": _finite(extra.get(f"{source}_entropy_mean", 0.0)),
        "candidate_top1_mean": _finite(extra.get(f"{source}_top1_mean", 0.0)),
        "candidate_margin_mean": _finite(extra.get(f"{source}_margin_mean", 0.0)),
        "candidate_low_conf_ratio": _finite(extra.get(f"{source}_low_conf_ratio", 0.0)),
    }


def _features(
    row: CandidateRow,
    joined: JoinedPvadRow,
    action: str,
    *,
    action_order: Sequence[str],
    conf_features: bool = False,
) -> dict[str, float]:
    actions = _validated_action_order(action_order)
    if action not in actions:
        raise ValueError("candidate action is outside the frozen router action order")
    texts = row.texts
    text = texts[action]
    others = [texts[name] for name in actions if name != action]
    similarities = [_similarity(text, other) for other in others]
    lengths = [len(texts[name]) for name in actions]
    features: dict[str, float] = {
        **{f"action_{name}": float(name == action) for name in actions},
        "candidate_empty": float(not text),
        "candidate_length": float(len(text)),
        "candidate_similarity_mean": float(np.mean(similarities)),
        "candidate_similarity_max": float(np.max(similarities)),
        "candidate_agreement_count": float(sum(text == other for other in others)),
        "nonempty_candidate_count": float(sum(bool(texts[name]) for name in actions)),
        "candidate_length_from_mean": float(abs(len(text) - np.mean(lengths))),
        "candidate_length_range": float(max(lengths) - min(lengths)),
    }
    if conf_features:
        features.update(_candidate_conf_features(joined, action))
    for prefix, mapping in (("pvad", joined.pvad), ("e0", joined.e0)):
        for name in sorted(mapping):
            features[f"{prefix}_{name}"] = _finite(mapping[name])
    return features


def build_router_matrix(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    *,
    conf_features: bool = False,
    action_order: Sequence[str] | None = None,
) -> tuple[np.ndarray, tuple[RouterRowKey, ...], tuple[str, ...]]:
    """Expand each inference row into fixed-action, label-free feature rows."""
    if len(rows) != len(joined_rows) or [row.id for row in rows] != [row.id for row in joined_rows]:
        raise ValueError("rows and joined_rows must have matching ordered IDs")
    if not rows:
        raise ValueError("router requires at least one row")
    actions = _validated_action_order(action_order)
    raw_features: list[dict[str, float]] = []
    keys: list[RouterRowKey] = []
    for row, joined in zip(rows, joined_rows):
        for action in actions:
            raw_features.append(
                _features(
                    row,
                    joined,
                    action,
                    action_order=actions,
                    conf_features=conf_features,
                )
            )
            keys.append(RouterRowKey(row.id, action))
    schema = tuple(raw_features[0])
    matrix = np.asarray([[feature[name] for name in schema] for feature in raw_features], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("router matrix must be finite")
    return matrix, tuple(keys), schema


def fit_train_candidate_router(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    labels: Mapping[str, str | None],
    seed: int,
    *,
    conf_features: bool = False,
    action_order: Sequence[str] | None = None,
) -> TrainCandidateRouter:
    """Fit candidate error prediction from train-role positive rows only."""
    if set(labels) != {row.id for row in rows}:
        raise ValueError("router labels must exactly cover train rows")
    positive_indices = [index for index, row in enumerate(rows) if labels[row.id] is not None]
    groups = {joined_rows[index].group for index in positive_indices}
    if len(groups) < 3:
        raise ValueError("router requires positive samples from at least three groups")
    positive_rows = [rows[index] for index in positive_indices]
    positive_joined = [joined_rows[index] for index in positive_indices]
    matrix, keys, schema = build_router_matrix(
        positive_rows,
        positive_joined,
        conf_features=conf_features,
        action_order=action_order,
    )
    positive_by_id = {row.id: row for row in positive_rows}
    targets = np.asarray(
        [
            min(1.0, cer_stats(str(labels[key.id]), positive_by_id[key.id].texts[key.action]).cer)
            for key in keys
        ],
        dtype=np.float64,
    )
    if not np.isfinite(targets).all():
        raise ValueError("router targets must be finite")
    model = HistGradientBoostingRegressor(
        **_ROUTER_PARAMETERS, random_state=seed
    ).fit(matrix, targets)
    return TrainCandidateRouter(schema, model, len(keys), len(groups), seed)


def predict_router_actions(
    router: TrainCandidateRouter,
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
) -> tuple[str, ...]:
    actions_in_model = router_action_order(router)
    conf_features = _CONF_FLAG_FEATURE in router.feature_schema
    matrix, keys, schema = build_router_matrix(
        rows,
        joined_rows,
        conf_features=conf_features,
        action_order=actions_in_model,
    )
    if schema != router.feature_schema:
        raise ValueError("router feature schema drift")
    values = np.asarray(router.model.predict(matrix), dtype=np.float64)
    if values.shape != (len(keys),) or not np.isfinite(values).all():
        raise ValueError("router predictions must be finite and complete")
    actions: list[str] = []
    for offset in range(0, len(keys), len(actions_in_model)):
        action_scores = values[offset : offset + len(actions_in_model)]
        actions.append(actions_in_model[int(np.argmin(action_scores))])
    return tuple(actions)


def compute_router_diagnostics(
    router: TrainCandidateRouter,
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    labels: Mapping[str, str | None],
) -> dict[str, object]:
    """Label-aware validation diagnostics of the frozen router (analysis only).

    Per-positive-sample candidate CER uses the same ``min(1.0, cer)`` clipping
    as the router training targets; ties on the oracle-best CER count as hits.
    Safe to call under any ``ROUTER_ACTIONS`` width; the SenseVoice block is
    zero-filled (with ``in_action_order: false``) while sensevoice is not part
    of the action order (e.g. when replaying the four-way v2 baseline).
    """

    if len(rows) != len(joined_rows) or [row.id for row in rows] != [row.id for row in joined_rows]:
        raise ValueError("rows and joined_rows must have matching ordered IDs")
    if set(labels) != {row.id for row in rows}:
        raise ValueError("diagnostic labels must exactly cover the rows")
    actions = predict_router_actions(router, rows, joined_rows)

    actions_in_model = router_action_order(router)
    per_action_cer: dict[str, list[float]] = {action: [] for action in actions_in_model}
    regrets: list[float] = []
    hits = 0
    positives = 0
    sensevoice_unique_best = 0
    sensevoice_unique_best_recovered = 0
    sensevoice_better_than_four_way = 0
    sensevoice_regressions = 0
    action_counts = {action: 0 for action in actions_in_model}
    action_counts_positives = {action: 0 for action in actions_in_model}
    without_sensevoice = [action for action in actions_in_model if action != "sensevoice"]

    for row, label, selected in zip(rows, (labels[row.id] for row in rows), actions):
        action_counts[selected] += 1
        if label is None:
            continue
        positives += 1
        action_counts_positives[selected] += 1
        errors = {
            action: min(1.0, cer_stats(label, row.texts.get(action, "")).cer)
            for action in actions_in_model
        }
        for action, error in errors.items():
            per_action_cer[action].append(error)
        best = min(errors.values())
        oracle_actions = [action for action in actions_in_model if errors[action] == best]
        regret = errors[selected] - best
        regrets.append(regret)
        if selected in oracle_actions:
            hits += 1
        unique_best = [action for action in actions_in_model if errors[action] == best]
        if selected == "sensevoice":
            if regret > 0.0:
                sensevoice_regressions += 1
            if len(unique_best) == 1:
                sensevoice_unique_best_recovered += 1
            if without_sensevoice and errors["sensevoice"] < min(
                errors[action] for action in without_sensevoice
            ):
                sensevoice_better_than_four_way += 1
        if unique_best == ["sensevoice"]:
            sensevoice_unique_best += 1

    return {
        "router_action_order": list(actions_in_model),
        "row_count": len(rows),
        "positive_count": positives,
        "action_counts": action_counts,
        "action_counts_positives": action_counts_positives,
        "per_action_mean_cer_positives": {
            action: float(np.mean(values)) if values else 0.0
            for action, values in per_action_cer.items()
        },
        "router_oracle_hit_rate": float(hits / positives) if positives else 0.0,
        "mean_router_regret": float(np.mean(regrets)) if regrets else 0.0,
        "sensevoice": {
            "in_action_order": "sensevoice" in actions_in_model,
            "selected_count": action_counts.get("sensevoice", 0),
            "selected_on_positives": action_counts_positives.get("sensevoice", 0),
            "unique_best_count": sensevoice_unique_best,
            "unique_best_recovered": sensevoice_unique_best_recovered,
            "better_than_four_way_when_selected": sensevoice_better_than_four_way,
            "regressions_when_selected": sensevoice_regressions,
        },
    }
