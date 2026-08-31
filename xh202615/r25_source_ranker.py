"""Source-specific candidate error ranker for the R25 development stage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import pickle
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import cer_stats
from .r10_selector import CandidateRow
from .r11_pvad_oracle import JoinedPvadRow
from .r12_candidate_router import ROUTER_ACTIONS, build_router_matrix


_PARAMETERS = {
    "max_leaf_nodes": 7,
    "min_samples_leaf": 40,
    "l2_regularization": 5.0,
    "loss": "squared_error",
}


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class TrainSourceRanker:
    feature_schema: tuple[str, ...]
    models: Mapping[str, object]
    fit_positive_rows: int
    fit_groups: int
    seed: int

    def to_public_dict(self) -> dict[str, object]:
        return {
            "actions": list(ROUTER_ACTIONS),
            "feature_schema": list(self.feature_schema),
            "feature_schema_digest": _digest(self.feature_schema),
            "parameters_digest": _digest({**_PARAMETERS, "seed": self.seed}),
            "model_digests": {
                action: hashlib.sha256(
                    pickle.dumps(self.models[action], protocol=5)
                ).hexdigest()
                for action in ROUTER_ACTIONS
            },
            "fit_positive_rows": self.fit_positive_rows,
            "fit_groups": self.fit_groups,
        }


def fit_source_ranker(
    rows: Sequence[CandidateRow],
    joined: Sequence[JoinedPvadRow],
    labels: Mapping[str, str | None],
    groups: Sequence[str],
    *,
    seed: int,
) -> TrainSourceRanker:
    if not rows or len(rows) != len(joined) or len(rows) != len(groups):
        raise ValueError("R25 ranker rows, joined rows, and groups must align")
    if set(labels) != {row.id for row in rows}:
        raise ValueError("R25 ranker labels must exactly cover rows")
    positive_index = [index for index, row in enumerate(rows) if labels[row.id] is not None]
    if not positive_index:
        raise ValueError("R25 ranker requires positive rows")
    positive_rows = [rows[index] for index in positive_index]
    positive_joined = [joined[index] for index in positive_index]
    positive_groups = [groups[index] for index in positive_index]
    matrix, keys, schema = build_router_matrix(
        positive_rows, positive_joined, action_order=ROUTER_ACTIONS
    )
    width = len(ROUTER_ACTIONS)
    matrix = matrix.reshape(len(positive_rows), width, -1)
    if any(keys[index * width].id != row.id for index, row in enumerate(positive_rows)):
        raise ValueError("R25 expanded feature order drift")
    group_sizes = Counter(positive_groups)
    weights = np.asarray(
        [1.0 / group_sizes[group] for group in positive_groups], dtype=np.float64
    )
    models: dict[str, object] = {}
    for action_index, action in enumerate(ROUTER_ACTIONS):
        targets = np.asarray(
            [
                min(
                    20.0,
                    float(cer_stats(str(labels[row.id]), row.texts[action]).errors),
                )
                for row in positive_rows
            ],
            dtype=np.float64,
        )
        models[action] = HistGradientBoostingRegressor(
            **_PARAMETERS, random_state=seed + action_index
        ).fit(matrix[:, action_index], targets, sample_weight=weights)
    return TrainSourceRanker(
        schema, models, len(positive_rows), len(set(positive_groups)), seed
    )


def predict_source_errors(
    ranker: TrainSourceRanker,
    rows: Sequence[CandidateRow],
    joined: Sequence[JoinedPvadRow],
) -> np.ndarray:
    matrix, _keys, schema = build_router_matrix(
        rows, joined, action_order=ROUTER_ACTIONS
    )
    if schema != ranker.feature_schema:
        raise ValueError("R25 ranker feature schema drift")
    width = len(ROUTER_ACTIONS)
    matrix = matrix.reshape(len(rows), width, -1)
    predictions = np.empty((len(rows), width), dtype=np.float64)
    for action_index, action in enumerate(ROUTER_ACTIONS):
        predictions[:, action_index] = ranker.models[action].predict(
            matrix[:, action_index]
        )
        for row_index, row in enumerate(rows):
            if not row.texts[action].strip():
                predictions[row_index, action_index] = np.inf
    if np.isnan(predictions).any():
        raise ValueError("R25 ranker predictions contain NaN")
    return predictions


def apply_source_ranker(
    incumbents: Sequence[str], predictions: np.ndarray, *, margin: float
) -> tuple[str, ...]:
    values = np.asarray(predictions, dtype=np.float64)
    if values.shape != (len(incumbents), len(ROUTER_ACTIONS)):
        raise ValueError("R25 ranker prediction shape is invalid")
    result: list[str] = []
    for incumbent, row_values in zip(incumbents, values):
        if incumbent not in ROUTER_ACTIONS:
            raise ValueError("R25 incumbent action is invalid")
        incumbent_index = ROUTER_ACTIONS.index(incumbent)
        best_index = int(np.argmin(row_values))
        if not np.isfinite(row_values[best_index]) or not np.isfinite(
            row_values[incumbent_index]
        ):
            result.append(incumbent)
            continue
        gain = float(row_values[incumbent_index] - row_values[best_index])
        result.append(
            ROUTER_ACTIONS[best_index]
            if gain > margin
            else incumbent
        )
    return tuple(result)


__all__ = [
    "TrainSourceRanker",
    "apply_source_ranker",
    "fit_source_ranker",
    "predict_source_errors",
]
