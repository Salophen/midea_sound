"""Contracts for the R16 Overall-first policy."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tests.test_r12_calibrated_gate import _split_fixture
from xh202615.r16_overall_policy import (
    ACTION_VALUE_CANDIDATES,
    apply_action_value_router,
    apply_utility_flips,
    build_action_value_matrix,
    build_utility_matrix,
    fit_train_action_value_router,
    fit_train_utility_flip_policy,
    predict_action_values,
    predict_flip_utility,
    utility_flip_targets,
)


def _with_whisper(rows):
    return [replace(row, whisper_text=row.primary_text or "测试") for row in rows]


def test_action_value_fit_predict_and_apply() -> None:
    _, joined, rows, labels = _split_fixture(n_train_groups=6, n_val_groups=4)
    rows = _with_whisper(rows)
    incumbents = ["primary"] * len(rows)
    matrix, keys, schema = build_action_value_matrix(rows, joined, incumbents)
    assert matrix.shape == (len(rows) * len(ACTION_VALUE_CANDIDATES), len(schema))
    assert len(keys) == matrix.shape[0]
    assert np.isfinite(matrix).all()
    assert not {"label", "reference", "cer", "gain"} & set(schema)

    model = fit_train_action_value_router(
        rows, joined, labels, incumbents, seed=20260829
    )
    scores = predict_action_values(model, rows, joined, incumbents)
    assert scores.shape == (len(rows), len(ACTION_VALUE_CANDIDATES))
    assert np.isneginf(scores[:, ACTION_VALUE_CANDIDATES.index("primary")]).all()
    actions = apply_action_value_router(incumbents, scores, margin=1e9)
    assert actions == tuple(incumbents)


def test_utility_targets_and_bidirectional_flips() -> None:
    _, joined, rows, labels = _split_fixture(n_train_groups=6, n_val_groups=4)
    rows = _with_whisper(rows)
    n = len(rows)
    incumbents = ["primary"] * n
    values = np.zeros((n, len(ACTION_VALUE_CANDIDATES)), dtype=np.float64)
    values[:, ACTION_VALUE_CANDIDATES.index("primary")] = -np.inf
    actions = list(incumbents)
    decisions = np.asarray([(index % 2) == 0 for index in range(n)], dtype=np.bool_)
    gate_scores = np.linspace(0.1, 0.9, n)
    matrix, schema = build_utility_matrix(
        rows,
        joined,
        gate_scores,
        decisions,
        incumbents,
        actions,
        values,
        gate_threshold=0.4,
        action_margin=0.25,
    )
    targets = utility_flip_targets(rows, labels, decisions, actions)
    assert matrix.shape == (n, len(schema))
    assert np.isfinite(matrix).all()
    assert np.isfinite(targets).all()

    policy = fit_train_utility_flip_policy(
        matrix,
        schema,
        targets,
        decisions,
        [item.group for item in joined],
        seed=20260829,
    )
    scores = predict_flip_utility(policy, matrix, schema, decisions)
    assert scores.shape == (n,)
    forced = np.where(decisions, 2.0, 3.0)
    flipped = apply_utility_flips(
        decisions, forced, accepted_threshold=1.0, rejected_threshold=2.0
    )
    assert np.array_equal(flipped, ~decisions)
