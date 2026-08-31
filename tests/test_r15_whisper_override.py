"""Contracts for the R15-B selective Whisper override."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests.test_r12_calibrated_gate import _split_fixture


def _rows_with_whisper(rows):
    return [replace(row, whisper_text=row.primary_text) for row in rows]


def test_override_matrix_is_label_free_aligned_and_finite() -> None:
    from xh202615.r15_whisper_override import build_whisper_override_matrix

    _, joined, rows, _ = _split_fixture(n_train_groups=6, n_val_groups=4)
    rows = _rows_with_whisper(rows)
    actions = ["primary"] * len(rows)
    matrix, schema = build_whisper_override_matrix(rows, joined, actions)

    assert matrix.shape == (len(rows), len(schema))
    assert np.isfinite(matrix).all()
    assert not {"label", "reference", "cer", "oracle", "gain"} & set(schema)
    assert "whisper_similarity_incumbent" in schema
    assert "incumbent_primary" in schema


def test_override_fit_predict_and_empty_whisper_guard() -> None:
    from xh202615.r15_whisper_override import (
        apply_whisper_override,
        fit_train_whisper_override,
        predict_whisper_gain,
    )

    _, joined, rows, labels = _split_fixture(n_train_groups=6, n_val_groups=4)
    rows = _rows_with_whisper(rows)
    actions = ["primary"] * len(rows)
    model = fit_train_whisper_override(
        rows, joined, labels, actions, seed=20260807
    )
    scores = predict_whisper_gain(model, rows, joined, actions)
    assert scores.shape == (len(rows),)
    assert np.isfinite(scores).all()
    assert model.fit_group_count >= 3

    forced_scores = np.ones(len(rows), dtype=np.float64)
    empty_first = [replace(rows[0], whisper_text=""), *rows[1:]]
    routed = apply_whisper_override(actions, forced_scores, empty_first, margin=0.0)
    assert routed[0] == "primary"
    for row, action in zip(empty_first[1:], routed[1:]):
        assert action == ("whisper" if row.whisper_text else "primary")


def test_override_rejects_non_r14_incumbent() -> None:
    from xh202615.r15_whisper_override import build_whisper_override_matrix

    _, joined, rows, _ = _split_fixture(n_train_groups=2, n_val_groups=2)
    with pytest.raises(ValueError, match="frozen R14"):
        build_whisper_override_matrix(rows[:1], joined[:1], ["whisper"])


def test_whisper_text_does_not_change_frozen_gate_features() -> None:
    from xh202615.r11_gate_oracle import GATE_FEATURE_SCHEMA, build_gate_feature_matrix

    _, _, rows, _ = _split_fixture(n_train_groups=2, n_val_groups=2)
    before = build_gate_feature_matrix(rows)
    after = build_gate_feature_matrix(_rows_with_whisper(rows))
    assert np.array_equal(before, after)
    assert not any("whisper" in name for name in GATE_FEATURE_SCHEMA)
