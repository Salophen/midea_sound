"""Contracts for the train-only deployable R12 candidate router."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tests.test_r12_calibrated_gate import _split_fixture


def test_router_matrix_has_five_actions_per_sample_without_private_columns() -> None:
    from xh202615.r12_candidate_router import ROUTER_ACTIONS, build_router_matrix

    _, joined_rows, rows, _ = _split_fixture(n_train_groups=6, n_val_groups=4)
    matrix, keys, schema = build_router_matrix(rows, joined_rows)

    assert matrix.shape[0] == len(rows) * len(ROUTER_ACTIONS)
    assert matrix.shape[1] == len(schema)
    assert {key.action for key in keys} == set(ROUTER_ACTIONS)
    assert not {"label", "reference", "cer", "oracle"} & set(schema)
    assert np.isfinite(matrix).all()


def test_router_actions_cover_all_six_candidates() -> None:
    from xh202615.r12_candidate_router import ROUTER_ACTIONS

    # Semantic contract: every candidate action is routable, none is missing.
    assert set(ROUTER_ACTIONS) == {
        "primary", "r3", "tse", "energy", "sensevoice", "whisper",
    }
    assert len(ROUTER_ACTIONS) == 6
    assert len(set(ROUTER_ACTIONS)) == 6


def test_router_action_order_is_frozen_for_tie_breaks() -> None:
    """The exact order decides deterministic argmin tie-breaks; pin it here."""
    from xh202615.r12_candidate_router import ROUTER_ACTIONS

    assert ROUTER_ACTIONS == ("primary", "r3", "tse", "energy", "sensevoice", "whisper")


def test_router_tie_order_prefers_first_action() -> None:
    from xh202615.r12_candidate_router import (
        ROUTER_ACTIONS,
        TrainCandidateRouter,
        build_router_matrix,
        predict_router_actions,
    )

    _, joined_rows, rows, _ = _split_fixture(n_train_groups=6, n_val_groups=4)

    class EqualRegressor:
        def predict(self, matrix):
            return np.zeros(matrix.shape[0], dtype=np.float64)

    _, _, schema = build_router_matrix(rows[:1], joined_rows[:1])
    router = TrainCandidateRouter(
        feature_schema=schema,
        model=EqualRegressor(),
        fit_row_count=0,
        fit_group_count=0,
        seed=20260807,
    )
    assert predict_router_actions(router, rows[:1], joined_rows[:1]) == (ROUTER_ACTIONS[0],)


def test_fitted_five_way_router_freezes_and_isolates_its_action_order() -> None:
    from xh202615.r12_candidate_router import (
        R14_ROUTER_ACTIONS,
        build_router_matrix,
        fit_train_candidate_router,
        predict_router_actions,
        router_action_order,
    )

    _, joined_rows, rows, labels = _split_fixture(n_train_groups=6, n_val_groups=4)
    rows_with_whisper = [replace(row, whisper_text="whisper-only-evidence") for row in rows]
    matrix_before, _, schema_before = build_router_matrix(
        rows,
        joined_rows,
        action_order=R14_ROUTER_ACTIONS,
    )
    matrix_after, _, schema_after = build_router_matrix(
        rows_with_whisper,
        joined_rows,
        action_order=R14_ROUTER_ACTIONS,
    )
    assert schema_before == schema_after
    assert np.array_equal(matrix_before, matrix_after)

    router = fit_train_candidate_router(
        rows_with_whisper,
        joined_rows,
        labels,
        seed=20260807,
        action_order=R14_ROUTER_ACTIONS,
    )
    assert router_action_order(router) == R14_ROUTER_ACTIONS
    assert router.to_public_dict()["action_order"] == list(R14_ROUTER_ACTIONS)
    assert set(predict_router_actions(router, rows_with_whisper, joined_rows)) <= set(
        R14_ROUTER_ACTIONS
    )


def test_router_fit_uses_only_positive_train_rows() -> None:
    from xh202615.r12_candidate_router import (
        ROUTER_ACTIONS,
        fit_train_candidate_router,
    )

    _, joined_train, train_rows, train_labels = _split_fixture(
        n_train_groups=6, n_val_groups=4
    )
    router = fit_train_candidate_router(
        train_rows, joined_train, train_labels, seed=20260807
    )

    positive_count = sum(label is not None for label in train_labels.values())
    assert router.fit_row_count == positive_count * len(ROUTER_ACTIONS)
    assert router.fit_group_count == 4


def test_conf_features_are_honest_about_missing_profiles() -> None:
    from dataclasses import replace

    from xh202615.r12_candidate_router import (
        _ROUTER_CONF_FEATURES,
        _candidate_conf_features,
    )

    _, joined_rows, _, _ = _split_fixture(n_train_groups=2, n_val_groups=2)
    joined = joined_rows[0]
    profile = {
        "primary_entropy_mean": 1.5, "primary_entropy_mean_missing": 0.0,
        "primary_top1_mean": 0.9, "primary_top1_mean_missing": 0.0,
        "primary_margin_mean": 0.5, "primary_margin_mean_missing": 0.0,
        "primary_low_conf_ratio": 0.1, "primary_low_conf_ratio_missing": 0.0,
    }
    with_profile = replace(joined, extra=dict(profile))
    values = _candidate_conf_features(with_profile, "primary")
    assert values["candidate_has_confidence"] == 1.0
    assert values["candidate_entropy_mean"] == 1.5
    assert values["candidate_top1_mean"] == 0.9

    # r3/sensevoice have no decoder profile at all.
    for action in ("r3", "sensevoice"):
        assert _candidate_conf_features(with_profile, action) == {
            name: 0.0 for name in _ROUTER_CONF_FEATURES
        }
    # A present source whose profile is missing (explicit flag) must stay zero.
    missing_profile = replace(
        joined, extra={"primary_entropy_mean_missing": 1.0, "primary_top1_mean_missing": 1.0,
                       "primary_margin_mean_missing": 1.0, "primary_low_conf_ratio_missing": 1.0}
    )
    assert _candidate_conf_features(missing_profile, "primary") == {
        name: 0.0 for name in _ROUTER_CONF_FEATURES
    }
    # Plain v2 rows carry no extra family at all.
    assert _candidate_conf_features(joined, "primary") == {
        name: 0.0 for name in _ROUTER_CONF_FEATURES
    }


def test_conf_router_schema_and_prediction_roundtrip() -> None:
    from xh202615.r12_candidate_router import (
        _ROUTER_CONF_FEATURES,
        build_router_matrix,
        fit_train_candidate_router,
        predict_router_actions,
    )

    _, joined_train, train_rows, train_labels = _split_fixture(
        n_train_groups=6, n_val_groups=4
    )
    base = fit_train_candidate_router(train_rows, joined_train, train_labels, seed=20260807)
    conf = fit_train_candidate_router(
        train_rows, joined_train, train_labels, seed=20260807, conf_features=True
    )
    assert not (set(_ROUTER_CONF_FEATURES) & set(base.feature_schema))
    assert set(_ROUTER_CONF_FEATURES) <= set(conf.feature_schema)
    assert len(conf.feature_schema) == len(base.feature_schema) + len(_ROUTER_CONF_FEATURES)

    # Prediction infers the variant from the schema and must not drift.
    predict_router_actions(conf, train_rows[:4], joined_train[:4])
    predict_router_actions(base, train_rows[:4], joined_train[:4])
    _, _, base_schema = build_router_matrix(train_rows[:1], joined_train[:1])
    _, _, conf_schema = build_router_matrix(
        train_rows[:1], joined_train[:1], conf_features=True
    )
    assert base_schema == base.feature_schema
    assert conf_schema == conf.feature_schema


def test_router_report_marks_existing_held_out_contaminated() -> None:
    from pathlib import Path

    report = Path("docs/r12/router-development-report.md")
    text = report.read_text(encoding="utf-8")
    assert "contaminated" in text
    assert "not used for selection" in text
