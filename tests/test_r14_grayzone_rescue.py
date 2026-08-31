"""Contracts for the R14-D gray-zone utility-aware rescue."""

from __future__ import annotations

import numpy as np
import pytest

from xh202615.r10_selector import CandidateRow
from xh202615.r11_pvad_oracle import JoinedPvadRow
from xh202615.r14_grayzone_rescue import (
    _E0_FEATURES,
    _EXTRA_FEATURES,
    RESCUE_FEATURE_SCHEMA,
    TrainGrayzoneRescue,
    apply_rescue_decisions,
    build_rescue_matrix,
    fit_train_grayzone_rescue,
    load_grayzone_rescue,
    predict_rescue_scores,
    save_grayzone_rescue,
    utility_targets,
)


def _rescue_row(sample_id: str, group: str, primary_text: str = "甲") -> tuple[CandidateRow, JoinedPvadRow]:
    row = CandidateRow(
        id=sample_id, split="train", label=None,
        r3_text=primary_text, primary_text=primary_text,
        energy_text="", tse_text="", sensevoice_text="",
        audio_features={}, original_command_audio=None,
        source_digest="rescue", dedup_sources={},
    )
    e0 = {name: 0.5 for name in _E0_FEATURES}
    extra = {name: 0.25 for name in _EXTRA_FEATURES}
    joined = JoinedPvadRow(
        id=sample_id, group=group, target_present=1,
        pvad={"pv": 0.5}, e0=e0, source_digest="rescue", extra=extra,
    )
    return row, joined


def _rescue_fixture(rows_per_class: int = 3, groups: int = 2):
    rows, joined, labels = [], [], {}
    for group_index in range(groups):
        for index in range(rows_per_class):
            positive_id = f"g{group_index}-p{index}"
            row, item = _rescue_row(positive_id, f"wake-{group_index}")
            rows.append(row)
            joined.append(item)
            labels[positive_id] = "甲乙丙丁"
            negative_id = f"g{group_index}-n{index}"
            row, item = _rescue_row(negative_id, f"wake-{group_index}", primary_text="")
            rows.append(row)
            joined.append(item)
            labels[negative_id] = None
    return rows, joined, labels


def _score_vectors(rows, labels):
    base = [0.5 if labels[row.id] is not None else 0.1 for row in rows]
    text = [0.6 if labels[row.id] is not None else 0.2 for row in rows]
    router = [0.3 for _ in rows]
    actions = {row.id: "primary" for row in rows if labels[row.id] is not None}
    return base, text, router, actions


def test_utility_targets_match_marginal_overall_semantics() -> None:
    rows, joined, labels = _rescue_fixture(rows_per_class=2, groups=1)
    base, text, router, actions = _score_vectors(rows, labels)
    info = utility_targets(rows, labels, actions)

    total_positive_chars = 4 * 2  # two positives with a four-char reference each
    negative_count = sum(1 for value in labels.values() if value is None)
    assert info["total_positive_chars"] == total_positive_chars
    assert info["positive_count"] == 2 and info["negative_count"] == negative_count
    for index, row in enumerate(rows):
        if labels[row.id] is None:
            assert info["targets"][index] == pytest.approx(-0.5 / negative_count)
        else:
            # Text "甲" against reference "甲乙丙丁" costs three edits -> saves one char.
            assert info["targets"][index] == pytest.approx(0.5 * 1 / total_positive_chars)
            assert info["ref_chars"][index] == 4
            assert info["errors"][index] == 3

    with pytest.raises(ValueError, match="OOF router action missing"):
        utility_targets(rows, labels, {})


def test_apply_rescue_decisions_only_flips_the_grayzone() -> None:
    threshold = 0.33
    delta = 0.04
    base = np.asarray([0.50, 0.33, 0.31, 0.30, 0.20])
    rescue_positive = np.asarray([-1.0, -1.0, 0.10, -0.10, 1.0])
    decisions = apply_rescue_decisions(base, rescue_positive, threshold, delta)
    # 0.50/0.33 stay accepted; 0.31 flips, 0.30 stays rejected (negative rescue),
    # 0.20 stays rejected (outside the gray zone despite a strong rescue score).
    assert decisions.tolist() == [True, True, True, False, False]

    nothing_rescued = apply_rescue_decisions(base, np.full(5, -1.0), threshold, delta)
    assert nothing_rescued.tolist() == (base >= threshold).tolist()

    with pytest.raises(ValueError, match="aligned"):
        apply_rescue_decisions(base, rescue_positive[:3], threshold, delta)
    with pytest.raises(ValueError, match="non-negative"):
        apply_rescue_decisions(base, rescue_positive, threshold, -0.01)


def test_fit_predict_roundtrip_and_persistence(tmp_path) -> None:
    rows, joined, labels = _rescue_fixture()
    base, text, router, actions = _score_vectors(rows, labels)
    rescue = fit_train_grayzone_rescue(
        rows, joined, labels, base, text, router, actions,
        threshold=0.33, seed=20260812,
    )
    assert rescue.feature_schema == RESCUE_FEATURE_SCHEMA
    assert rescue.fit_row_count == len(rows)
    assert rescue.fit_positive_count == 6 and rescue.fit_negative_count == 6
    assert rescue.fit_group_count == 2
    assert rescue.delta_grid == (0.02, 0.04, 0.06, 0.08)
    assert rescue.rescue_threshold == 0.0

    scores = predict_rescue_scores(rescue, rows, joined, base, text, router)
    assert scores.shape == (len(rows),) and np.isfinite(scores).all()

    path = save_grayzone_rescue(tmp_path / "rescue.pkl", rescue)
    loaded = load_grayzone_rescue(path)
    assert isinstance(loaded, TrainGrayzoneRescue)
    assert loaded.to_public_dict() == rescue.to_public_dict()
    restored = predict_rescue_scores(loaded, rows, joined, base, text, router)
    assert np.array_equal(restored, scores)
    with pytest.raises(FileExistsError):
        save_grayzone_rescue(path, rescue)


def test_rescue_matrix_is_fail_closed_on_missing_features() -> None:
    from dataclasses import replace as dc_replace

    rows, joined, labels = _rescue_fixture(rows_per_class=1, groups=1)
    base, text, router, _ = _score_vectors(rows, labels)
    matrix, schema = build_rescue_matrix(rows, joined, base, text, router, 0.33)
    assert schema == RESCUE_FEATURE_SCHEMA
    assert matrix.shape == (len(rows), len(RESCUE_FEATURE_SCHEMA))
    assert np.isfinite(matrix).all()

    broken = [dc_replace(joined[0], extra={})] + joined[1:]
    with pytest.raises(ValueError, match="missing from extra"):
        build_rescue_matrix(rows, broken, base, text, router, 0.33)
    with pytest.raises(ValueError, match="matching ordered IDs"):
        build_rescue_matrix(rows, joined[::-1], base, text, router, 0.33)
    with pytest.raises(ValueError, match="must all align by row"):
        build_rescue_matrix(rows, joined, base[:1], text, router, 0.33)


def test_fit_requires_exact_label_coverage() -> None:
    rows, joined, labels = _rescue_fixture(rows_per_class=1, groups=1)
    base, text, router, actions = _score_vectors(rows, labels)
    with pytest.raises(ValueError, match="exactly cover"):
        fit_train_grayzone_rescue(
            rows, joined, labels | {"stray": "文本"}, base, text, router, actions,
            threshold=0.33, seed=20260812,
        )
