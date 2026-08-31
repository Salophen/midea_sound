from __future__ import annotations

from xh202615.r102_rover import (
    family_medoid,
    family_representatives,
    normalized_edit_ratio,
    rover_consensus,
)


def test_family_medoid_deduplicates_correlated_sources() -> None:
    assert family_medoid(["请打开灯", "打开灯", "打开灯了", "打开灯了"]) == "打开灯"
    representatives = family_representatives(
        {"a": "打开灯", "b": "打开灯", "c": "关闭灯"},
        {"base": ("a", "b"), "other": ("c",)},
    )
    assert representatives == {"base": "打开灯", "other": "关闭灯"}


def test_rover_corrects_substitution_by_independent_majority() -> None:
    text, _ = rover_consensus(
        "打开丁",
        {"a": "打开灯", "b": "打开灯", "c": "打开丁", "d": "打开灯"},
        {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0},
        anchor_weight=1.0,
        min_vote_margin=0.1,
    )
    assert text == "打开灯"


def test_rover_handles_insertion_and_low_margin_anchor_fallback() -> None:
    inserted, _ = rover_consensus(
        "开灯", {"a": "打开灯", "b": "打开灯", "c": "开灯", "d": "打开灯"},
        {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}, anchor_weight=1.0, min_vote_margin=0.1,
    )
    assert inserted == "打开灯"
    retained, _ = rover_consensus(
        "开灯", {"a": "关灯", "b": "开灯"},
        {"a": 1.0, "b": 1.0}, anchor_weight=1.0, min_vote_margin=0.5,
    )
    assert retained == "开灯"


def test_normalized_edit_ratio_is_bounded_for_single_edit() -> None:
    assert normalized_edit_ratio("打开灯", "打开丁") == 1 / 3
