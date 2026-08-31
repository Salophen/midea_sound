from __future__ import annotations

from xh202615.r97_lightweight_l0b import (
    _aggregate_fold_metrics,
    _error_spans,
    generate_l0b_candidates,
    train_span_channel,
)


def test_error_spans_capture_substitution_deletion_and_insertion_context() -> None:
    assert _error_spans("打开灯", "打卡灯") == [("卡", "开", "打", "灯")]
    assert _error_spans("打开灯", "打灯") == [("", "开", "打", "灯")]
    assert _error_spans("打灯", "打开灯") == [("开", "", "打", "灯")]


def test_span_channel_learns_only_requested_splits() -> None:
    metadata = {
        "a": {"split": "train", "target": "打开灯"},
        "b": {"split": "valid", "target": "关闭灯"},
    }
    decodes = {"asr": {"a": "打卡灯", "b": "关比灯"}}
    model = train_span_channel(metadata, decodes, training_splits=("train",))
    assert model["span_replacements"]["卡"]["开"] == 1
    assert "比" not in model["span_replacements"]


def test_context_candidate_supports_missing_span_and_retains_raw() -> None:
    model = {
        "span_replacements": {"": {"开": 2}},
        "context_replacements": {"打\0\0灯": {"开": 2}},
    }
    candidates = generate_l0b_candidates(
        ["打灯"], model, min_support=2, context_min_support=2, max_edits=1
    )
    assert "打开灯" in candidates
    assert "打灯" in candidates


def test_candidate_cap_and_nonempty_contract() -> None:
    model = {
        "span_replacements": {"开": {str(index): 3 for index in range(20)}},
        "context_replacements": {},
    }
    candidates = generate_l0b_candidates(
        ["开"], model, min_support=2, context_min_support=2, max_edits=2, candidate_cap=4
    )
    assert "开" in candidates
    assert all(candidates)
    assert len(candidates) <= 9


def test_fold_aggregation_recomputes_rates_from_counts() -> None:
    folds = [
        {"rows": 2, "ref_chars": 10, "base_oracle_errors": 4, "expanded_oracle_errors": 2,
         "improved_rows": 1, "empty_candidate_rows": 0, "mean_candidate_count": 3.0},
        {"rows": 1, "ref_chars": 5, "base_oracle_errors": 1, "expanded_oracle_errors": 1,
         "improved_rows": 0, "empty_candidate_rows": 0, "mean_candidate_count": 6.0},
    ]
    result = _aggregate_fold_metrics(folds)
    assert result["saved_chars"] == 2
    assert result["relative_cer_reduction"] == 0.4
    assert result["mean_candidate_count"] == 4.0
