from __future__ import annotations

from scripts.r98_external_channel_capacity_oof import _row_capacity


def test_row_capacity_separates_existing_and_incremental_headroom() -> None:
    model = {
        "span_replacements": {"丁": {"灯": 2}},
        "context_replacements": {},
    }
    result = _row_capacity(
        "打开灯", "打卡丁", ["打开丁"], model,
        {"min_support": 1, "context_min_support": 1, "max_edits": 1, "candidate_cap": 16},
    )
    assert result["existing_headroom_chars"] == 1
    assert result["incremental_saved_chars"] == 1
    assert result["total_headroom_chars"] == 2
    assert result["new_candidate_count"] > 0
