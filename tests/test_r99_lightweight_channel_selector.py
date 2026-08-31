from __future__ import annotations

from scripts.r99_lightweight_channel_selector_oof import (
    FEATURE_NAMES,
    PROVENANCE_FEATURE_NAMES,
    build_provenance_candidates,
    build_row_candidates,
)


def test_candidate_features_are_label_free_and_fixed_width() -> None:
    model = {
        "span_replacements": {"丁": {"灯": 2}},
        "context_replacements": {},
    }
    candidates, features, origins = build_row_candidates(
        "打开丁", ["请打开丁"], model,
        {"min_support": 1, "context_min_support": 1, "max_edits": 1, "candidate_cap": 16},
    )
    assert "打开灯" in candidates
    assert features.shape == (len(candidates), len(FEATURE_NAMES))
    assert len(origins) == len(candidates)
    assert all(value >= 1 for value in origins)


def test_existing_text_is_not_reintroduced_as_switch_candidate() -> None:
    model = {
        "span_replacements": {"丁": {"灯": 2}},
        "context_replacements": {},
    }
    candidates, _, _ = build_row_candidates(
        "打开丁", ["打开灯"], model,
        {"min_support": 1, "context_min_support": 1, "max_edits": 1, "candidate_cap": 16},
    )
    assert "打开灯" not in candidates


def test_provenance_features_include_rule_support_and_origin() -> None:
    model = {
        "span_replacements": {"丁": {"灯": 4}},
        "context_replacements": {},
    }
    texts, features = build_provenance_candidates(
        "打开丁", {"firered": "请打开丁"}, model,
        {"min_support": 1, "context_min_support": 3, "max_edits": 1, "candidate_cap": 16},
        [0.0] * 10,
    )
    assert "打开灯" in texts
    assert features.shape == (len(texts), len(FEATURE_NAMES) + len(PROVENANCE_FEATURE_NAMES))
    assert features[texts.index("打开灯"), len(FEATURE_NAMES) + 14] == 4.0
