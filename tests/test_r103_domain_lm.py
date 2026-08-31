from __future__ import annotations

from xh202615.r103_domain_lm import CharNGramLM, build_domain_candidates, consensus_text


def test_char_lm_prefers_seen_domain_phrase() -> None:
    lm = CharNGramLM(3).fit([("打开客厅灯光", 2), ("关闭客厅灯光", 1)])
    assert lm.score("打开客厅灯光") > lm.score("打卡客听丁光")


def test_unlabeled_consensus_requires_independent_families() -> None:
    assert consensus_text({"a": "打开灯", "b": "打开灯", "c": "打开灯"}, minimum_families=3) == "打开灯"
    assert consensus_text({"a": "打开灯", "b": "打开灯", "c": "关闭灯"}, minimum_families=3) == ""


def test_domain_candidates_retain_anchor_and_add_channel_candidate() -> None:
    model = {"span_replacements": {"丁": {"灯": 3}}, "context_replacements": {}}
    rows, representatives = build_domain_candidates(
        "打开丁",
        {"r3": "打开丁", "primary": "打开丁", "firered": "打开灯"},
        {"base": ("r3", "primary"), "firered": ("firered",)},
        model,
        {"min_support": 1, "context_min_support": 3, "max_edits": 1, "candidate_cap": 16},
        candidate_cap=16,
    )
    assert rows[0].is_retain
    assert any(row.text == "打开灯" for row in rows)
    assert representatives["base"] == "打开丁"
