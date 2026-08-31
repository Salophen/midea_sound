from __future__ import annotations

from xh202615.r97_lightweight_channel import _alignment, generate_candidates, train_confusion_channel


def test_alignment_round_trips_basic_edit_types() -> None:
    assert [item[0] for item in _alignment("开灯", "开丁")] == ["M", "S"]
    assert sum(item[0] == "D" for item in _alignment("打开灯", "开灯")) == 1
    assert sum(item[0] == "I" for item in _alignment("开灯", "打开灯")) == 1


def test_train_only_channel_generates_supported_replacement() -> None:
    metadata = {
        "a": {"split": "train", "target": "开灯"},
        "b": {"split": "train", "target": "开门"},
        "c": {"split": "valid", "target": "关灯"},
    }
    decodes = {"asr": {"a": "开丁", "b": "开们", "c": "关丁"}}
    model = train_confusion_channel(metadata, decodes)
    candidates = generate_candidates(["关丁"], model, min_support=1, max_edits=1)
    assert "关灯" in candidates
    assert "关丁" in candidates


def test_candidate_generation_retains_and_never_emits_empty() -> None:
    model = {
        "substitutions": {},
        "drops": {"开": 3},
        "insertions": {},
    }
    assert generate_candidates(["开"], model, min_support=2, max_edits=2) == ("开",)
