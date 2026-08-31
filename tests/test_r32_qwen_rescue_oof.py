from types import SimpleNamespace

from scripts.r32_qwen_rescue_oof import (
    _fold_prototypes_by_id,
    _prototype_features,
)


def test_fold_prototypes_exclude_held_fold_and_same_group():
    rows = [SimpleNamespace(id=value) for value in ("a", "b", "c", "d")]
    labels = {"a": "打开灯", "b": "关闭灯", "c": "打开空调", "d": "打开窗帘"}
    groups = ["ga", "gb", "gc", "gd"]
    folds = {"a": 0, "b": 1, "c": 1, "d": 0}

    result = _fold_prototypes_by_id(rows, labels, groups, folds, held_fold=0)

    assert result["a"] == ("关闭灯", "打开空调")
    assert result["b"] == ("打开空调",)
    assert "打开灯" not in result["a"]
    assert "打开窗帘" not in result["a"]


def test_prototype_features_reward_exact_domain_command():
    row = SimpleNamespace(
        texts={
            "primary": "打开灯光",
            "energy": "打开灯光",
            "tse": "打开灯光",
            "r3": "打开灯光",
            "sensevoice": "打开灯光",
            "whisper": "打开灯光",
        }
    )

    features = _prototype_features(
        row,
        "关闭空调。",
        "primary",
        ("关闭空调", "打开窗帘"),
    )

    assert features["qwen_prototype_exact"] == 1.0
    assert features["qwen_closer_than_all_candidates"] == 1.0
    assert features["qwen_minus_candidate_prototype"] > 0.0
