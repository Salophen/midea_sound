from __future__ import annotations

import numpy as np


def test_r93_candidate_features_are_finite_and_label_free():
    from scripts.r93_joint_candidate_utility_oof import FEATURE_NAMES, _candidate_feature

    candidates = {
        "r3": "打开空调", "primary": "打开空调", "energy": "打开空调",
        "tse": "打开空掉", "sensevoice": "打开空调", "whisper": "打开空调",
        "qwen_hot": "打开空调", "qwen_nohot": "打开空调", "qwen_cap25": "打开空调",
        "firered": "打开空调", "whisper_corrected": "打开空调",
        "funasr_hot50": "打开空调", "funasr_cap25": "打开空调",
    }
    values = _candidate_feature(
        "r3", candidates["r3"], "打开空掉", candidates,
        {"presence_score": float("nan")},
        {"classifier_score": 0.2, "regressor_score": -0.1},
        {"median_rank": 0.8},
    )
    assert len(values) == len(FEATURE_NAMES)
    assert np.isfinite(values).all()


def test_r93_apply_scores_never_selects_empty_or_same_text():
    from scripts.r93_joint_candidate_utility_oof import MODEL_SOURCES, _apply_scores

    row = {source: "" for source in MODEL_SOURCES}
    row["retain"] = "打开空调"
    row["r3"] = "打开空调"
    row["primary"] = "关闭空调"
    scores = np.zeros((1, len(MODEL_SOURCES)), dtype=np.float64)
    scores[0, MODEL_SOURCES.index("qwen_hot")] = 10.0  # empty: forbidden
    scores[0, MODEL_SOURCES.index("r3")] = 9.0  # normalized tie: forbidden
    scores[0, MODEL_SOURCES.index("primary")] = 8.0
    targets = np.full((1, len(MODEL_SOURCES)), np.nan, dtype=np.float32)
    targets[0, MODEL_SOURCES.index("primary")] = 2.0
    sources, texts, gains = _apply_scores(
        [0], scores, 0.5, [row], targets, np.asarray([True]),
    )
    assert sources == ["primary"]
    assert texts == ["关闭空调"]
    assert gains.tolist() == [2]


def test_r93_empty_text_safety_only_turns_accept_off():
    from xh202615.r93_safety import reject_empty_accepted_texts

    accepted, changed = reject_empty_accepted_texts(
        [True, True, False], ["有效文本", " 。 ", ""],
    )
    assert accepted == [True, False, False]
    assert changed == 1
