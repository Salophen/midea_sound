from __future__ import annotations

import numpy as np

from scripts.r101_lightweight_rule_safety_oof import (
    apply_safe_rules,
    build_rule_candidates,
    fit_safe_rules,
)


def test_rule_candidates_recover_concrete_edit_signature() -> None:
    model = {"span_replacements": {"丁": {"灯": 4}}, "context_replacements": {}}
    rows = build_rule_candidates(
        "打开丁", {"firered": "请打开丁"}, model,
        {"min_support": 1, "context_min_support": 3, "max_edits": 1, "candidate_cap": 16},
    )
    candidate = next(row for row in rows if row["text"] == "打开灯")
    assert "丁\0灯\0" + "1" in candidate["generic_rules"]
    assert "retain\0丁\0灯\0" + "1" in candidate["source_specific_rules"]
    assert candidate["max_support"] == 4


def test_safe_rule_fit_and_apply_uses_only_supported_positive_rule() -> None:
    candidates = [
        [{"text": "打开灯", "generic_rules": ("r",), "source_specific_rules": ("s",), "max_support": 3}],
        [{"text": "关闭灯", "generic_rules": ("r",), "source_specific_rules": ("s",), "max_support": 3}],
        [{"text": "开启灯", "generic_rules": ("r",), "source_specific_rules": ("s",), "max_support": 3}],
    ]
    gains = [np.asarray([1.0]), np.asarray([1.0]), np.asarray([1.0])]
    safe = fit_safe_rules(
        [0, 1], candidates, gains, scope="generic", min_count=2,
        min_net_gain=1, min_purity=0.75, min_mean_gain=0.0,
    )
    texts, realized, changed = apply_safe_rules(
        [2], ["开丁", "关丁", "启丁"], candidates, gains, safe, scope="generic"
    )
    assert texts == ["开启灯"]
    assert realized.tolist() == [1.0]
    assert changed == 1
