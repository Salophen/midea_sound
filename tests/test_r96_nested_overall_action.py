from __future__ import annotations

import numpy as np


def test_r96_apply_can_choose_reject_and_never_accept_empty():
    from scripts.r96_nested_overall_action_oof import ACTIONS, _apply

    texts = [{action: "" for action in ACTIONS}]
    texts[0]["retain"] = "打开空调"
    scores = np.zeros((1, len(ACTIONS)), dtype=np.float64)
    scores[0, ACTIONS.index("qwen_hot")] = 10.0  # empty, skipped
    scores[0, ACTIONS.index("reject")] = 9.0
    targets = np.zeros((1, len(ACTIONS)), dtype=np.float64)
    targets[0, ACTIONS.index("reject")] = 3.0
    actions, selected, gains = _apply(
        [0], scores, 0.5, ["retain"], texts, targets,
    )
    assert actions == ["reject"]
    assert selected == [""]
    assert gains.tolist() == [3.0]
