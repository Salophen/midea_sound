from __future__ import annotations

import numpy as np

from xh202615.r28_text_error_ranker import apply_text_error_ranker


def test_apply_text_error_ranker_respects_margin_and_incumbent() -> None:
    predictions = np.asarray(
        [
            [1.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [2.8, 3.0, 4.0, 5.0, 6.0, 7.0],
        ]
    )
    assert apply_text_error_ranker(("r3", "r3"), predictions, margin=0.5) == (
        "primary",
        "r3",
    )
