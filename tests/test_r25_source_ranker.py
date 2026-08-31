from __future__ import annotations

import numpy as np


def test_source_ranker_fit_predict_and_margin():
    from xh202615.r10_selector import CandidateRow
    from xh202615.r11_pvad_oracle import JoinedPvadRow
    from xh202615.r25_source_ranker import (
        apply_source_ranker,
        fit_source_ranker,
        predict_source_errors,
    )

    rows = []
    joined = []
    labels = {}
    groups = []
    for index in range(90):
        sample_id = str(index)
        good = "打开空调" if index % 2 else "关闭空调"
        bad = "背景声音很长"
        rows.append(
            CandidateRow(
                id=sample_id,
                split="pos",
                label=good,
                r3_text=bad,
                primary_text=good,
                energy_text=bad,
                tse_text=bad,
                sensevoice_text=bad,
                whisper_text=bad,
            )
        )
        joined.append(
            JoinedPvadRow(
                id=sample_id,
                group=f"g{index}",
                target_present=1,
                pvad={"presence_score": 1.0},
                e0={"primary_length": float(len(good))},
                source_digest="a" * 64,
            )
        )
        labels[sample_id] = good
        groups.append(f"g{index}")
    model = fit_source_ranker(rows, joined, labels, groups, seed=7)
    predicted = predict_source_errors(model, rows[:3], joined[:3])
    assert predicted.shape == (3, 6)
    actions = apply_source_ranker(["sensevoice"] * 3, predicted, margin=0.0)
    assert actions == ("primary",) * 3
    assert model.to_public_dict()["fit_positive_rows"] == 90
