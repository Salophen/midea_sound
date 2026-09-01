import numpy as np
import pytest

from xh202615.sv_cross_view_metric import (
    apply_bounded_low_rank_projection,
    apply_low_rank_projection,
    cross_view_weights,
    himia_capture_slot,
)


def test_himia_capture_slot_aligns_microphone_blocks() -> None:
    assert himia_capture_slot({"utterance": "0801", "speed": "N"}) == 1
    assert himia_capture_slot({"utterance": "0481", "speed": "N"}) == 1
    assert himia_capture_slot({"utterance": "0821", "speed": "F"}) == 21
    assert himia_capture_slot({"utterance": "0841", "speed": "S"}) == 41
    with pytest.raises(ValueError, match="speed/slot mismatch"):
        himia_capture_slot({"utterance": "0821", "speed": "N"})


def test_cross_view_weights_do_not_multiply_six_view_groups() -> None:
    rows = []
    for dataset, views in (("himia", 2), ("magic", 6)):
        for view in range(views):
            rows.append({
                "dataset": dataset,
                "speaker_id": f"{dataset}:s1",
                "stratum": "one",
                "source_group_id": f"{dataset}:g1",
                "view_id": f"{dataset}:v{view}",
            })
    weights = cross_view_weights(rows)
    assert sum(weights) == pytest.approx(1.0)
    for dataset in ("himia", "magic"):
        assert sum(
            weight for row, weight in zip(rows, weights) if row["dataset"] == dataset
        ) == pytest.approx(0.5)


def test_zero_low_rank_residual_is_identity_normalization() -> None:
    values = np.asarray([[3.0, 4.0], [0.0, 2.0]])
    residual = np.zeros((2, 1))
    projected = apply_low_rank_projection(values, residual, residual)
    np.testing.assert_allclose(projected, values / np.linalg.norm(values, axis=1)[:, None])


def test_bounded_projection_limits_per_embedding_displacement() -> None:
    values = np.eye(3)
    left = np.asarray([[10.0], [20.0], [30.0]])
    right = np.asarray([[40.0], [50.0], [60.0]])
    projected = apply_bounded_low_rank_projection(
        values, left, right, residual_scale=0.05
    )
    baseline = values / np.linalg.norm(values, axis=1)[:, None]
    assert np.max(np.linalg.norm(projected - baseline, axis=1)) <= 0.051
