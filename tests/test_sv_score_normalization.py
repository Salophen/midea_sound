import numpy as np
import pytest

from xh202615.sv_score_normalization import (
    cohort_normalized_scores,
    normalized_centroid,
    select_session_diverse,
    session_balanced_centroid,
    trimmed_consistency_centroid,
)


def _row(utterance_id):
    return {"utterance_id": utterance_id, "path": f"{utterance_id}.wav"}


def test_session_diverse_round_robins_dates() -> None:
    rows = [
        _row("s_20260101000001"), _row("s_20260101000002"),
        _row("s_20260102000001"), _row("s_20260102000002"),
    ]
    selected = select_session_diverse(rows, count=2, salt="fixed")
    assert len({row["utterance_id"].split("_")[-1][:8] for row in selected}) == 2


def test_trimmed_centroid_reduces_outlier_influence() -> None:
    embeddings = np.asarray([[1.0, 0.0], [0.99, 0.1], [1.0, -0.1], [-1.0, 0.0]])
    plain = normalized_centroid(embeddings)
    trimmed = trimmed_consistency_centroid(embeddings, keep_fraction=0.75)
    assert trimmed[0] > plain[0]


def test_session_balanced_centroid_gives_dates_equal_weight() -> None:
    embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    balanced = session_balanced_centroid(embeddings, ["a", "a", "b"])
    assert balanced[0] == pytest.approx(balanced[1])


def test_cohort_margin_penalizes_nearby_impostor() -> None:
    cohort = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    result = cohort_normalized_scores(0.8, np.asarray([1.0, 0.0]), cohort)
    assert result["cohort_max_margin"] == pytest.approx(-0.2)
    assert result["cohort_top3_residual"] == pytest.approx(0.8)
