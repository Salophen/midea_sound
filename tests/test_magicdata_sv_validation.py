import pytest

from xh202615.magicdata_sv_validation import (
    external_metrics_from_score_rows,
    metrics_from_score_rows,
)


def test_metrics_from_score_rows_respects_open_gray_interval() -> None:
    rows = [
        {"raw": "0.9", "label": "target", "low": "0.3", "high": "0.7"},
        {"raw": "0.2", "label": "nontarget", "low": "0.3", "high": "0.7"},
        {"raw": "0.5", "label": "target", "low": "0.3", "high": "0.7"},
        {"raw": "0.5", "label": "nontarget", "low": "0.3", "high": "0.7"},
    ]
    metrics = metrics_from_score_rows(rows)
    assert metrics["decided_coverage"] == pytest.approx(0.5)
    assert metrics["decided_accuracy"] == pytest.approx(1.0)
    assert metrics["route_rate"] == pytest.approx(0.5)


def test_external_metrics_uses_score_column() -> None:
    rows = [
        {"score": "0.8", "label": "target", "low": "0.3", "high": "0.7"},
        {"score": "0.2", "label": "nontarget", "low": "0.3", "high": "0.7"},
    ]
    metrics = external_metrics_from_score_rows(rows)
    assert metrics["decided_coverage"] == pytest.approx(1.0)
    assert metrics["decided_accuracy"] == pytest.approx(1.0)
