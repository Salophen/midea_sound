from pathlib import Path

import numpy as np

from xh202615.himia_sv import (
    binomial_upper_confidence_bound,
    calibrate_dual_threshold_ucb,
    calibrate_dual_threshold,
    conditioned_dual_threshold_metrics,
    conditioned_threshold_metrics,
    dual_threshold_metrics,
    verification_metrics,
)


def test_verification_metrics_separable_scores() -> None:
    scores = np.asarray([0.8, 0.9, 0.7, 0.1, 0.2, 0.3])
    labels = np.asarray([1, 1, 1, 0, 0, 0])
    metrics = verification_metrics(scores, labels)
    assert metrics["auc"] == 1.0
    assert metrics["eer"] == 0.0
    assert metrics["false_accept_rate"] == 0.0
    assert metrics["false_reject_rate"] == 0.0


def test_verification_metrics_handles_ties_without_quadratic_comparison() -> None:
    scores = np.asarray([0.8, 0.8, 0.3, 0.3])
    labels = np.asarray([1, 0, 1, 0])
    metrics = verification_metrics(scores, labels)
    assert metrics["auc"] == 0.5


def test_dual_threshold_calibration_and_metrics() -> None:
    scores = np.asarray([0.70, 0.75, 0.80, 0.85, 0.10, 0.15, 0.20, 0.25])
    labels = np.asarray([1, 1, 1, 1, 0, 0, 0, 0])
    calibration = calibrate_dual_threshold(scores, labels, max_confident_error=0.01)
    low = float(calibration["low_reject_threshold"])
    high = float(calibration["high_accept_threshold"])
    assert low <= high
    metrics = dual_threshold_metrics(scores, labels, low=low, high=high)
    assert metrics["confident_false_accept_rate"] == 0.0
    assert metrics["confident_false_reject_rate"] == 0.0


def test_metric_rejects_single_class() -> None:
    try:
        verification_metrics([0.1, 0.2], [1, 1])
    except ValueError as exc:
        assert "both target and nontarget" in str(exc)
    else:
        raise AssertionError("single-class labels were accepted")


def test_conditioned_threshold_metrics() -> None:
    scores = [0.8, 0.6, 0.4, 0.2]
    labels = [1, 1, 0, 0]
    thresholds = [0.7, 0.5, 0.5, 0.3]
    metrics = conditioned_threshold_metrics(scores, labels, thresholds)
    assert metrics["accuracy"] == 1.0
    dual = conditioned_dual_threshold_metrics(
        scores,
        labels,
        low_thresholds=[0.3, 0.3, 0.3, 0.3],
        high_thresholds=[0.7, 0.7, 0.7, 0.7],
    )
    assert dual["confident_false_accept_rate"] == 0.0
    assert dual["confident_false_reject_rate"] == 0.0


def test_binomial_ucb_is_more_conservative_than_empirical_rate() -> None:
    assert 0.002 < binomial_upper_confidence_bound(0, 1000) < 0.004
    assert binomial_upper_confidence_bound(10, 1000) > 0.01


def test_ucb_dual_calibration_respects_requested_upper_bound() -> None:
    positive = np.linspace(0.2, 0.9, 1000)
    negative = np.linspace(-0.2, 0.5, 1000)
    calibration = calibrate_dual_threshold_ucb(
        np.concatenate([positive, negative]),
        np.concatenate([np.ones(1000), np.zeros(1000)]),
        max_confident_error=0.01,
        confidence=0.95,
    )
    assert calibration["false_accept_upper_bound"] <= 0.01
    assert calibration["false_reject_upper_bound"] <= 0.01
    assert calibration["allowed_false_accepts"] < 10
    assert calibration["allowed_false_rejects"] < 10
