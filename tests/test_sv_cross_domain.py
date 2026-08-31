import numpy as np
import pytest

from xh202615.sv_cross_domain import (
    binary_metrics,
    energy_vad_features,
    robust_topk_mean,
    sliding_window_spans,
    window_score_statistics,
)


def test_sliding_windows_cover_tail_without_short_fragment() -> None:
    spans = sliding_window_spans(16_000 * 3, window_seconds=1.5, hop_seconds=0.75)
    assert spans[0] == (0, 24_000)
    assert spans[-1] == (24_000, 48_000)
    assert all(stop - start == 24_000 for start, stop in spans)


def test_too_short_audio_has_no_valid_window() -> None:
    assert sliding_window_spans(1_000, minimum_window_seconds=0.5) == ()


def test_robust_topk_caps_isolated_maximum() -> None:
    values = [0.9, 0.4, 0.3, 0.2]
    assert robust_topk_mean(values, top_k=3) == pytest.approx((0.4 + 0.4 + 0.3) / 3)
    stats = window_score_statistics(values, top_k=3)
    assert stats["window_max"] == 0.9
    assert stats["window_topk_robust_mean"] < stats["window_max"]


def test_energy_vad_reports_finite_observable_features() -> None:
    audio = np.r_[np.zeros(8_000), np.ones(8_000, dtype=np.float32) * 0.1]
    features = energy_vad_features(audio)
    assert 0.0 <= features["vad_coverage"] <= 1.0
    assert features["speech_duration"] > 0
    assert np.isfinite(features["snr_proxy_db"])


def test_binary_metrics_far_and_frr() -> None:
    metrics = binary_metrics([0.9, 0.4, 0.8, 0.1], [1, 1, 0, 0], 0.5)
    assert metrics["far"] == pytest.approx(0.5)
    assert metrics["frr"] == pytest.approx(0.5)
