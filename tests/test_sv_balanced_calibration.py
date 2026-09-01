import numpy as np
import pytest

from xh202615.sv_balanced_calibration import (
    FEATURE_NAMES,
    apply_standardizer,
    calibration_features,
    weighted_standardizer,
)


def test_calibration_features_are_observable_and_finite() -> None:
    enrollment = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.9, -0.1]])
    values = calibration_features(
        enrollment, np.asarray([1.0, 0.0]), speech_duration=1.0, snr_proxy_db=12.0
    )
    assert tuple(values) == FEATURE_NAMES
    assert values["centroid_similarity"] > 0.99
    assert values["individual_range"] > 0.0
    assert values["log_speech_duration"] == pytest.approx(np.log(2.0))


def test_weighted_standardizer_respects_sample_mass() -> None:
    matrix = np.asarray([[0.0], [10.0]])
    mean, scale = weighted_standardizer(matrix, [9.0, 1.0])
    assert mean[0] == pytest.approx(1.0)
    transformed = apply_standardizer(matrix, mean, scale)
    weighted_mean = (9.0 * transformed[0, 0] + transformed[1, 0]) / 10.0
    assert weighted_mean == pytest.approx(0.0)


def test_calibration_features_reject_zero_norm_test() -> None:
    with pytest.raises(ValueError, match="zero-norm test"):
        calibration_features(
            np.eye(2), np.zeros(2), speech_duration=1.0, snr_proxy_db=1.0
        )
