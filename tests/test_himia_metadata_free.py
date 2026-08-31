import numpy as np

from xh202615.himia_metadata_free import (
    adaptive_snorm_scores,
    apply_metadata_free_gate,
    fit_metadata_free_gate,
    quality_bin,
)


def test_adaptive_snorm_ranks_larger_raw_score_higher_with_same_cohort() -> None:
    cohort = np.tile(np.linspace(-0.2, 0.3, 10), (2, 1))
    normalized = adaptive_snorm_scores(np.array([0.4, 0.8]), cohort, cohort, top_k=5)
    assert normalized[1] > normalized[0]


def test_quality_bin_uses_only_observable_features() -> None:
    cuts = {"rms_dbfs": -30.0, "dynamic_range_db": 20.0}
    assert quality_bin({"rms_dbfs": -40.0, "dynamic_range_db": 25.0}, cuts) == "low_energy:high_dynamics"


def test_fit_and_apply_quality_gate() -> None:
    scores = np.r_[np.linspace(0.4, 0.9, 1000), np.linspace(-0.2, 0.3, 1000)]
    labels = np.r_[np.ones(1000), np.zeros(1000)]
    features = [
        {"rms_dbfs": -40.0 if i % 2 else -20.0, "dynamic_range_db": 10.0 if i % 3 else 30.0}
        for i in range(2000)
    ]
    model = fit_metadata_free_gate(
        scores,
        labels,
        features,
        quality_conditioned=True,
        max_confident_error=0.01,
        confidence=0.95,
    )
    low, high = apply_metadata_free_gate(model, features)
    assert low.shape == scores.shape
    assert high.shape == scores.shape
    assert np.all(low <= high)
