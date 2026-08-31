import numpy as np

from xh202615.magicdata_rirs_pilot import add_noise, apply_rir, peak_limit


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def test_add_noise_reaches_requested_snr() -> None:
    rng = np.random.default_rng(7)
    clean = rng.normal(0, 0.1, 16000).astype(np.float32)
    noise = rng.normal(0, 0.1, 8000).astype(np.float32)
    mixed = add_noise(clean, noise, snr_db=10.0, offset=17)
    added = mixed - clean
    measured = 20 * np.log10(_rms(clean) / _rms(added))
    assert abs(measured - 10.0) < 0.05


def test_rir_and_peak_limit_are_finite() -> None:
    clean = np.zeros(1600, dtype=np.float32)
    clean[10:20] = 0.5
    rir = np.asarray([1.0, 0.5, 0.25], dtype=np.float32)
    reverberant = apply_rir(clean, rir)
    assert reverberant.size == clean.size + rir.size - 1
    limited = peak_limit(reverberant * 20)
    assert np.isfinite(limited).all()
    assert np.max(np.abs(limited)) <= 0.980001
