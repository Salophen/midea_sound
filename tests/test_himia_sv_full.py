from pathlib import Path

import pytest

from xh202615.himia_sv_full import build_official_trials_for_mic, gate_decision
from xh202615.himia_sv_robust import cross_microphone_envelope, effective_threshold


def test_dual_gate_routes_only_the_open_gray_interval() -> None:
    assert gate_decision(0.2, low=0.2, high=0.8) == "reject"
    assert gate_decision(0.5, low=0.2, high=0.8) == "route"
    assert gate_decision(0.8, low=0.2, high=0.8) == "accept"
    with pytest.raises(ValueError, match="low threshold"):
        gate_decision(0.5, low=0.8, high=0.2)


def test_cross_microphone_envelope_is_conservative() -> None:
    thresholds = {
        "trials_mic": {
            "04": {"2": {"low_reject_threshold": 0.2, "high_accept_threshold": 0.7}},
            "15": {"2": {"low_reject_threshold": 0.1, "high_accept_threshold": 0.8}},
        }
    }
    envelope = cross_microphone_envelope(thresholds, protocol="trials_mic", points=["2"])
    assert envelope["2"] == {"low_reject_threshold": 0.1, "high_accept_threshold": 0.8}
    low, high, source = effective_threshold(
        thresholds,
        {"trials_mic": envelope},
        protocol="trials_mic",
        mic="15",
        point="2",
        target_protocol="trials_mic",
        target_mics=["15"],
    )
    assert (low, high, source) == (0.1, 0.8, "cross_microphone_dev_envelope")


def test_full_trial_expansion_uses_same_mic_for_both_wildcards(tmp_path: Path) -> None:
    test_root = tmp_path / "test"
    wav_root = test_root / "wav"
    wav_root.mkdir(parents=True)
    enroll = "SV0001_2_{}_N0001.wav"
    test = "SV0001_5_{}_N0002.wav"
    (wav_root / enroll.replace("{}", "03")).touch()
    (wav_root / test.replace("{}", "03")).touch()
    (test_root / "trials_1m").write_text(f"{enroll} {test} target\n")
    trials = build_official_trials_for_mic(test_root, protocol="trials_1m", mic="03")
    assert len(trials) == 1
    assert trials[0].enroll_path.name == "SV0001_2_03_N0001.wav"
    assert trials[0].test_path.name == "SV0001_5_03_N0002.wav"
