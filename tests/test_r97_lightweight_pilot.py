from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from xh202615.r97_lightweight_pilot import apply_condition, build_pilot_specs


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs/r97_lightweight_pilot.json"


def test_pilot_specs_are_exact_balanced_and_disjoint() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    specs = build_pilot_specs(config)
    assert len(specs) == 200
    assert {split: sum(spec.split == split for spec in specs) for split in ("train", "valid", "test")} == {
        "train": 120,
        "valid": 40,
        "test": 40,
    }
    assert {condition: sum(spec.condition == condition for spec in specs) for condition in config["conditions"]} == {
        condition: 40 for condition in config["conditions"]
    }
    voice_split = {}
    template_split = {}
    for spec in specs:
        assert voice_split.setdefault(spec.voice, spec.split) == spec.split
        assert template_split.setdefault(spec.template_group, spec.split) == spec.split
    assert len({spec.target for spec in specs}) == 200


def test_signal_conditions_are_deterministic_and_nonempty() -> None:
    samples = np.sin(np.linspace(0, 20, 16000)) * 0.2
    distractor = np.cos(np.linspace(0, 15, 12000)) * 0.1
    for condition in ("clean", "white_snr15", "pink_snr10", "echo", "overlap_sir5"):
        first = apply_condition(samples, condition, rng=np.random.default_rng(7), distractor=distractor)
        second = apply_condition(samples, condition, rng=np.random.default_rng(7), distractor=distractor)
        assert first.size >= samples.size
        assert np.max(np.abs(first)) > 0
        assert np.array_equal(first, second)


def test_changed_network_policy_fails_closed() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["policy"]["network_downloads"] = "allowed"
    with pytest.raises(ValueError, match="forbidden"):
        build_pilot_specs(config)
