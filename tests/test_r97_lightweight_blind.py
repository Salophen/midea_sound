from __future__ import annotations

from xh202615.r97_lightweight_blind import _bootstrap_p05, build_blind_specs


def test_blind_specs_are_balanced_unique_and_novel() -> None:
    specs = build_blind_specs()
    assert len(specs) == 80
    assert len({spec.target for spec in specs}) == 80
    assert len({spec.voice for spec in specs}) == 3
    assert len({spec.template_group for spec in specs}) == 4
    assert {condition: sum(spec.condition == condition for spec in specs) for condition in {
        "clean", "white_snr15", "pink_snr10", "echo", "overlap_sir5"
    }} == {
        "clean": 16, "white_snr15": 16, "pink_snr10": 16, "echo": 16, "overlap_sir5": 16
    }


def test_bootstrap_is_deterministic_and_positive_for_uniform_gains() -> None:
    details = [{"saved_chars": 1} for _ in range(8)]
    assert _bootstrap_p05(details, seed=7, replicates=100) == 8.0
