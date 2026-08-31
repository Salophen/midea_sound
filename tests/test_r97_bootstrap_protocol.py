from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.r97_bootstrap_protocol import build_protocol_seal, main


REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN = REPO_ROOT / "configs/r97_public_asr_plan.json"


def test_protocol_seal_is_fail_closed_and_does_not_claim_training_ready(tmp_path: Path) -> None:
    seal = build_protocol_seal(PLAN, tmp_path / "missing-public")
    assert seal["policy"]["training_scope"] == "public_and_independent_only"
    assert seal["sealed_validation_guard"] == {
        "usage": "forbidden",
        "labels_read": False,
        "predictions_generated": False,
    }
    assert seal["readiness"]["p0_protocol_frozen"] is True
    assert seal["readiness"]["p2_public_data_present"] is False
    assert seal["readiness"]["p3_training_authorized"] is False


def test_bootstrap_output_is_immutable(tmp_path: Path) -> None:
    output = tmp_path / "seal"
    assert main(["--plan", str(PLAN), "--public-root", str(tmp_path / "public"), "--output-root", str(output)]) == 0
    payload = json.loads((output / "protocol_seal.json").read_text())
    assert payload["schema_version"] == "r97_protocol_seal_v1"
    with pytest.raises(FileExistsError):
        main(["--plan", str(PLAN), "--public-root", str(tmp_path / "public"), "--output-root", str(output)])


def test_non_audio_resource_does_not_unlock_public_data_gate(tmp_path: Path) -> None:
    public_root = tmp_path / "public"
    resource = public_root / "aishell_1/resource_aishell/speaker.info"
    resource.parent.mkdir(parents=True)
    resource.write_text("speaker metadata")
    seal = build_protocol_seal(PLAN, public_root)
    aishell = seal["public_data"]["datasets"]["aishell_1"]
    assert aishell["present"] is True
    assert aishell["audio_present"] is False
    assert seal["readiness"]["p2_public_data_present"] is False
