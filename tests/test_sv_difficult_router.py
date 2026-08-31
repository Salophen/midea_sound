import hashlib
import json

import pytest

from xh202615.sv_difficult_router import (
    SecondaryRouteEvidence,
    load_secondary_route_evidence,
    resolve_difficult_sample,
)


def _evidence(**overrides):
    values = {
        "resolver_id": "secondary-v1",
        "fresh_holdout": True,
        "confident_false_accept_rate": 0.005,
        "confident_false_reject_rate": 0.006,
        "promotion_status": "PASS",
    }
    values.update(overrides)
    return SecondaryRouteEvidence(**values)


def test_primary_decisions_pass_through() -> None:
    assert resolve_difficult_sample("accept").decision == "accept"
    assert resolve_difficult_sample("reject").decision == "reject"


def test_gray_zone_stays_routed_without_secondary() -> None:
    result = resolve_difficult_sample("route")
    assert result.decision == "route"
    assert result.reason == "secondary_not_available"


@pytest.mark.parametrize(
    "evidence",
    [
        _evidence(fresh_holdout=False),
        _evidence(promotion_status="BLOCKED_FRESH_HOLDOUT_REQUIRED"),
        _evidence(confident_false_accept_rate=0.02),
        _evidence(confident_false_reject_rate=0.02),
    ],
)
def test_unqualified_secondary_cannot_override_gray(evidence) -> None:
    assert resolve_difficult_sample(
        "route", secondary_decision="accept", secondary_evidence=evidence
    ).decision == "route"


def _sealed_capability(tmp_path):
    report = {
        "schema_version": "sv_secondary_fresh_holdout_validation_v1",
        "status": "SPEAKER_GATE_PASS",
        "fresh_holdout": True,
        "leakage_audit_status": "PASS",
        "manifest_frozen": True,
        "all_conditions_pass": True,
        "resolver_id": "secondary-v1",
        "metrics": {
            "confident_false_accept_rate": 0.005,
            "confident_false_reject_rate": 0.006,
        },
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    seal_path = tmp_path / "seal.json"
    seal_path.write_text(json.dumps({
        "schema_version": "sv_secondary_capability_seal_v1",
        "validation_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    return load_secondary_route_evidence(report_path, seal_path)


def test_plain_fields_cannot_forge_capability() -> None:
    assert not _evidence().is_eligible()


def test_fresh_promoted_secondary_may_resolve_gray(tmp_path) -> None:
    result = resolve_difficult_sample(
        "route", secondary_decision="reject", secondary_evidence=_sealed_capability(tmp_path)
    )
    assert result.decision == "reject"
    assert result.secondary_resolver_id == "secondary-v1"


def test_environment_and_debug_names_cannot_bypass_capability(monkeypatch) -> None:
    monkeypatch.setenv("SECONDARY_RESOLVER_VALIDATED", "true")
    monkeypatch.setenv("SV_DEBUG_FORCE_ACCEPT", "1")
    result = resolve_difficult_sample(
        "route", secondary_decision="accept", secondary_evidence=_evidence()
    )
    assert result.decision == "route"


@pytest.mark.parametrize("bypass", [{"validated": True}, {"debug": True}, {"force": "accept"}])
def test_config_or_cli_style_kwargs_are_not_a_capability(bypass) -> None:
    with pytest.raises(TypeError):
        resolve_difficult_sample("route", secondary_decision="accept", **bypass)


def test_tampered_report_cannot_unlock(tmp_path) -> None:
    evidence = _sealed_capability(tmp_path)
    assert evidence.is_eligible()
    report_path = tmp_path / "report.json"
    report = json.loads(report_path.read_text())
    report["resolver_id"] = "tampered"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="seal mismatch"):
        load_secondary_route_evidence(report_path, tmp_path / "seal.json")
