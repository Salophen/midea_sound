"""Fail-closed contract for resolving speaker-gate gray-zone samples."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal


GateDecision = Literal["accept", "reject", "route"]
FinalDecision = Literal["accept", "reject", "route"]
_CAPABILITY_TOKEN = object()


@dataclass(frozen=True)
class SecondaryRouteEvidence:
    """Aggregate validation evidence attached to a secondary resolver."""

    resolver_id: str
    fresh_holdout: bool
    confident_false_accept_rate: float
    confident_false_reject_rate: float
    promotion_status: str
    _capability_token: object | None = None

    def is_eligible(self, *, max_confident_error: float = 0.01) -> bool:
        return (
            bool(self.resolver_id)
            and self.fresh_holdout
            and self.promotion_status == "PASS"
            and self._capability_token is _CAPABILITY_TOKEN
            and 0.0 <= self.confident_false_accept_rate <= max_confident_error
            and 0.0 <= self.confident_false_reject_rate <= max_confident_error
        )


def load_secondary_route_evidence(
    validation_report_path: str | Path,
    seal_path: str | Path,
) -> SecondaryRouteEvidence:
    """Load a capability only from a sealed, passing fresh-holdout report."""
    report_path = Path(validation_report_path).resolve(strict=True)
    resolved_seal = Path(seal_path).resolve(strict=True)
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    seal = json.loads(resolved_seal.read_text(encoding="utf-8"))
    digest = hashlib.sha256(report_bytes).hexdigest()
    if seal != {
        "schema_version": "sv_secondary_capability_seal_v1",
        "validation_report_sha256": digest,
    }:
        raise ValueError("secondary validation report seal mismatch")
    if report.get("schema_version") != "sv_secondary_fresh_holdout_validation_v1":
        raise ValueError("unexpected secondary validation schema")
    if not (
        report.get("status") == "SPEAKER_GATE_PASS"
        and report.get("fresh_holdout") is True
        and report.get("leakage_audit_status") == "PASS"
        and report.get("manifest_frozen") is True
        and report.get("all_conditions_pass") is True
    ):
        raise ValueError("secondary resolver has no passing fresh-holdout capability")
    metrics = report.get("metrics", {})
    return SecondaryRouteEvidence(
        resolver_id=str(report["resolver_id"]),
        fresh_holdout=True,
        confident_false_accept_rate=float(metrics["confident_false_accept_rate"]),
        confident_false_reject_rate=float(metrics["confident_false_reject_rate"]),
        promotion_status="PASS",
        _capability_token=_CAPABILITY_TOKEN,
    )


@dataclass(frozen=True)
class DifficultRouteResult:
    decision: FinalDecision
    reason: str
    primary_decision: GateDecision
    secondary_resolver_id: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_difficult_sample(
    primary_decision: GateDecision,
    *,
    secondary_decision: Literal["accept", "reject"] | None = None,
    secondary_evidence: SecondaryRouteEvidence | None = None,
    max_confident_error: float = 0.01,
) -> DifficultRouteResult:
    """Resolve a gate decision while preserving an unvalidated gray zone.

    Decisive primary outcomes pass through. A gray sample may leave ``route``
    only when a secondary resolver has passed a genuinely fresh holdout under
    the same error bound. Missing, contaminated or failing evidence cannot turn
    a gray sample into accept/reject.
    """
    if primary_decision not in {"accept", "reject", "route"}:
        raise ValueError("unsupported primary gate decision")
    if primary_decision != "route":
        return DifficultRouteResult(
            decision=primary_decision,
            reason="primary_gate_decisive",
            primary_decision=primary_decision,
            secondary_resolver_id=None,
        )
    if secondary_decision is None or secondary_evidence is None:
        return DifficultRouteResult("route", "secondary_not_available", "route", None)
    if secondary_decision not in {"accept", "reject"}:
        raise ValueError("secondary decision must be accept or reject")
    if not secondary_evidence.is_eligible(max_confident_error=max_confident_error):
        return DifficultRouteResult(
            "route",
            "secondary_not_fresh_or_not_promoted",
            "route",
            secondary_evidence.resolver_id or None,
        )
    return DifficultRouteResult(
        decision=secondary_decision,
        reason="fresh_holdout_validated_secondary",
        primary_decision="route",
        secondary_resolver_id=secondary_evidence.resolver_id,
    )
