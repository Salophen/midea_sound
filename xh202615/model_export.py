"""Export/load the fitted R12 decision stack for offline submission runtimes.

The evaluation machine has neither Dataset-A labels nor the training caches,
so the deployable runtime must ship the *fitted* gate/router/text-presence
objects plus the frozen selection metadata instead of refitting from an
artifact. Pickling is deliberate: every payload member is either a fitted
scikit-learn estimator, a frozen scalar configuration, or a label-free digest;
no Dataset-A reference text enters the bundle (``JoinedPvadRow`` carries only
the binary ``target_present``).

The inference semantics are exactly those of
``scripts/r12_dataa_internal_eval.py::evaluate``: router chooses the candidate
action, the calibrated gate (with the frozen text-fusion model/weight and
threshold) decides accept/reject.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .r10_selector import CandidateRow
from .r11_pvad_oracle import JoinedPvadRow
from .r12_calibrated_gate import (
    BASE_MODELS as _BASE_MODEL_NAMES,
    FrozenGateSelection,
    TrainCalibratedGate,
    predict_with_selection,
)
from .r12_candidate_router import (
    TrainCandidateRouter,
    predict_router_actions,
    router_action_order,
)
from .r12_text_presence import TrainTextPresence, predict_text_presence
from .r15_whisper_override import (
    TrainWhisperOverride,
    apply_whisper_override,
    predict_whisper_gain,
)


_BUNDLE_SCHEMA_VERSION = "v2"
_SUPPORTED_BUNDLE_SCHEMA_VERSIONS = {"v1", "v2"}


@dataclass(frozen=True)
class SubmissionBundle:
    """Everything ``predict_texts`` needs at deployment time."""

    schema_version: str
    selection: FrozenGateSelection
    gate: TrainCalibratedGate
    router: TrainCandidateRouter
    text: TrainTextPresence
    provenance: Mapping[str, object]
    whisper_override: TrainWhisperOverride | None = None
    whisper_override_margin: float | None = None

    def validate(self) -> None:
        """Cross-check frozen metadata against the bundled fitted objects."""
        if self.schema_version not in _SUPPORTED_BUNDLE_SCHEMA_VERSIONS:
            raise ValueError("submission bundle schema version is invalid")
        selection = self.selection
        if selection.selected_model_name not in {
            *_BASE_MODEL_NAMES,
            "blend",
            "text_gate_fusion",
            "reject_all",
        }:
            raise ValueError("frozen selection references an unknown model family")
        if isinstance(selection.threshold, str):
            if selection.threshold != "reject_all":
                raise ValueError("frozen threshold marker is invalid")
        elif not np.isfinite(selection.threshold) or selection.threshold < 0:
            raise ValueError("frozen threshold must be a finite nonnegative number")
        if not np.isfinite(selection.selected_blend_weight) or not 0.0 <= selection.selected_blend_weight <= 1.0:
            raise ValueError("frozen blend/fusion weight must lie in [0, 1]")
        coefficient_count = int(np.asarray(self.gate.calibrator.coef_).size)
        if len(selection.calibrator_coefficients) != coefficient_count:
            # Stored coefficients are select-stage provenance; the runtime
            # always scores through the bundled gate's own refit calibrator,
            # so only the geometry must agree.
            raise ValueError("frozen calibrator coefficient geometry disagrees with the bundled gate")
        if selection.feature_schema_digest != self.gate.feature_schema_digest:
            raise ValueError("frozen feature schema digest disagrees with the bundled gate")
        if selection.base_parameters_digest != self.gate.base_parameters_digest:
            raise ValueError("frozen parameter digest disagrees with the bundled gate")
        # The fitted schema, rather than the current experimental default, is
        # the action-order source of truth.  This keeps the adopted R14
        # five-way bundle loadable while allowing R15 six-way experiments.
        actions_in_model = router_action_order(self.router)
        declared_actions = self.provenance.get("router_action_order")
        if declared_actions is not None and list(declared_actions) != list(actions_in_model):
            raise ValueError(
                "submission bundle router action order disagrees with provenance: "
                f"model={list(actions_in_model)} provenance={declared_actions}"
            )
        override = getattr(self, "whisper_override", None)
        margin = getattr(self, "whisper_override_margin", None)
        if (override is None) != (margin is None):
            raise ValueError("Whisper override model and margin must be present together")
        if override is not None:
            if self.schema_version != "v2":
                raise ValueError("Whisper override requires submission bundle schema v2")
            if tuple(actions_in_model) != tuple(override.to_public_dict()["base_action_order"]):
                raise ValueError("Whisper override base action order disagrees with the bundled router")
            if not np.isfinite(float(margin)):
                raise ValueError("Whisper override margin must be finite")


def export_submission_bundle(
    output_path: Path,
    *,
    selection: FrozenGateSelection,
    gate: TrainCalibratedGate,
    router: TrainCandidateRouter,
    text: TrainTextPresence,
    provenance: Mapping[str, object],
    whisper_override: TrainWhisperOverride | None = None,
    whisper_override_margin: float | None = None,
) -> Path:
    """Atomically publish a fitted submission bundle (fail-closed on overwrite)."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"submission bundle already exists: {output_path}")
    bundle = SubmissionBundle(
        schema_version=_BUNDLE_SCHEMA_VERSION,
        selection=selection,
        gate=gate,
        router=router,
        text=text,
        provenance=dict(provenance),
        whisper_override=whisper_override,
        whisper_override_margin=whisper_override_margin,
    )
    bundle.validate()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.with_name(output_path.name + ".staging")
    try:
        with staging.open("wb") as handle:
            pickle.dump(bundle, handle, protocol=5)
        staging.replace(output_path)
    finally:
        if staging.exists():
            staging.unlink()
    return output_path


def load_submission_bundle(path: Path) -> SubmissionBundle:
    bundle = pickle.loads(Path(path).read_bytes())
    if not isinstance(bundle, SubmissionBundle):
        raise ValueError("submission bundle payload is not a SubmissionBundle")
    bundle.validate()
    return bundle


def predict_texts(
    bundle: SubmissionBundle,
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
) -> list[str]:
    """Return one output string per row: routed text when accepted, else ""."""
    if len(rows) != len(joined_rows):
        raise ValueError("rows and joined_rows must align")
    joined_by_id = {item.id: item for item in joined_rows}
    aligned_joined = [joined_by_id[row.id] for row in rows]
    actions = predict_router_actions(bundle.router, rows, aligned_joined)
    override = getattr(bundle, "whisper_override", None)
    if override is not None:
        gains = predict_whisper_gain(override, rows, aligned_joined, actions)
        actions = apply_whisper_override(
            actions,
            gains,
            rows,
            margin=float(bundle.whisper_override_margin),
        )
    decisions = predict_with_selection(
        bundle.gate,
        bundle.selection,
        aligned_joined,
        text_scores=predict_text_presence(bundle.text, rows),
    )
    outputs: list[str] = []
    for row, decision, action in zip(rows, decisions, actions):
        if not action or action == "reject":
            outputs.append("")
            continue
        outputs.append(row.texts[action] if bool(decision) else "")
    return outputs


# Silence unused-import lint for names re-exported for downstream tooling.
__all__ = [
    "_BASE_MODEL_NAMES",
    "SubmissionBundle",
    "export_submission_bundle",
    "load_submission_bundle",
    "predict_texts",
]
