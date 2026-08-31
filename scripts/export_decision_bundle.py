"""Export the fitted decision bundle for offline submission runtimes.

Mirrors ``r12_dataa_internal_eval.py::evaluate`` refit semantics exactly —
gate/router/text-presence are refit on train+validation and the frozen
selection supplies model/threshold/fusion-weight provenance — without ever
touching internal-test labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import (
    _common,
    _fit,
    _join,
    _load_labels,
    _load_selection,
    _maybe_attach_extra,
    expand_train_labels,
)
from xh202615.model_export import export_submission_bundle
from xh202615.r12_candidate_router import predict_router_actions, router_action_order
from xh202615.r15_whisper_override import (
    fit_train_whisper_override,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--bundle-output", type=Path, required=True)
    parser.add_argument(
        "--whisper-override-selection",
        type=Path,
        default=None,
        help="Optional adopted R15-B validation result; fits and bundles its Whisper override",
    )
    parser.add_argument(
        "--extra-cache-root",
        type=Path,
        default=None,
        help="Optional R13 extra-feature cache; required when the selection artifact was built with v3 gate semantics",
    )
    parser.add_argument(
        "--router-confidence-features",
        action="store_true",
        dest="router_conf_features",
        help="Refit the router with the R14-B candidate decoder-confidence block (requires --extra-cache-root)",
    )
    args = parser.parse_args(argv)
    if args.router_conf_features and args.extra_cache_root is None:
        raise ValueError(
            "--router-confidence-features requires --extra-cache-root: the confidence "
            "block reads the R13 extra family and is all-zero without it"
        )

    artifact = _load_selection(args.selection_input)
    rows, lineage, split, roles, groups, records, cache_manifest = _common(args)

    train_parents = [sid for sid, role in split.roles_by_id.items() if role == "train"]
    train_labels = expand_train_labels(
        _load_labels(args.train_labels, train_parents, "train"),
        {sid: (item.parent_id, item.augmentation_id, item.role) for sid, item in lineage.items()},
    )
    validation_rows = [row for row in rows if roles[row.id] == "validation"]
    validation_labels = _load_labels(
        args.validation_labels, [row.id for row in validation_rows], "validation"
    )
    all_labels = {row.id: None for row in rows}
    all_labels.update(train_labels)
    all_labels.update(validation_labels)

    joined = _join(rows, groups, records, cache_manifest, all_labels)
    joined, extra_schema = _maybe_attach_extra(joined, args.extra_cache_root)
    selection = artifact["selection"]
    frozen_router_actions = selection.get("router", {}).get("action_order")
    if not isinstance(frozen_router_actions, list):
        raise ValueError("selection artifact has no frozen router action order")
    gate, router, text, fit_rows, fit_joined = _fit(
        rows, joined, all_labels, roles, include_validation=True, extra_schema=extra_schema,
        router_conf_features=args.router_conf_features,
        router_action_order=frozen_router_actions,
    )

    from xh202615.r12_calibrated_gate import FrozenGateSelection

    if ("candidate_has_confidence" in router.feature_schema) != (
        "candidate_has_confidence" in selection["router"]["feature_schema"]
    ):
        raise ValueError(
            "router confidence-feature variant disagrees with the selection artifact; "
            "pass --router-confidence-features to reproduce its refit semantics"
        )

    if gate.feature_schema_digest != str(selection["feature_schema_digest"]):
        raise ValueError(
            "refit gate feature schema digest differs from the frozen selection; "
            "--extra-cache-root state does not match this selection artifact"
        )
    frozen = FrozenGateSelection(
        base_model_names=tuple(selection["base_model_names"]),
        base_parameters_digest=str(selection["base_parameters_digest"]),
        feature_schema_digest=str(selection["feature_schema_digest"]),
        calibrator_coefficients=tuple(float(c) for c in selection["calibrator"]["coefficients"]),
        calibrator_intercept=float(selection["calibrator"]["intercept"]),
        blend_definition=dict(selection["blend_definition"]),
        selected_model_name=str(selection["selected_model_name"]),
        selected_blend_weight=float(selection["selected_blend_weight"]),
        threshold=selection["threshold"],
        validation_raw_metrics=dict(selection["validation_raw_metrics"]),
        validation_bootstrapped_metrics=dict(selection["validation_bootstrapped_metrics"]),
        provenance=dict(selection["provenance"]),
    )

    whisper_override = None
    whisper_override_margin = None
    override_sha256 = None
    if args.whisper_override_selection is not None:
        override_payload = json.loads(
            args.whisper_override_selection.read_text(encoding="utf-8")
        )
        if (
            override_payload.get("artifact_kind")
            != "r15b_whisper_override_validation"
            or override_payload.get("schema_version") != "v1"
            or override_payload.get("decision") != "ADOPT"
        ):
            raise ValueError("Whisper override selection is not an adopted R15-B artifact")
        if override_payload.get("provenance", {}).get("canonical_sha256") != _sha(
            args.canonical_input_jsonl
        ):
            raise ValueError("Whisper override selection canonical provenance mismatch")
        whisper_override_margin = float(override_payload["margin"])
        fit_labels = {row.id: all_labels[row.id] for row in fit_rows}
        incumbent_actions = predict_router_actions(router, fit_rows, fit_joined)
        whisper_override = fit_train_whisper_override(
            fit_rows,
            fit_joined,
            fit_labels,
            incumbent_actions,
            seed=20260812,
        )
        override_sha256 = _sha(args.whisper_override_selection)

    path = export_submission_bundle(
        args.bundle_output,
        selection=frozen,
        gate=gate,
        router=router,
        text=text,
        provenance={
            "canonical_sha256": artifact["provenance"].get("canonical_sha256"),
            "split_sha256": artifact["provenance"].get("split_sha256"),
            "seed": 20260812,
            "router_action_order": list(router_action_order(router)),
            "whisper_override_selection_sha256": override_sha256,
        },
        whisper_override=whisper_override,
        whisper_override_margin=whisper_override_margin,
    )
    print(json.dumps({"bundle": str(path), "bytes": path.stat().st_size}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
