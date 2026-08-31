"""Live-engine vs offline evaluate consistency check (R13 discipline tool).

For a sample cohort, run the deployable ``LiveInferenceEngine`` end-to-end and
compare its accept/reject decision and gate score against the offline
``evaluate``-semantics reference (refit on train+validation, frozen selection
applied).  Every checked id must agree exactly — this is the pre-submission
parity gate that caught the VAD/punctuation text-drift and TSE cache-reuse
defects in the R12 round.

Usage:

    .venv-mac/bin/python scripts/r13_live_consistency.py \
        --model-root /tmp/xh_assets \
        --run-dir output/r12_dataa_augmented_internal_mac1 \
        --selection-input output/r12_dataa_augmented_internal_mac1/selection_artifact_v3.json \
        --extra-cache-root output/r12_dataa_augmented_internal_mac1/extra_cache_v1 \
        --ids 10,1016,...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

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
from xh202615.live_inference import LiveInferenceEngine
from xh202615.model_export import load_submission_bundle, predict_texts
from xh202615.r12_calibrated_gate import FrozenGateSelection, predict_with_selection
from xh202615.r12_candidate_router import predict_router_actions
from xh202615.r12_text_presence import predict_text_presence


def _audio_paths(run_dir: Path, ids: Sequence[str]) -> dict[str, dict[str, str]]:
    wanted = set(ids)
    by_id: dict[str, dict[str, str]] = {}
    for line in (run_dir / "sources_v2" / "audio_map_raw.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        sample_id = str(record["id"])
        if sample_id in wanted:
            by_id[sample_id] = record
    missing = wanted - set(by_id)
    if missing:
        raise ValueError(f"audio map missing requested ids: {sorted(missing)[:5]}")
    return by_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True, help="Asset layout root (decision_bundle.pkl + models)")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--extra-cache-root", type=Path, default=None)
    parser.add_argument("--canonical-input-jsonl", type=Path, default=None)
    parser.add_argument("--lineage", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--train-labels", type=Path, default=None)
    parser.add_argument("--validation-labels", type=Path, default=None)
    parser.add_argument("--ids", required=True, help="Comma-separated sample ids (must be validation/internal originals)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    # Default the eval inputs to the run dir's canonical v2 layout.
    args.canonical_input_jsonl = args.canonical_input_jsonl or run_dir / "canonical_input_v2.jsonl"
    args.lineage = args.lineage or run_dir / "derived_dataset" / "augmentation_manifest.jsonl"
    args.split_manifest = args.split_manifest or run_dir / "split_manifest.json"
    args.cache_root = args.cache_root or run_dir / "pvad_cache_cpu"
    args.train_labels = args.train_labels or run_dir / "private" / "train_labels.json"
    args.validation_labels = args.validation_labels or run_dir / "private" / "validation_labels.json"

    artifact = _load_selection(args.selection_input)
    rows, lineage, split, roles, groups, records, cache_manifest = _common(args)
    wanted_ids = [part.strip() for part in args.ids.split(",") if part.strip()]

    train_parents = [sid for sid, role in split.roles_by_id.items() if role == "train"]
    train_labels = expand_train_labels(
        _load_labels(args.train_labels, train_parents, "train"),
        {sid: (item.parent_id, item.augmentation_id, item.role) for sid, item in lineage.items()},
    )
    validation_rows = [row for row in rows if roles[row.id] == "validation"]
    validation_labels = _load_labels(
        args.validation_labels, [row.id for row in validation_rows], "validation"
    )
    all_labels: dict[str, str | None] = {row.id: None for row in rows}
    all_labels.update(train_labels)
    all_labels.update(validation_labels)

    joined = _join(rows, groups, records, cache_manifest, all_labels)
    joined, extra_schema = _maybe_attach_extra(joined, args.extra_cache_root)
    gate, router, text, _, _ = _fit(
        rows,
        joined,
        all_labels,
        roles,
        include_validation=True,
        extra_schema=extra_schema,
        router_action_order=artifact["selection"]["router"]["action_order"],
    )

    selection = artifact["selection"]
    if gate.feature_schema_digest != str(selection["feature_schema_digest"]):
        raise ValueError("offline refit digest differs from frozen selection; check --extra-cache-root")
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

    wanted_rows = [row for row in rows if row.id in set(wanted_ids)]
    if {row.id for row in wanted_rows} != set(wanted_ids):
        missing = set(wanted_ids) - {row.id for row in wanted_rows}
        raise ValueError(f"canonical input missing requested ids: {sorted(missing)[:5]}")
    joined_by_id = {item.id: item for item in joined}
    wanted_joined = [joined_by_id[row.id] for row in wanted_rows]

    actions = predict_router_actions(router, wanted_rows, wanted_joined)
    decisions = predict_with_selection(
        gate, frozen, wanted_joined, text_scores=predict_text_presence(text, wanted_rows)
    )

    # Deployment side: one engine, per-sample infer.
    bundle = load_submission_bundle(Path(args.model_root) / "decision_bundle.pkl")
    if bundle.gate.feature_schema_digest != frozen.feature_schema_digest:
        raise ValueError(
            "bundle gate digest differs from the offline selection artifact; rebuild the bundle"
        )
    offline_outputs = predict_texts(bundle, wanted_rows, wanted_joined)
    engine = LiveInferenceEngine(args.model_root, device=args.device)
    audio_map = _audio_paths(run_dir, wanted_ids)

    mismatches = 0
    print(f"{'id':>10}  {'live':>6}  {'offline':>8}  {'live_score':>10}  {'offline_score':>13}")
    for row, offline_decision, offline_score, offline_output in zip(
        wanted_rows,
        decisions,
        _gate_scores(gate, frozen, wanted_joined, text, wanted_rows),
        offline_outputs,
    ):
        entry = audio_map[row.id]
        sample = {
            "id": row.id,
            "wakeup_audio": entry["wakeup_audio"],
            "command_audio": entry["original_command_audio"],
        }
        output = engine.infer(sample)
        trace = engine.last_trace
        live_accepted = bool(output != "")
        offline_accepted = bool(offline_decision)
        ok = output == offline_output and live_accepted == offline_accepted
        mismatches += 0 if ok else 1
        print(
            f"{row.id:>10}  {'accept' if live_accepted else 'reject':>6}  "
            f"{'accept' if offline_accepted else 'reject':>8}  "
            f"{float(trace['gate_score']):10.4f}  {float(offline_score):13.4f}"
            f"  {'OK' if ok else 'MISMATCH'} route={trace.get('route')}"
        )
    if mismatches:
        print(f"FAILED: {mismatches}/{len(wanted_rows)} ids disagree")
        return 1
    print(f"CONSISTENT: all {len(wanted_rows)} ids agree (live == offline evaluate semantics)")
    return 0


def _gate_scores(gate, frozen, joined, text, rows) -> np.ndarray:
    from xh202615.r12_calibrated_gate import (
        BASE_MODELS,
        _build_matrix,
        _validation_base_scores,
        _validation_calibrated_scores,
    )

    X = _build_matrix(joined, gate.feature_schema)
    calibrated = _validation_calibrated_scores(gate, _validation_base_scores(gate, X))
    text_scores = predict_text_presence(text, rows)
    weight = (
        float(frozen.selected_blend_weight)
        if frozen.selected_model_name == "text_gate_fusion"
        else 0.0
    )
    return (1.0 - weight) * calibrated[BASE_MODELS[1]] + weight * text_scores


if __name__ == "__main__":
    raise SystemExit(main())
