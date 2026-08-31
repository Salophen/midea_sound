"""R14-0: replay the frozen champion selection on validation and publish a baseline report.

Reads an existing frozen selection artifact (e.g. ``selection_artifact_v2.json``),
refits the train-only gate/router/text-presence stack, re-derives validation
predictions, cross-checks every reproduced metric against the artifact's frozen
``validation_raw_metrics`` (fail-closed on any drift), and publishes a
four-file baseline report under ``output/r14_baseline_replay/``.

The replay must run on the code revision that matches the artifact's router
action order: the router public dict and schema digests are compared for exact
equality, so a five-way code base refuses to replay a four-way artifact (and
vice versa) instead of silently producing a mislabelled baseline.

Reference-text labels never enter the published prediction file; labels are
only consumed in-memory for metric and router diagnostics computation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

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
    _provenance,
    expand_train_labels,
)
from xh202615.r12_calibrated_gate import (
    BASE_MODELS,
    FrozenGateSelection,
    OracleContributions,
    _bootstrap_point_stats,
    _build_matrix,
    _validation_base_scores,
    _validation_calibrated_scores,
    _BLEND_MODEL_NAME,
    _REJECT_ALL_MODEL_NAME,
    _TEXT_FUSION_MODEL_NAME,
)
from xh202615.r12_candidate_router import compute_router_diagnostics, predict_router_actions
from xh202615.r12_text_presence import predict_text_presence


_METRIC_TOLERANCE = 1e-9


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _frozen_selection(selection: Mapping[str, object]) -> FrozenGateSelection:
    return FrozenGateSelection(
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


def _selection_scores(
    gate,
    selection: FrozenGateSelection,
    joined_rows,
    text_scores: Sequence[float],
) -> np.ndarray:
    """Continuous score of the frozen selection (same dispatch as predict_with_selection).

    The R14-C joint-calibrator step is expected to replace this private mirror
    with the shared ``score_with_selection`` helper once it exists.
    """

    X = _build_matrix(joined_rows, gate.feature_schema)
    calibrated = _validation_calibrated_scores(gate, _validation_base_scores(gate, X))
    if selection.selected_model_name == _REJECT_ALL_MODEL_NAME:
        return np.full(len(joined_rows), -1.0, dtype=np.float64)
    if selection.selected_model_name == _TEXT_FUSION_MODEL_NAME:
        weight = selection.selected_blend_weight
        text_array = np.asarray(text_scores, dtype=np.float64)
        return (1.0 - weight) * calibrated[BASE_MODELS[1]] + weight * text_array
    if selection.selected_model_name == _BLEND_MODEL_NAME:
        weight = selection.selected_blend_weight
        return (
            (1.0 - weight) * calibrated[BASE_MODELS[0]]
            + weight * calibrated[BASE_MODELS[1]]
        )
    if selection.selected_model_name in gate.base_model_names:
        return np.asarray(calibrated[selection.selected_model_name], dtype=np.float64)
    raise ValueError(f"unknown selected model name: {selection.selected_model_name}")


def _contributions(
    rows, labels: Mapping[str, str | None], actions: Sequence[str]
) -> OracleContributions:
    from xh202615.metrics import cer_stats

    substitutions = np.zeros(len(rows), dtype=np.int64)
    insertions = np.zeros(len(rows), dtype=np.int64)
    deletions = np.zeros(len(rows), dtype=np.int64)
    ref_chars = np.zeros(len(rows), dtype=np.int64)
    positive = np.zeros(len(rows), dtype=np.bool_)
    choices: list[str] = []
    for index, (row, action) in enumerate(zip(rows, actions)):
        label = labels[row.id]
        if label is None:
            choices.append("reject")
            continue
        stat = cer_stats(label, row.texts[action])
        substitutions[index], insertions[index], deletions[index], ref_chars[index] = (
            stat.substitutions, stat.insertions, stat.deletions, stat.ref_chars,
        )
        positive[index] = True
        choices.append(action)
    return OracleContributions(substitutions, insertions, deletions, ref_chars, positive, tuple(choices))


def _raw_metrics(scores: np.ndarray, contributions: OracleContributions, threshold: float) -> dict[str, float]:
    accepted = np.asarray(scores, dtype=np.float64) >= threshold
    positive = np.asarray(contributions.is_positive, dtype=np.bool_)
    negative = ~positive
    ref_chars = np.asarray(contributions.ref_chars, dtype=np.int64)
    errors = np.zeros(len(ref_chars), dtype=np.int64)
    accepted_positive = accepted & positive
    errors[accepted_positive] = (
        contributions.substitutions[accepted_positive]
        + contributions.insertions[accepted_positive]
        + contributions.deletions[accepted_positive]
    )
    errors[~accepted & positive] = ref_chars[~accepted & positive]
    total_ref = int(ref_chars.sum())
    negative_count = int(negative.sum())
    cer = errors.sum() / total_ref if total_ref else 0.0
    rr = int((~accepted & negative).sum()) / negative_count if negative_count else 0.0
    return {
        "cer": float(cer),
        "rr": float(rr),
        "overall": float(((1.0 - cer) + rr) / 2.0),
    }


def replay(args: argparse.Namespace) -> dict[str, object]:
    artifact = _load_selection(args.selection_input)
    selection = artifact["selection"]
    router_public = selection["router"]

    rows, lineage, split, roles, groups, records, cache_manifest = _common(args)
    train_parents = [sid for sid in split.roles_by_id if split.roles_by_id[sid] == "train"]
    validation_rows = [row for row in rows if roles[row.id] == "validation"]
    expected = _provenance(
        args,
        fit_ids=list(artifact["provenance"]["fit_ids"]),
        validation_ids=[row.id for row in validation_rows],
        train_labels=args.train_labels,
        validation_labels=args.validation_labels,
    )
    for key in (
        "canonical_sha256", "lineage_sha256", "split_sha256", "cache_features_sha256",
        "cache_manifest_sha256", "train_labels_sha256", "validation_labels_sha256",
        "fit_ids", "validation_ids", "seed",
    ):
        if artifact["provenance"].get(key) != expected[key]:
            raise ValueError(f"selection provenance mismatch for {key}")

    frozen_router_actions = router_public.get("action_order")
    if not isinstance(frozen_router_actions, list):
        raise ValueError("selection artifact has no frozen router action order")

    train_labels = expand_train_labels(
        _load_labels(args.train_labels, train_parents, "train"),
        {sid: (item.parent_id, item.augmentation_id, item.role) for sid, item in lineage.items()},
    )
    validation_labels = _load_labels(
        args.validation_labels, [row.id for row in validation_rows], "validation"
    )
    all_labels = {row.id: None for row in rows}
    all_labels.update(train_labels)
    all_labels.update(validation_labels)
    joined = _join(rows, groups, records, cache_manifest, all_labels)
    joined, _extra_schema = _maybe_attach_extra(joined, args.extra_cache_root)
    joined_by_id = {item.id: item for item in joined}

    gate, router, text, _fit_rows, _ = _fit(
        rows,
        joined,
        all_labels,
        roles,
        include_validation=False,
        router_action_order=frozen_router_actions,
    )
    if gate.feature_schema_digest != str(selection["feature_schema_digest"]):
        raise ValueError("refit gate feature schema digest differs from the frozen selection")
    if router.to_public_dict() != router_public:
        raise ValueError(
            "refit router public identity differs from the frozen selection artifact "
            "(schema/parameters/model digest drift)"
        )

    validation_joined = [joined_by_id[row.id] for row in validation_rows]
    actions = predict_router_actions(router, validation_rows, validation_joined)
    text_scores = predict_text_presence(text, validation_rows)
    frozen = _frozen_selection(selection)
    decisions = np.asarray(
        [
            bool(value)
            for value in np.asarray(
                _selection_scores(gate, frozen, validation_joined, text_scores)
            )
            >= (frozen.threshold if not isinstance(frozen.threshold, str) else math.inf)
        ],
        dtype=np.bool_,
    )
    contributions = _contributions(validation_rows, validation_labels, actions)
    metrics = _raw_metrics(
        np.asarray(_selection_scores(gate, frozen, validation_joined, text_scores), dtype=np.float64),
        contributions,
        float(frozen.threshold),
    )
    frozen_raw = frozen.validation_raw_metrics
    for key in ("cer", "rr", "overall"):
        if abs(float(metrics[key]) - float(frozen_raw[key])) > _METRIC_TOLERANCE:
            raise ValueError(
                f"replayed {key} {metrics[key]!r} differs from the frozen selection "
                f"metric {frozen_raw[key]!r}"
            )

    bootstrap = _bootstrap_point_stats(
        np.asarray(_selection_scores(gate, frozen, validation_joined, text_scores), dtype=np.float64),
        contributions,
        [groups[row.id] for row in validation_rows],
        float(frozen.threshold),
        args.bootstrap_count,
        20260812,
    )
    diagnostics = compute_router_diagnostics(router, validation_rows, validation_joined, validation_labels)

    positive = np.asarray(contributions.is_positive, dtype=np.bool_)
    rejected_positive = (~decisions) & positive
    accepted_negative = decisions & (~positive)
    accepted_positive = decisions & positive
    accepted_ref = int(contributions.ref_chars[accepted_positive].sum())
    accepted_errors = int(
        (
            contributions.substitutions[accepted_positive]
            + contributions.insertions[accepted_positive]
            + contributions.deletions[accepted_positive]
        ).sum()
    )
    summary = {
        "artifact_kind": "r14_baseline_replay",
        "schema_version": "v1",
        "selection_input": str(args.selection_input),
        "validation_overall": float(metrics["overall"]),
        "cer": float(metrics["cer"]),
        "rr": float(metrics["rr"]),
        "false_reject_count": int(rejected_positive.sum()),
        "false_accept_count": int(accepted_negative.sum()),
        "positive_count": int(positive.sum()),
        "negative_count": int((~positive).sum()),
        "accepted_positive_cer": float(accepted_errors / accepted_ref) if accepted_ref else 0.0,
        "router_actions": list(router_public["action_order"]),
        "selected_model_name": frozen.selected_model_name,
        "selected_blend_weight": frozen.selected_blend_weight,
        "threshold": frozen.threshold,
        "bootstrap": bootstrap,
        "router_diagnostics": diagnostics,
        "git_commit": _git_commit(),
    }
    prediction_rows = [
        {
            "id": row.id,
            "group": groups[row.id],
            "accepted": bool(decision),
            "router_action": action,
            "recognition_text": row.texts[action] if decision else "",
            "gate_score": float(score),
        }
        for row, decision, action, score in zip(
            validation_rows,
            decisions,
            actions,
            np.asarray(_selection_scores(gate, frozen, validation_joined, text_scores), dtype=np.float64),
        )
    ]
    return {"summary": summary, "predictions": prediction_rows, "artifact": artifact}


def _fail_closed_dir(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"baseline replay output already exists: {path}")
    path.mkdir(parents=True)
    return path


def publish(args: argparse.Namespace) -> int:
    result = replay(args)
    output_root = _fail_closed_dir(args.output_root)
    summary = result["summary"]
    predictions = result["predictions"]
    artifact = result["artifact"]

    summary_text = json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    predictions_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions
    )
    replayed = {
        "validation_overall": summary["validation_overall"],
        "cer": summary["cer"],
        "rr": summary["rr"],
        "false_reject_count": summary["false_reject_count"],
        "false_accept_count": summary["false_accept_count"],
        "accepted_positive_cer": summary["accepted_positive_cer"],
        "bootstrap": summary["bootstrap"],
        "consistency_check": "replayed metrics match the frozen validation_raw_metrics",
    }
    metrics_text = json.dumps(replayed, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    digests = {
        "selection_sha256": _sha(args.selection_input),
        "selection_payload_sha256": artifact["selection_sha256"],
        "inputs": {
            str(path): _sha(path)
            for path in (
                args.canonical_input_jsonl, args.lineage, args.split_manifest,
                args.cache_root / "pvad_features.jsonl", args.cache_root / "pvad_manifest.json",
                args.train_labels, args.validation_labels,
            )
        },
    }
    digest_text = json.dumps(digests, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    contents = {
        "baseline_summary.json": summary_text,
        "baseline_predictions.jsonl": predictions_text,
        "baseline_metrics.json": metrics_text,
        "baseline_artifact_digest.txt": digest_text,
    }
    for name, text in contents.items():
        (output_root / name).write_text(text, encoding="utf-8")
    print(json.dumps({"output_root": str(output_root), "overall": summary["validation_overall"]}))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bootstrap-count", type=int, default=2000)
    parser.add_argument(
        "--extra-cache-root", type=Path, default=None,
        help="R13 extra-feature cache; required when the selection artifact used v3 gate semantics",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    return publish(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
