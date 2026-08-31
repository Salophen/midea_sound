"""Reproduce the frozen R19 architecture on the R23 locked development split.

Models and label-free locked-dev predictions are written before the locked-dev
label file is opened.  The existing validation labels are not accepted by this
script.  Run with BLAS/OpenMP thread counts set to one on constrained hosts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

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
    expand_train_labels,
)
from scripts.r14_baseline_replay import _frozen_selection, _selection_scores
from scripts.r14d_build_rescue import _selection_scores_from_calibrated
from scripts.r16_overall_policy import (
    SEED,
    _bootstrap_rr_p05,
    _metrics,
    _oof_action_values,
    _oof_text_scores,
    _select_action_margin,
    _select_flip_thresholds,
)
from xh202615.command_corrector import correct_command_text
from xh202615.r12_calibrated_gate import _validation_calibrated_scores
from xh202615.r12_candidate_router import (
    R14_ROUTER_ACTIONS,
    fit_train_candidate_router,
    predict_router_actions,
)
from xh202615.r12_text_presence import predict_text_presence
from xh202615.r16_overall_policy import (
    apply_action_value_router,
    apply_utility_flips,
    build_utility_matrix,
    fit_train_action_value_router,
    fit_train_utility_flip_policy,
    predict_action_values,
    predict_flip_utility,
    utility_flip_targets,
)
from xh202615.r23_dev_protocol import CORE_SPLITS, load_r23_dev_manifest


COMMAND_CONFIG = {
    "enabled": True,
    "min_similarity": 0.95,
    "max_phrase_changes": 1,
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"R24 output already exists: {path}")
    path.write_bytes(payload)


def _manifest_folds(rows, manifest):
    folds = []
    groups = [manifest.groups_by_id[row.id] for row in rows]
    for fold in range(CORE_SPLITS):
        held = np.asarray(
            [
                index
                for index, row in enumerate(rows)
                if manifest.core_fold_by_id[row.id] == fold
            ],
            dtype=np.int64,
        )
        train = np.asarray(
            [
                index
                for index, row in enumerate(rows)
                if manifest.core_fold_by_id[row.id] != fold
            ],
            dtype=np.int64,
        )
        if not len(train) or not len(held):
            raise ValueError("R24 core fold is empty")
        train_groups = {groups[index] for index in train}
        held_groups = {groups[index] for index in held}
        if train_groups.intersection(held_groups):
            raise ValueError("R24 core fold leaks groups")
        folds.append((train, held))
    return folds


def _corrected_metrics(rows, labels, predictions):
    corrected = []
    changed = 0
    for item in predictions:
        updated = dict(item)
        if bool(updated["accepted"]):
            result = correct_command_text(str(updated["recognition_text"]), COMMAND_CONFIG)
            updated["recognition_text"] = result.text
            changed += int(result.changed)
        corrected.append(updated)
    decisions = np.asarray([bool(item["accepted"]) for item in corrected], dtype=np.bool_)
    actions = [str(item["router_action"]) for item in corrected]
    # _metrics reads texts from CandidateRow, so compute the postprocessed CER
    # explicitly while keeping the same RR definition.
    errors = refs = negatives = correct_rejects = 0
    for row, item in zip(rows, corrected):
        label = labels[row.id]
        if label is None:
            negatives += 1
            correct_rejects += int(not bool(item["accepted"]))
            continue
        from xh202615.metrics import cer_stats

        stat = cer_stats(
            str(label), str(item["recognition_text"]) if bool(item["accepted"]) else ""
        )
        errors += stat.errors
        refs += stat.ref_chars
    cer = errors / refs
    rr = correct_rejects / negatives
    return (
        {
            "cer": float(cer),
            "rr": float(rr),
            "overall": float(((1.0 - cer) + rr) / 2.0),
            "errors": int(errors),
            "ref_chars": int(refs),
            "false_accepts": int(negatives - correct_rejects),
        },
        corrected,
        changed,
        decisions,
        actions,
    )


def run(args: argparse.Namespace) -> int:
    manifest = load_r23_dev_manifest(args.dev_manifest)
    (
        all_rows,
        lineage,
        _split,
        original_roles,
        groups,
        records,
        cache_manifest,
    ) = _common(args)
    core_parent_ids = sorted(
        sample_id
        for sample_id, item in lineage.items()
        if item.role == "train"
        and item.augmentation_id == "original"
        and manifest.roles_by_id[sample_id] == "train_core"
    )
    core_parent_labels = _load_labels(args.train_core_labels, core_parent_ids, "train_core")
    core_lineage = {
        sample_id: (item.parent_id, item.augmentation_id, item.role)
        for sample_id, item in lineage.items()
        if item.role == "train" and manifest.roles_by_id.get(sample_id) == "train_core"
    }
    core_labels = expand_train_labels(core_parent_labels, core_lineage)
    all_labels = {row.id: None for row in all_rows}
    all_labels.update(core_labels)
    joined = _join(all_rows, groups, records, cache_manifest, all_labels)
    joined_by_id = {row.id: row for row in joined}
    core_rows = [row for row in all_rows if manifest.roles_by_id.get(row.id) == "train_core"]
    core_joined = [joined_by_id[row.id] for row in core_rows]
    dev_rows = [
        row
        for row in all_rows
        if manifest.roles_by_id.get(row.id) == "locked_dev"
        and lineage[row.id].augmentation_id == "original"
    ]
    dev_joined = [joined_by_id[row.id] for row in dev_rows]
    if set(core_labels) != {row.id for row in core_rows}:
        raise ValueError("R24 core labels do not exactly cover core rows")

    fit_roles = {
        row.id: ("train" if manifest.roles_by_id.get(row.id) == "train_core" else "excluded")
        for row in all_rows
    }
    artifact = _load_selection(args.selection_input)
    frozen = _frozen_selection(artifact["selection"])
    if isinstance(frozen.threshold, str):
        raise ValueError("R24 requires a finite frozen R14 threshold")
    gate, router, text, fit_rows, _ = _fit(
        all_rows,
        joined,
        all_labels,
        fit_roles,
        include_validation=False,
        router_action_order=R14_ROUTER_ACTIONS,
    )
    if [row.id for row in fit_rows] != [row.id for row in core_rows]:
        raise ValueError("R24 core fit order drift")

    folds = _manifest_folds(core_rows, manifest)
    group_values = [manifest.groups_by_id[row.id] for row in core_rows]
    text_oof = _oof_text_scores(core_rows, core_labels, group_values, folds)
    calibrated = _validation_calibrated_scores(gate, dict(gate.oof_scores))
    gate_oof = _selection_scores_from_calibrated(frozen, calibrated, text_oof)
    base_decisions = np.asarray(gate_oof >= float(frozen.threshold), dtype=np.bool_)
    incumbents, action_values = _oof_action_values(
        core_rows, core_joined, core_labels, folds
    )
    original_index = np.asarray(
        [index for index, row in enumerate(core_rows) if lineage[row.id].augmentation_id == "original"],
        dtype=np.int64,
    )
    selection_rows = [core_rows[index] for index in original_index]
    selection_labels = {row.id: core_labels[row.id] for row in selection_rows}
    selection_groups = [group_values[index] for index in original_index]
    action_selected, action_candidates, _ = _select_action_margin(
        selection_rows,
        selection_labels,
        selection_groups,
        [incumbents[index] for index in original_index],
        action_values[original_index],
    )
    action_margin = float(action_selected["margin"])
    final_actions = apply_action_value_router(
        incumbents, action_values, margin=action_margin
    )
    utility_matrix, utility_schema = build_utility_matrix(
        core_rows,
        core_joined,
        gate_oof,
        base_decisions,
        incumbents,
        final_actions,
        action_values,
        gate_threshold=float(frozen.threshold),
        action_margin=action_margin,
    )
    targets = utility_flip_targets(
        core_rows, core_labels, base_decisions, final_actions
    )
    flip_scores = np.full(len(core_rows), np.nan, dtype=np.float64)
    for fold, (train_index, held_index) in enumerate(folds):
        policy = fit_train_utility_flip_policy(
            utility_matrix[train_index],
            utility_schema,
            targets[train_index],
            base_decisions[train_index],
            [group_values[index] for index in train_index],
            seed=SEED + fold,
        )
        flip_scores[held_index] = predict_flip_utility(
            policy,
            utility_matrix[held_index],
            utility_schema,
            base_decisions[held_index],
        )
    if not np.isfinite(flip_scores).all():
        raise ValueError("R24 utility OOF is incomplete")
    oof_baseline, utility_selected, _thresholds, _ = _select_flip_thresholds(
        selection_rows,
        selection_labels,
        selection_groups,
        [final_actions[index] for index in original_index],
        base_decisions[original_index],
        flip_scores[original_index],
    )
    final_utility_policy = fit_train_utility_flip_policy(
        utility_matrix,
        utility_schema,
        targets,
        base_decisions,
        group_values,
        seed=SEED,
    )

    train_incumbents = predict_router_actions(router, core_rows, core_joined)
    final_action_model = fit_train_action_value_router(
        core_rows,
        core_joined,
        core_labels,
        train_incumbents,
        seed=SEED,
    )
    dev_text_scores = predict_text_presence(text, dev_rows)
    dev_gate_scores = _selection_scores(
        gate, frozen, dev_joined, dev_text_scores
    )
    dev_base = np.asarray(
        dev_gate_scores >= float(frozen.threshold), dtype=np.bool_
    )
    dev_incumbents = predict_router_actions(router, dev_rows, dev_joined)
    dev_action_values = predict_action_values(
        final_action_model, dev_rows, dev_joined, dev_incumbents
    )
    dev_actions = apply_action_value_router(
        dev_incumbents, dev_action_values, margin=action_margin
    )
    dev_utility_matrix, dev_utility_schema = build_utility_matrix(
        dev_rows,
        dev_joined,
        dev_gate_scores,
        dev_base,
        dev_incumbents,
        dev_actions,
        dev_action_values,
        gate_threshold=float(frozen.threshold),
        action_margin=action_margin,
    )
    dev_flip_scores = predict_flip_utility(
        final_utility_policy,
        dev_utility_matrix,
        dev_utility_schema,
        dev_base,
    )
    dev_decisions = apply_utility_flips(
        dev_base,
        dev_flip_scores,
        accepted_threshold=float(utility_selected["accepted_threshold"]),
        rejected_threshold=float(utility_selected["rejected_threshold"]),
    )
    predictions = [
        {
            "id": row.id,
            "group": manifest.groups_by_id[row.id],
            "gate_score": float(dev_gate_scores[index]),
            "base_accepted": bool(dev_base[index]),
            "accepted": bool(dev_decisions[index]),
            "incumbent_action": dev_incumbents[index],
            "router_action": dev_actions[index],
            "flip_score": float(dev_flip_scores[index]),
            "recognition_text": row.texts[dev_actions[index]] if dev_decisions[index] else "",
        }
        for index, row in enumerate(dev_rows)
    ]
    predictions_path = args.output_root / "locked_dev_predictions_frozen.jsonl"
    _write_new(
        predictions_path,
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in predictions
        ).encode("utf-8"),
    )
    bundle = {
        "artifact_kind": "r24_locked_dev_baseline_bundle",
        "schema_version": "v1",
        "selection": frozen,
        "gate": gate,
        "router": router,
        "text": text,
        "action_value_router": final_action_model,
        "action_margin": action_margin,
        "utility_flip_policy": final_utility_policy,
        "accepted_threshold": float(utility_selected["accepted_threshold"]),
        "rejected_threshold": float(utility_selected["rejected_threshold"]),
        "gate_threshold": float(frozen.threshold),
    }
    bundle_path = args.output_root / "baseline_bundle.pkl"
    _write_new(bundle_path, pickle.dumps(bundle, protocol=5))
    freeze_attestation = {
        "artifact_kind": "r24_prelabel_freeze",
        "schema_version": "v1",
        "predictions_sha256": _sha(predictions_path),
        "bundle_sha256": _sha(bundle_path),
        "dev_manifest_sha256": _sha(args.dev_manifest),
        "train_core_labels_sha256": _sha(args.train_core_labels),
        "locked_dev_row_count": len(dev_rows),
    }
    attestation_path = args.output_root / "prelabel_freeze.json"
    _write_new(
        attestation_path,
        json.dumps(freeze_attestation, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n",
    )

    # The locked labels are opened only after predictions, model, and their
    # attestation have been made immutable by exclusive-create outputs.
    dev_labels = _load_labels(
        args.locked_dev_labels, [row.id for row in dev_rows], "locked_dev"
    )
    raw_metrics = _metrics(dev_rows, dev_labels, dev_decisions, dev_actions)
    final_metrics, corrected, changed, corrected_decisions, corrected_actions = _corrected_metrics(
        dev_rows, dev_labels, predictions
    )
    corrected_path = args.output_root / "locked_dev_predictions_corrected.jsonl"
    _write_new(
        corrected_path,
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in corrected
        ).encode("utf-8"),
    )
    rr_p05 = _bootstrap_rr_p05(
        corrected_decisions,
        dev_labels,
        dev_rows,
        [manifest.groups_by_id[row.id] for row in dev_rows],
    )
    result = {
        "artifact_kind": "r24_locked_dev_baseline",
        "schema_version": "v1",
        "decision": "UNLOCK_ELIGIBLE" if (
            final_metrics["overall"] >= 0.82
            and final_metrics["rr"] >= 0.94
            and rr_p05 >= 0.89
        ) else "CONTINUE_DEVELOPMENT",
        "target_overall": 0.81,
        "locked_dev_unlock_overall": 0.82,
        "oof": {
            "baseline_metrics": oof_baseline,
            "action_selected": action_selected,
            "action_candidates": action_candidates,
            "utility_selected": utility_selected,
        },
        "locked_dev": {
            "raw_metrics": raw_metrics,
            "final_metrics": final_metrics,
            "rr_bootstrap_p05": rr_p05,
            "command_changed_count": changed,
        },
        "frozen_thresholds": {
            "gate": float(frozen.threshold),
            "action_margin": action_margin,
            "accepted_flip": float(utility_selected["accepted_threshold"]),
            "rejected_flip": float(utility_selected["rejected_threshold"]),
        },
        "provenance": {
            "dev_manifest_sha256": _sha(args.dev_manifest),
            "selection_sha256": _sha(args.selection_input),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "lineage_sha256": _sha(args.lineage),
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "locked_dev_labels_sha256": _sha(args.locked_dev_labels),
            "prelabel_freeze_sha256": _sha(attestation_path),
            "corrected_predictions_sha256": _sha(corrected_path),
        },
    }
    result_path = args.output_root / "baseline_result.json"
    _write_new(
        result_path,
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n",
    )
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "locked_dev": result["locked_dev"],
                "action_selected": action_selected,
                "utility_selected": utility_selected,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-core-labels", type=Path, required=True)
    parser.add_argument("--locked-dev-labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
