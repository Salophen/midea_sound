"""Strict R23 group-OOF evaluation of the source-aware text error ranker."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import _common, _join, _load_labels, expand_train_labels
from scripts.r16_overall_policy import (
    _bootstrap_gain_p05,
    _oof_action_values,
    _select_action_margin,
)
from scripts.r24_locked_dev_baseline import _manifest_folds
from xh202615.metrics import cer_stats
from xh202615.r16_overall_policy import apply_action_value_router
from xh202615.r23_dev_protocol import load_r23_dev_manifest
from xh202615.r28_text_error_ranker import (
    apply_text_error_ranker,
    fit_text_error_ranker,
    predict_text_errors,
)


MARGINS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> int:
    manifest = load_r23_dev_manifest(args.dev_manifest)
    all_rows, lineage, _split, _roles, groups, records, cache_manifest = _common(args)
    parent_ids = sorted(
        sample_id
        for sample_id, item in lineage.items()
        if item.role == "train"
        and item.augmentation_id == "original"
        and manifest.roles_by_id[sample_id] == "train_core"
    )
    parent_labels = _load_labels(args.train_core_labels, parent_ids, "train_core")
    core_lineage = {
        sample_id: (item.parent_id, item.augmentation_id, item.role)
        for sample_id, item in lineage.items()
        if item.role == "train" and manifest.roles_by_id.get(sample_id) == "train_core"
    }
    labels = expand_train_labels(parent_labels, core_lineage)
    all_labels = {row.id: None for row in all_rows}
    all_labels.update(labels)
    joined = _join(all_rows, groups, records, cache_manifest, all_labels)
    joined_by_id = {row.id: row for row in joined}
    rows = [row for row in all_rows if manifest.roles_by_id.get(row.id) == "train_core"]
    joined_rows = [joined_by_id[row.id] for row in rows]
    folds = _manifest_folds(rows, manifest)
    group_values = [manifest.groups_by_id[row.id] for row in rows]

    incumbents, action_values = _oof_action_values(rows, joined_rows, labels, folds)
    original_index = np.asarray(
        [index for index, row in enumerate(rows) if lineage[row.id].augmentation_id == "original"],
        dtype=np.int64,
    )
    original_rows = [rows[index] for index in original_index]
    original_labels = {row.id: labels[row.id] for row in original_rows}
    original_groups = [group_values[index] for index in original_index]
    action_selected, action_candidates, _ = _select_action_margin(
        original_rows,
        original_labels,
        original_groups,
        [incumbents[index] for index in original_index],
        action_values[original_index],
    )
    action_margin = float(action_selected["margin"])
    base_actions_all = apply_action_value_router(
        incumbents, action_values, margin=action_margin
    )
    base_actions = tuple(base_actions_all[index] for index in original_index)

    predictions = np.full((len(original_rows), 6), np.nan, dtype=np.float64)
    fold_models = []
    fold_by_original = [manifest.core_fold_by_id[row.id] for row in original_rows]
    for fold in range(5):
        train_index = [index for index, value in enumerate(fold_by_original) if value != fold]
        held_index = [index for index, value in enumerate(fold_by_original) if value == fold]
        train_rows = [original_rows[index] for index in train_index]
        train_labels = {row.id: original_labels[row.id] for row in train_rows}
        ranker = fit_text_error_ranker(
            train_rows,
            train_labels,
            [original_groups[index] for index in train_index],
        )
        predictions[held_index] = predict_text_errors(
            ranker, [original_rows[index] for index in held_index]
        )
        fold_models.append(ranker.to_public_dict())
    if np.isnan(predictions).any():
        raise ValueError("R28 OOF predictions are incomplete")

    base_errors = np.asarray(
        [
            0 if original_labels[row.id] is None else cer_stats(
                str(original_labels[row.id]), row.texts[action]
            ).errors
            for row, action in zip(original_rows, base_actions)
        ],
        dtype=np.int64,
    )
    refs = np.asarray(
        [
            0 if original_labels[row.id] is None else cer_stats(
                str(original_labels[row.id]), ""
            ).ref_chars
            for row in original_rows
        ],
        dtype=np.int64,
    )
    candidates = []
    for margin in MARGINS:
        actions = apply_text_error_ranker(base_actions, predictions, margin=margin)
        final_errors = np.asarray(
            [
                0 if original_labels[row.id] is None else cer_stats(
                    str(original_labels[row.id]), row.texts[action]
                ).errors
                for row, action in zip(original_rows, actions)
            ],
            dtype=np.int64,
        )
        gains = base_errors - final_errors
        changed = np.asarray(
            [left != right for left, right in zip(base_actions, actions)], dtype=np.bool_
        )
        positive = refs > 0
        changed_gains = gains[changed & positive]
        candidates.append(
            {
                "margin": margin,
                "net_character_gain": int(gains.sum()),
                "group_bootstrap_net_gain_p05": _bootstrap_gain_p05(gains, original_groups),
                "baseline_errors": int(base_errors.sum()),
                "final_errors": int(final_errors.sum()),
                "baseline_micro_cer": float(base_errors.sum() / refs.sum()),
                "final_micro_cer": float(final_errors.sum() / refs.sum()),
                "changed": int(changed.sum()),
                "helpful": int((changed_gains > 0).sum()),
                "harmful": int((changed_gains < 0).sum()),
                "ties": int((changed_gains == 0).sum()),
            }
        )
    selected = max(
        candidates,
        key=lambda item: (
            item["net_character_gain"],
            item["group_bootstrap_net_gain_p05"],
            -item["changed"],
        ),
    )
    proceed = (
        selected["net_character_gain"] >= 60
        and selected["group_bootstrap_net_gain_p05"] >= 25
        and selected["helpful"] >= 2 * selected["harmful"]
    )
    payload = {
        "artifact_kind": "r28_text_error_ranker_oof",
        "schema_version": "v1",
        "decision": "PROCEED_TO_LOCKED_DEV" if proceed else "REJECT",
        "promotion_gate": {
            "net_character_gain": 60,
            "group_bootstrap_net_gain_p05": 25,
            "helpful_to_harmful_ratio": 2.0,
        },
        "r24_action_baseline": action_selected,
        "r24_action_candidates": action_candidates,
        "selected": selected,
        "candidates": candidates,
        "fold_models": fold_models,
        "provenance": {
            "dev_manifest_sha256": _sha(args.dev_manifest),
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "lineage_sha256": _sha(args.lineage),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"decision": payload["decision"], "selected": selected}, ensure_ascii=False))
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-core-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
