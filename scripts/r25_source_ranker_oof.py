"""Five-fold train-core OOF evaluation of the R25 source-specific ranker."""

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
from scripts.r24_locked_dev_baseline import _manifest_folds
from xh202615.metrics import cer_stats
from xh202615.r12_candidate_router import (
    R14_ROUTER_ACTIONS,
    fit_train_candidate_router,
    predict_router_actions,
)
from xh202615.r23_dev_protocol import load_r23_dev_manifest
from xh202615.r25_source_ranker import (
    apply_source_ranker,
    fit_source_ranker,
    predict_source_errors,
)


SEED = 20260829
MARGINS = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
BOOTSTRAP_COUNT = 2000


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_p05(gains, groups) -> float:
    names, codes = np.unique(np.asarray(groups), return_inverse=True)
    grouped = np.bincount(codes, weights=np.asarray(gains), minlength=len(names))
    rng = np.random.default_rng(SEED)
    draws = np.asarray(
        [
            float(grouped @ np.bincount(
                rng.integers(0, len(names), size=len(names)), minlength=len(names)
            ))
            for _ in range(BOOTSTRAP_COUNT)
        ],
        dtype=np.float64,
    )
    return float(np.quantile(draws, 0.05))


def run(args: argparse.Namespace) -> int:
    manifest = load_r23_dev_manifest(args.dev_manifest)
    all_rows, lineage, _split, _roles, groups, records, cache_manifest = _common(args)
    core_parent_ids = sorted(
        sample_id
        for sample_id, item in lineage.items()
        if item.role == "train"
        and item.augmentation_id == "original"
        and manifest.roles_by_id[sample_id] == "train_core"
    )
    parent_labels = _load_labels(args.train_core_labels, core_parent_ids, "train_core")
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
    incumbents: list[str | None] = [None] * len(rows)
    predicted = np.full((len(rows), 6), np.nan, dtype=np.float64)
    fold_models = []
    for fold, (train_index, held_index) in enumerate(folds):
        train_rows = [rows[index] for index in train_index]
        train_joined = [joined_rows[index] for index in train_index]
        train_labels = {row.id: labels[row.id] for row in train_rows}
        router = fit_train_candidate_router(
            train_rows,
            train_joined,
            train_labels,
            seed=SEED + fold,
            action_order=R14_ROUTER_ACTIONS,
        )
        held_rows = [rows[index] for index in held_index]
        held_joined = [joined_rows[index] for index in held_index]
        held_incumbents = predict_router_actions(router, held_rows, held_joined)
        for index, action in zip(held_index, held_incumbents):
            incumbents[int(index)] = action
        ranker = fit_source_ranker(
            train_rows,
            train_joined,
            train_labels,
            [group_values[index] for index in train_index],
            seed=SEED + 10 * fold,
        )
        predicted[held_index] = predict_source_errors(
            ranker, held_rows, held_joined
        )
        fold_models.append(ranker.to_public_dict())
    if any(action is None for action in incumbents) or np.isnan(predicted).any():
        raise ValueError("R25 OOF predictions are incomplete")
    incumbent_values = tuple(str(action) for action in incumbents)
    original_index = [
        index for index, row in enumerate(rows) if lineage[row.id].augmentation_id == "original"
    ]
    original_rows = [rows[index] for index in original_index]
    original_groups = [group_values[index] for index in original_index]
    original_labels = {row.id: labels[row.id] for row in original_rows}
    baseline_errors = sum(
        cer_stats(str(original_labels[row.id]), row.texts[incumbent_values[index]]).errors
        for index, row in zip(original_index, original_rows)
        if original_labels[row.id] is not None
    )
    ref_chars = sum(
        cer_stats(str(original_labels[row.id]), "").ref_chars
        for row in original_rows
        if original_labels[row.id] is not None
    )
    candidates = []
    for margin in MARGINS:
        actions = apply_source_ranker(
            [incumbent_values[index] for index in original_index],
            predicted[original_index],
            margin=margin,
        )
        gains = []
        helpful = harmful = ties = changed = final_errors = 0
        for row, incumbent, action in zip(
            original_rows,
            [incumbent_values[index] for index in original_index],
            actions,
        ):
            label = original_labels[row.id]
            if label is None:
                gains.append(0)
                continue
            before = cer_stats(str(label), row.texts[incumbent]).errors
            after = cer_stats(str(label), row.texts[action]).errors
            gain = before - after
            gains.append(gain)
            changed += int(action != incumbent)
            helpful += int(gain > 0)
            harmful += int(gain < 0)
            ties += int(gain == 0 and action != incumbent)
            final_errors += after
        report = {
            "margin": margin,
            "net_character_gain": int(sum(gains)),
            "group_bootstrap_net_gain_p05": _bootstrap_p05(gains, original_groups),
            "baseline_errors": int(baseline_errors),
            "final_errors": int(final_errors),
            "baseline_micro_cer": float(baseline_errors / ref_chars),
            "final_micro_cer": float(final_errors / ref_chars),
            "changed": changed,
            "helpful": helpful,
            "harmful": harmful,
            "ties": ties,
        }
        candidates.append(report)
    selected = max(
        candidates,
        key=lambda item: (
            item["net_character_gain"],
            item["group_bootstrap_net_gain_p05"],
            -item["changed"],
            item["margin"],
        ),
    )
    proceed = (
        selected["net_character_gain"] >= 100
        and selected["group_bootstrap_net_gain_p05"] >= 60
        and selected["helpful"] >= 3 * selected["harmful"]
    )
    payload = {
        "artifact_kind": "r25_source_ranker_oof",
        "schema_version": "v1",
        "decision": "PROCEED_TO_LOCKED_DEV" if proceed else "REJECT_OR_EXPAND_CANDIDATES",
        "promotion_gate": {
            "net_character_gain": 100,
            "group_bootstrap_net_gain_p05": 60,
            "helpful_to_harmful_ratio": 3.0,
        },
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
        raise FileExistsError(f"R25 output already exists: {args.output}")
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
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
