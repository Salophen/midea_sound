"""Strict R23 OOF comparison of low-resource tree utility estimators."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor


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
from scripts.r14_baseline_replay import _frozen_selection
from scripts.r14d_build_rescue import _selection_scores_from_calibrated
from scripts.r16_overall_policy import (
    SEED,
    _oof_action_values,
    _oof_text_scores,
    _select_action_margin,
    _select_flip_thresholds,
)
from scripts.r24_locked_dev_baseline import _manifest_folds
from xh202615.r12_calibrated_gate import _validation_calibrated_scores
from xh202615.r12_candidate_router import R14_ROUTER_ACTIONS
from xh202615.r16_overall_policy import (
    apply_action_value_router,
    build_utility_matrix,
    utility_flip_targets,
)
from xh202615.r23_dev_protocol import load_r23_dev_manifest


CONFIGS = (
    {"kind": "extra", "min_samples_leaf": 5, "max_features": 0.7},
    {"kind": "extra", "min_samples_leaf": 10, "max_features": 1.0},
    {"kind": "extra", "min_samples_leaf": 20, "max_features": 1.0},
    {"kind": "random", "min_samples_leaf": 10, "max_features": 0.7},
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model(config, seed):
    cls = ExtraTreesRegressor if config["kind"] == "extra" else RandomForestRegressor
    return cls(
        n_estimators=120,
        min_samples_leaf=config["min_samples_leaf"],
        max_features=config["max_features"],
        random_state=seed,
        n_jobs=1,
    )


def _fit_predict(X, y, decisions, groups, train_index, held_index, config, fold):
    scores = np.empty(len(held_index), dtype=np.float64)
    train_decisions = decisions[train_index]
    held_decisions = decisions[held_index]
    counts = Counter(groups[index] for index in train_index)
    weights = np.asarray([1.0 / counts[groups[index]] for index in train_index])
    for accepted in (False, True):
        train_mask = train_decisions == accepted
        held_mask = held_decisions == accepted
        model = _model(config, SEED + 100 * fold + int(accepted))
        model.fit(
            X[train_index][train_mask],
            y[train_index][train_mask],
            sample_weight=weights[train_mask],
        )
        scores[held_mask] = model.predict(X[held_index][held_mask])
    return scores


def run(args: argparse.Namespace) -> int:
    manifest = load_r23_dev_manifest(args.dev_manifest)
    all_rows, lineage, _split, _roles, groups, records, cache_manifest = _common(args)
    parent_ids = sorted(
        sample_id for sample_id, item in lineage.items()
        if item.role == "train" and item.augmentation_id == "original"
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
    group_values = [manifest.groups_by_id[row.id] for row in rows]
    folds = _manifest_folds(rows, manifest)

    fit_roles = {
        row.id: ("train" if manifest.roles_by_id.get(row.id) == "train_core" else "excluded")
        for row in all_rows
    }
    artifact = _load_selection(args.selection_input)
    frozen = _frozen_selection(artifact["selection"])
    gate, _router, _text, fit_rows, _ = _fit(
        all_rows, joined, all_labels, fit_roles, include_validation=False,
        router_action_order=R14_ROUTER_ACTIONS,
    )
    if [row.id for row in fit_rows] != [row.id for row in rows]:
        raise ValueError("R30 core fit order drift")
    text_oof = _oof_text_scores(rows, labels, group_values, folds)
    gate_scores = _selection_scores_from_calibrated(
        frozen, _validation_calibrated_scores(gate, dict(gate.oof_scores)), text_oof
    )
    base_decisions = np.asarray(gate_scores >= float(frozen.threshold), dtype=np.bool_)
    incumbents, action_values = _oof_action_values(rows, joined_rows, labels, folds)
    original_index = np.asarray(
        [index for index, row in enumerate(rows) if lineage[row.id].augmentation_id == "original"],
        dtype=np.int64,
    )
    selection_rows = [rows[index] for index in original_index]
    selection_labels = {row.id: labels[row.id] for row in selection_rows}
    selection_groups = [group_values[index] for index in original_index]
    action_selected, _candidates, _actions = _select_action_margin(
        selection_rows, selection_labels, selection_groups,
        [incumbents[index] for index in original_index], action_values[original_index],
    )
    final_actions = apply_action_value_router(
        incumbents, action_values, margin=float(action_selected["margin"])
    )
    matrix, schema = build_utility_matrix(
        rows, joined_rows, gate_scores, base_decisions, incumbents, final_actions,
        action_values, gate_threshold=float(frozen.threshold),
        action_margin=float(action_selected["margin"]),
    )
    targets = utility_flip_targets(rows, labels, base_decisions, final_actions)

    reports = []
    for config in CONFIGS:
        scores = np.full(len(rows), np.nan, dtype=np.float64)
        for fold, (train_index, held_index) in enumerate(folds):
            scores[held_index] = _fit_predict(
                matrix, targets, base_decisions, group_values,
                train_index, held_index, config, fold,
            )
        if not np.isfinite(scores).all():
            raise ValueError("R30 OOF scores are incomplete")
        baseline, selected, _thresholds, _decisions = _select_flip_thresholds(
            selection_rows, selection_labels, selection_groups,
            [final_actions[index] for index in original_index],
            base_decisions[original_index], scores[original_index],
        )
        reports.append({"config": config, "baseline": baseline, "selected": selected})
    best = max(reports, key=lambda item: (
        item["selected"]["overall"],
        item["selected"]["group_bootstrap_delta_overall_p05"],
    ))
    proceed = (
        best["selected"]["overall"] >= 0.805
        and best["selected"]["rr"] >= 0.94
        and best["selected"]["group_bootstrap_delta_overall_p05"] >= 0.005
    )
    payload = {
        "artifact_kind": "r30_extra_trees_utility_oof",
        "schema_version": "v1",
        "decision": "PROCEED_TO_LOCKED_DEV" if proceed else "REJECT",
        "promotion_gate": {"overall": 0.805, "rr": 0.94, "bootstrap_delta_p05": 0.005},
        "action_selected": action_selected,
        "best": best,
        "reports": reports,
        "feature_count": len(schema),
        "provenance": {
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "lineage_sha256": _sha(args.lineage),
            "dev_manifest_sha256": _sha(args.dev_manifest),
            "train_core_labels_sha256": _sha(args.train_core_labels),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": payload["decision"], "best": best}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-core-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
