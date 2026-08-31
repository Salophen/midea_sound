"""Strict group-disjoint OOF evaluation of a conservative Qwen rescue."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)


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
    _metrics,
    _oof_action_values,
    _oof_text_scores,
    _select_action_margin,
    _select_flip_thresholds,
)
from scripts.r24_locked_dev_baseline import _manifest_folds
from xh202615.metrics import cer_stats
from xh202615.r12_calibrated_gate import _validation_calibrated_scores
from xh202615.r12_candidate_router import R14_ROUTER_ACTIONS, ROUTER_ACTIONS
from xh202615.r16_overall_policy import (
    apply_action_value_router,
    build_utility_matrix,
    fit_train_utility_flip_policy,
    predict_flip_utility,
    utility_flip_targets,
)
from xh202615.r23_dev_protocol import CORE_SPLITS, load_r23_dev_manifest
from xh202615.text import normalize_text


CONFIGS = (
    {"objective": "classification", "kind": "extra", "min_samples_leaf": 5, "max_features": 0.7},
    {"objective": "classification", "kind": "extra", "min_samples_leaf": 10, "max_features": 1.0},
    {"objective": "classification", "kind": "random", "min_samples_leaf": 10, "max_features": 0.7},
    {"objective": "regression", "kind": "extra", "min_samples_leaf": 5, "max_features": 0.7},
    {"objective": "regression", "kind": "extra", "min_samples_leaf": 10, "max_features": 1.0},
    {"objective": "regression", "kind": "random", "min_samples_leaf": 10, "max_features": 0.7},
    {
        "objective": "classification",
        "kind": "hist",
        "min_samples_leaf": 10,
        "max_leaf_nodes": 15,
        "learning_rate": 0.05,
        "l2_regularization": 1.0,
    },
    {
        "objective": "regression",
        "kind": "hist",
        "min_samples_leaf": 10,
        "max_leaf_nodes": 15,
        "learning_rate": 0.05,
        "l2_regularization": 1.0,
    },
    {
        "objective": "regression",
        "kind": "hist",
        "min_samples_leaf": 20,
        "max_leaf_nodes": 31,
        "learning_rate": 0.03,
        "l2_regularization": 2.0,
    },
)
CLASSIFICATION_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 1.01)
REGRESSION_THRESHOLDS = (
    0.0,
    0.10,
    0.15,
    0.20,
    0.25,
    0.50,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    100.0,
)
MAX_QWEN_NORMALIZED_CHARS = 20
BOOTSTRAP_COUNT = 2000


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _similarity(left: str, right: str) -> float:
    left = normalize_text(left)
    right = normalize_text(right)
    return 1.0 - cer_stats(left, right).errors / max(len(left), len(right), 1)


def _prototype_summary(text: str, prototypes: tuple[str, ...]) -> dict[str, float]:
    normalized = normalize_text(text)
    if not prototypes:
        return {
            "max": 0.0,
            "second": 0.0,
            "top5_mean": 0.0,
            "exact": 0.0,
        }
    scores = sorted(
        (
            float(Levenshtein.normalized_similarity(normalized, prototype))
            for prototype in prototypes
        ),
        reverse=True,
    )
    return {
        "max": scores[0],
        "second": scores[min(1, len(scores) - 1)],
        "top5_mean": float(np.mean(scores[:5])),
        "exact": float(scores[0] == 1.0),
    }


def _prototype_features(
    row,
    qwen_text: str,
    selected_action: str,
    prototypes: tuple[str, ...],
) -> dict[str, float]:
    qwen = _prototype_summary(qwen_text, prototypes)
    selected = _prototype_summary(row.texts[selected_action], prototypes)
    candidate_scores = [
        _prototype_summary(row.texts[action], prototypes)["max"]
        for action in ROUTER_ACTIONS
    ]
    candidate_max = float(max(candidate_scores))
    return {
        "prototype_count": float(len(prototypes)),
        "qwen_prototype_max": qwen["max"],
        "qwen_prototype_second": qwen["second"],
        "qwen_prototype_top5_mean": qwen["top5_mean"],
        "qwen_prototype_margin": qwen["max"] - qwen["second"],
        "qwen_prototype_exact": qwen["exact"],
        "selected_prototype_max": selected["max"],
        "selected_prototype_exact": selected["exact"],
        "candidate_prototype_max": candidate_max,
        "qwen_minus_selected_prototype": qwen["max"] - selected["max"],
        "qwen_minus_candidate_prototype": qwen["max"] - candidate_max,
        "qwen_closer_than_all_candidates": float(qwen["max"] > candidate_max),
    }


def _qwen_features(
    row,
    qwen_text: str,
    latency_ms: float,
    hotwords: tuple[str, ...],
    *,
    selected_action: str | None = None,
    prototypes: tuple[str, ...] | None = None,
):
    qwen = normalize_text(qwen_text)
    texts = {action: normalize_text(row.texts[action]) for action in ROUTER_ACTIONS}
    similarities = [_similarity(qwen, text) for text in texts.values()]
    lengths = [len(text) for text in texts.values()]
    pairwise = [
        _similarity(texts[left], texts[right])
        for index, left in enumerate(ROUTER_ACTIONS)
        for right in ROUTER_ACTIONS[index + 1 :]
    ]
    features = {
        "qwen_empty": float(not qwen),
        "qwen_length": float(len(qwen)),
        "qwen_raw_length": float(len(qwen_text)),
        "qwen_punctuation_chars": float(max(0, len(qwen_text) - len(qwen))),
        "qwen_latency_ms": float(latency_ms),
        "qwen_similarity_mean": float(np.mean(similarities)),
        "qwen_similarity_min": float(np.min(similarities)),
        "qwen_similarity_max": float(np.max(similarities)),
        "qwen_similarity_std": float(np.std(similarities)),
        "qwen_agreement_count": float(sum(qwen == text for text in texts.values())),
        "qwen_length_from_candidate_mean": float(len(qwen) - np.mean(lengths)),
        "qwen_length_from_candidate_median": float(len(qwen) - np.median(lengths)),
        "qwen_length_ratio_candidate_mean": float(len(qwen) / max(np.mean(lengths), 1.0)),
        "candidate_pairwise_similarity_mean": float(np.mean(pairwise)),
        "candidate_pairwise_similarity_max": float(np.max(pairwise)),
        "hotword_match_count": float(sum(token in qwen for token in hotwords)),
        **{
            f"qwen_similarity_{action}": _similarity(qwen, texts[action])
            for action in ROUTER_ACTIONS
        },
    }
    if prototypes is not None:
        if selected_action is None:
            raise ValueError("selected_action is required with prototype features")
        features.update(
            _prototype_features(row, qwen_text, selected_action, prototypes)
        )
    return features


def _build_matrix(
    rows,
    utility_matrix,
    utility_schema,
    qwen,
    hotwords_by_id,
    decisions,
    actions,
    prototypes_by_id=None,
):
    raw = []
    for index, row in enumerate(rows):
        item = {
            name: float(utility_matrix[index, column])
            for column, name in enumerate(utility_schema)
        }
        qrow = qwen[row.id]
        item.update(
            _qwen_features(
                row,
                str(qrow.get("text", "")),
                float(qrow.get("latency_ms", 0.0)),
                hotwords_by_id[row.id],
                selected_action=actions[index],
                prototypes=(
                    None if prototypes_by_id is None else prototypes_by_id[row.id]
                ),
            )
        )
        item["final_accepted"] = float(bool(decisions[index]))
        for action in ROUTER_ACTIONS:
            item[f"final_action_{action}"] = float(actions[index] == action)
        raw.append(item)
    schema = tuple(raw[0])
    if any(tuple(item) != schema for item in raw):
        raise ValueError("R32 feature schema drift")
    matrix = np.asarray([[item[name] for name in schema] for item in raw], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("R32 features must be finite")
    return matrix, schema


def _fold_prototypes_by_id(
    rows,
    labels,
    groups,
    fold_by_id,
    held_fold: int,
) -> dict[str, tuple[str, ...]]:
    """Build deployable label prototypes without held-fold or same-group labels."""
    training = [
        (normalize_text(str(labels[row.id])), groups[index])
        for index, row in enumerate(rows)
        if labels[row.id] is not None and int(fold_by_id[row.id]) != held_fold
    ]
    result = {}
    for index, row in enumerate(rows):
        result[row.id] = tuple(
            sorted(
                {
                    text
                    for text, group in training
                    if group != groups[index] and text
                }
            )
        )
    return result


def _model(config, seed):
    if config["kind"] == "hist":
        cls = (
            HistGradientBoostingClassifier
            if config["objective"] == "classification"
            else HistGradientBoostingRegressor
        )
        kwargs = dict(
            max_iter=160,
            min_samples_leaf=config["min_samples_leaf"],
            max_leaf_nodes=config["max_leaf_nodes"],
            learning_rate=config["learning_rate"],
            l2_regularization=config["l2_regularization"],
            random_state=seed,
        )
        if config["objective"] == "classification":
            kwargs["class_weight"] = "balanced"
        return cls(**kwargs)
    if config["objective"] == "classification":
        cls = ExtraTreesClassifier if config["kind"] == "extra" else RandomForestClassifier
    else:
        cls = ExtraTreesRegressor if config["kind"] == "extra" else RandomForestRegressor
    kwargs = dict(
        n_estimators=160,
        min_samples_leaf=config["min_samples_leaf"],
        max_features=config["max_features"],
        random_state=seed,
        n_jobs=1,
    )
    if config["objective"] == "classification":
        kwargs["class_weight"] = "balanced"
    return cls(**kwargs)


def _predict_help_probability(model, matrix):
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(matrix), dtype=np.float64)
    return model.predict_proba(matrix)[:, classes.index(1)]


def _fold_rank_average(score_vectors, rows, fold_by_id, eligible) -> np.ndarray:
    result = np.zeros(len(rows), dtype=np.float64)
    for scores in score_vectors:
        ranked = np.zeros(len(rows), dtype=np.float64)
        for fold in range(CORE_SPLITS):
            indexes = np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if int(fold_by_id[row.id]) == fold and eligible[index]
                ],
                dtype=np.int64,
            )
            order = np.argsort(scores[indexes], kind="stable")
            values = np.empty(len(indexes), dtype=np.float64)
            values[order] = (np.arange(len(indexes)) + 0.5) / max(len(indexes), 1)
            ranked[indexes] = values
        result += ranked
    return result / len(score_vectors)


def _bootstrap_gain_p05(gains, groups) -> float:
    names, codes = np.unique(np.asarray(groups), return_inverse=True)
    grouped = np.bincount(codes, weights=np.asarray(gains), minlength=len(names))
    rng = np.random.default_rng(SEED + 32)
    draws = np.asarray(
        [
            float(
                grouped
                @ np.bincount(
                    rng.integers(0, len(names), size=len(names)),
                    minlength=len(names),
                )
            )
            for _ in range(BOOTSTRAP_COUNT)
        ]
    )
    return float(np.quantile(draws, 0.05))


def _evaluate(rows, labels, groups, decisions, actions, qwen, scores, threshold):
    baseline = _metrics(rows, labels, decisions, actions)
    gains = []
    helpful = harmful = ties = switches = final_errors = 0
    for index, row in enumerate(rows):
        label = labels[row.id]
        if label is None:
            gains.append(0)
            continue
        before_text = row.texts[actions[index]] if decisions[index] else ""
        before = cer_stats(str(label), before_text).errors
        qtext = str(qwen[row.id].get("text", ""))
        qnorm = normalize_text(qtext)
        switch = bool(
            decisions[index]
            and qnorm
            and len(qnorm) <= MAX_QWEN_NORMALIZED_CHARS
            and scores[index] >= threshold
        )
        after = cer_stats(str(label), qtext if switch else before_text).errors
        gain = before - after
        gains.append(gain)
        switches += int(switch)
        helpful += int(switch and gain > 0)
        harmful += int(switch and gain < 0)
        ties += int(switch and gain == 0)
        final_errors += after
    gain = int(sum(gains))
    final_cer = final_errors / baseline["ref_chars"]
    overall = ((1.0 - final_cer) + baseline["rr"]) / 2.0
    return {
        "threshold": threshold,
        "overall": float(overall),
        "cer": float(final_cer),
        "rr": baseline["rr"],
        "errors": int(final_errors),
        "ref_chars": baseline["ref_chars"],
        "false_accepts": baseline["false_accepts"],
        "net_character_gain": gain,
        "switches": switches,
        "helpful": helpful,
        "harmful": harmful,
        "ties": ties,
        "group_bootstrap_net_gain_p05": _bootstrap_gain_p05(gains, groups),
    }


def _bootstrap_overall_delta_p05(rows, labels, groups, baseline_decisions, baseline_actions, final_decisions, final_texts):
    names, codes = np.unique(np.asarray(groups), return_inverse=True)
    count = len(names)
    refs = np.zeros(len(rows), dtype=np.float64)
    base_errors = np.zeros(len(rows), dtype=np.float64)
    final_errors = np.zeros(len(rows), dtype=np.float64)
    negatives = np.zeros(len(rows), dtype=np.float64)
    base_cr = np.zeros(len(rows), dtype=np.float64)
    final_cr = np.zeros(len(rows), dtype=np.float64)
    for index, row in enumerate(rows):
        label = labels[row.id]
        if label is None:
            negatives[index] = 1.0
            base_cr[index] = float(not baseline_decisions[index])
            final_cr[index] = float(not final_decisions[index])
            continue
        refs[index] = cer_stats(str(label), "").ref_chars
        base_text = row.texts[baseline_actions[index]] if baseline_decisions[index] else ""
        base_errors[index] = cer_stats(str(label), base_text).errors
        final_errors[index] = cer_stats(str(label), final_texts[index]).errors
    grouped = {
        "refs": np.bincount(codes, weights=refs, minlength=count),
        "base_errors": np.bincount(codes, weights=base_errors, minlength=count),
        "final_errors": np.bincount(codes, weights=final_errors, minlength=count),
        "negatives": np.bincount(codes, weights=negatives, minlength=count),
        "base_cr": np.bincount(codes, weights=base_cr, minlength=count),
        "final_cr": np.bincount(codes, weights=final_cr, minlength=count),
    }
    rng = np.random.default_rng(SEED + 33)
    draws = []
    while len(draws) < BOOTSTRAP_COUNT:
        mult = np.bincount(rng.integers(0, count, size=count), minlength=count)
        ref = float(grouped["refs"] @ mult)
        neg = float(grouped["negatives"] @ mult)
        if ref <= 0 or neg <= 0:
            continue
        before = (
            1.0
            - float(grouped["base_errors"] @ mult) / ref
            + float(grouped["base_cr"] @ mult) / neg
        ) / 2.0
        after = (
            1.0
            - float(grouped["final_errors"] @ mult) / ref
            + float(grouped["final_cr"] @ mult) / neg
        ) / 2.0
        draws.append(after - before)
    return float(np.quantile(np.asarray(draws), 0.05))


def _evaluate_combined(
    rows,
    labels,
    groups,
    baseline_decisions,
    baseline_actions,
    qwen,
    accepted_scores,
    accepted_threshold,
    rejected_scores,
    rejected_threshold,
):
    baseline = _metrics(rows, labels, baseline_decisions, baseline_actions)
    final_decisions = []
    final_texts = []
    helpful = harmful = ties = accepted_switches = rejected_rescues = 0
    for index, row in enumerate(rows):
        qtext = str(qwen[row.id].get("text", ""))
        qnorm = normalize_text(qtext)
        guard = bool(qnorm and len(qnorm) <= MAX_QWEN_NORMALIZED_CHARS)
        if baseline_decisions[index]:
            use_qwen = bool(guard and accepted_scores[index] >= accepted_threshold)
            text = qtext if use_qwen else row.texts[baseline_actions[index]]
            accepted = True
            accepted_switches += int(use_qwen)
        else:
            use_qwen = bool(guard and rejected_scores[index] >= rejected_threshold)
            text = qtext if use_qwen else ""
            accepted = use_qwen
            rejected_rescues += int(use_qwen)
        final_decisions.append(accepted)
        final_texts.append(text)
        label = labels[row.id]
        if label is None or not use_qwen:
            continue
        before_text = (
            row.texts[baseline_actions[index]] if baseline_decisions[index] else ""
        )
        gain = cer_stats(str(label), before_text).errors - cer_stats(str(label), text).errors
        helpful += int(gain > 0)
        harmful += int(gain < 0)
        ties += int(gain == 0)
    errors = refs = negatives = correct_rejects = 0
    for row, accepted, text in zip(rows, final_decisions, final_texts):
        label = labels[row.id]
        if label is None:
            negatives += 1
            correct_rejects += int(not accepted)
        else:
            stat = cer_stats(str(label), text if accepted else "")
            errors += stat.errors
            refs += stat.ref_chars
    rr = correct_rejects / negatives
    cer = errors / refs
    return {
        "accepted_threshold": float(accepted_threshold),
        "rejected_threshold": float(rejected_threshold),
        "overall": float(((1.0 - cer) + rr) / 2.0),
        "cer": float(cer),
        "rr": float(rr),
        "errors": int(errors),
        "ref_chars": int(refs),
        "false_accepts": int(negatives - correct_rejects),
        "delta_overall": float(((1.0 - cer) + rr) / 2.0 - baseline["overall"]),
        "accepted_switches": accepted_switches,
        "rejected_rescues": rejected_rescues,
        "helpful": helpful,
        "harmful": harmful,
        "ties": ties,
        "group_bootstrap_delta_overall_p05": _bootstrap_overall_delta_p05(
            rows,
            labels,
            groups,
            baseline_decisions,
            baseline_actions,
            final_decisions,
            final_texts,
        ),
    }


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
    group_values = [manifest.groups_by_id[row.id] for row in rows]
    folds = _manifest_folds(rows, manifest)

    fit_roles = {
        row.id: ("train" if manifest.roles_by_id.get(row.id) == "train_core" else "excluded")
        for row in all_rows
    }
    frozen = _frozen_selection(_load_selection(args.selection_input)["selection"])
    gate, _router, _text, fit_rows, _ = _fit(
        all_rows,
        joined,
        all_labels,
        fit_roles,
        include_validation=False,
        router_action_order=R14_ROUTER_ACTIONS,
    )
    if [row.id for row in fit_rows] != [row.id for row in rows]:
        raise ValueError("R32 core fit order drift")
    text_oof = _oof_text_scores(rows, labels, group_values, folds)
    gate_scores = _selection_scores_from_calibrated(
        frozen,
        _validation_calibrated_scores(gate, dict(gate.oof_scores)),
        text_oof,
    )
    base_decisions = np.asarray(gate_scores >= float(frozen.threshold), dtype=np.bool_)
    incumbents, action_values = _oof_action_values(rows, joined_rows, labels, folds)
    original_index = np.asarray(
        [
            index
            for index, row in enumerate(rows)
            if lineage[row.id].augmentation_id == "original"
        ],
        dtype=np.int64,
    )
    original_rows = [rows[index] for index in original_index]
    original_labels = {row.id: labels[row.id] for row in original_rows}
    original_groups = [group_values[index] for index in original_index]
    action_selected, _action_candidates, _ = _select_action_margin(
        original_rows,
        original_labels,
        original_groups,
        [incumbents[index] for index in original_index],
        action_values[original_index],
    )
    final_actions = apply_action_value_router(
        incumbents, action_values, margin=float(action_selected["margin"])
    )
    utility_matrix, utility_schema = build_utility_matrix(
        rows,
        joined_rows,
        gate_scores,
        base_decisions,
        incumbents,
        final_actions,
        action_values,
        gate_threshold=float(frozen.threshold),
        action_margin=float(action_selected["margin"]),
    )
    targets = utility_flip_targets(rows, labels, base_decisions, final_actions)
    flip_scores = np.full(len(rows), np.nan, dtype=np.float64)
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
    _base, utility_selected, _thresholds, final_decisions = _select_flip_thresholds(
        original_rows,
        original_labels,
        original_groups,
        [final_actions[index] for index in original_index],
        base_decisions[original_index],
        flip_scores[original_index],
    )

    qwen_rows = _read_jsonl(args.qwen_decode)
    qwen = {str(row["id"]): row for row in qwen_rows}
    if len(qwen) != len(qwen_rows) or set(qwen) != {row.id for row in original_rows}:
        raise ValueError("Qwen decode must exactly cover original train-core IDs")
    hotword_provenance = {}
    if args.fold_hotwords_root is not None:
        fold_manifest_path = args.fold_hotwords_root / "manifest.json"
        fold_manifest = json.loads(fold_manifest_path.read_text(encoding="utf-8"))
        hotwords_by_fold = {
            int(entry["fold"]): tuple(
                (args.fold_hotwords_root / f"fold_{int(entry['fold'])}" / "hotwords.txt")
                .read_text(encoding="utf-8-sig")
                .split()
            )
            for entry in fold_manifest["entries"]
        }
        hotwords_by_id = {
            row.id: hotwords_by_fold[int(manifest.core_fold_by_id[row.id])]
            for row in original_rows
        }
        hotword_provenance["fold_hotwords_manifest_sha256"] = _sha(fold_manifest_path)
    else:
        hotwords = tuple(args.hotwords_file.read_text(encoding="utf-8-sig").split())
        hotwords_by_id = {row.id: hotwords for row in original_rows}
        hotword_provenance["hotwords_sha256"] = _sha(args.hotwords_file)
    original_actions = [final_actions[index] for index in original_index]
    matrix, schema = _build_matrix(
        original_rows,
        utility_matrix[original_index],
        utility_schema,
        qwen,
        hotwords_by_id,
        final_decisions,
        original_actions,
    )
    matrices_by_fold = [matrix] * len(folds)
    if args.prototype_features:
        matrices_by_fold = []
        prototype_schemas = []
        for held_fold in range(len(folds)):
            prototypes_by_id = _fold_prototypes_by_id(
                original_rows,
                original_labels,
                original_groups,
                manifest.core_fold_by_id,
                held_fold,
            )
            fold_matrix, fold_schema = _build_matrix(
                original_rows,
                utility_matrix[original_index],
                utility_schema,
                qwen,
                hotwords_by_id,
                final_decisions,
                original_actions,
                prototypes_by_id=prototypes_by_id,
            )
            matrices_by_fold.append(fold_matrix)
            prototype_schemas.append(fold_schema)
        if any(item != prototype_schemas[0] for item in prototype_schemas):
            raise ValueError("R32 prototype feature schema drift across folds")
        schema = prototype_schemas[0]
    gains = np.zeros(len(original_rows), dtype=np.int64)
    helpful = np.zeros(len(original_rows), dtype=np.int64)
    for index, row in enumerate(original_rows):
        label = original_labels[row.id]
        if label is None or not final_decisions[index]:
            continue
        before = cer_stats(str(label), row.texts[original_actions[index]]).errors
        after = cer_stats(str(label), str(qwen[row.id].get("text", ""))).errors
        gains[index] = before - after
        helpful[index] = int(after < before)

    reports = []
    score_vectors = []
    for config_index, config in enumerate(CONFIGS):
        scores = np.zeros(len(original_rows), dtype=np.float64)
        for fold in range(len(folds)):
            train = np.asarray(
                [
                    index
                    for index, row in enumerate(original_rows)
                    if manifest.core_fold_by_id[row.id] != fold and final_decisions[index]
                ],
                dtype=np.int64,
            )
            held = np.asarray(
                [
                    index
                    for index, row in enumerate(original_rows)
                    if manifest.core_fold_by_id[row.id] == fold and final_decisions[index]
                ],
                dtype=np.int64,
            )
            counts = Counter(original_groups[index] for index in train)
            weights = np.asarray(
                [1.0 / counts[original_groups[index]] for index in train],
                dtype=np.float64,
            )
            model = _model(config, SEED + 100 * config_index + fold)
            fold_matrix = matrices_by_fold[fold]
            if config["objective"] == "classification":
                model.fit(fold_matrix[train], helpful[train], sample_weight=weights)
                scores[held] = _predict_help_probability(model, fold_matrix[held])
            else:
                regression_weights = weights * (1.0 + 2.0 * helpful[train])
                model.fit(
                    fold_matrix[train],
                    np.clip(gains[train], -10, 10),
                    sample_weight=regression_weights,
                )
                scores[held] = model.predict(fold_matrix[held])
        thresholds = (
            CLASSIFICATION_THRESHOLDS
            if config["objective"] == "classification"
            else REGRESSION_THRESHOLDS
        )
        candidates = [
            _evaluate(
                original_rows,
                original_labels,
                original_groups,
                final_decisions,
                original_actions,
                qwen,
                scores,
                threshold,
            )
            for threshold in thresholds
        ]
        selected = max(
            candidates,
            key=lambda item: (
                item["overall"],
                item["group_bootstrap_net_gain_p05"],
                -item["switches"],
            ),
        )
        reports.append({"config": config, "selected": selected, "candidates": candidates})
        score_vectors.append(scores.copy())
    top_three = sorted(
        range(len(reports)),
        key=lambda index: reports[index]["selected"]["net_character_gain"],
        reverse=True,
    )[:3]
    regression_members = [
        index for index, config in enumerate(CONFIGS) if config["objective"] == "regression"
    ]
    for name, members in (
        ("rank_top3", top_three),
        ("rank_regression", regression_members),
        ("rank_all", list(range(len(score_vectors)))),
    ):
        scores = _fold_rank_average(
            [score_vectors[index] for index in members],
            original_rows,
            manifest.core_fold_by_id,
            final_decisions,
        )
        held_scores = scores[final_decisions]
        thresholds = sorted(
            {
                float(np.max(held_scores) + 1e-9),
                *(float(np.quantile(held_scores, q)) for q in np.linspace(0.0, 1.0, 31)),
            }
        )
        candidates = [
            _evaluate(
                original_rows,
                original_labels,
                original_groups,
                final_decisions,
                original_actions,
                qwen,
                scores,
                threshold,
            )
            for threshold in thresholds
        ]
        selected = max(
            candidates,
            key=lambda item: (
                item["overall"],
                item["group_bootstrap_net_gain_p05"],
                -item["switches"],
            ),
        )
        reports.append(
            {
                "config": {"objective": "rank", "kind": name, "members": members},
                "selected": selected,
                "candidates": candidates,
            }
        )
        score_vectors.append(scores.copy())
    best_index = max(
        range(len(reports)),
        key=lambda index: (
            reports[index]["selected"]["overall"],
            reports[index]["selected"]["group_bootstrap_net_gain_p05"],
        ),
    )
    best = reports[best_index]
    best_scores = score_vectors[best_index]

    total_ref = sum(
        cer_stats(str(original_labels[row.id]), "").ref_chars
        for row in original_rows
        if original_labels[row.id] is not None
    )
    negative_count = sum(original_labels[row.id] is None for row in original_rows)
    negative_penalty = total_ref / negative_count
    rejected_utility = np.zeros(len(original_rows), dtype=np.float64)
    rejected_helpful = np.zeros(len(original_rows), dtype=np.int64)
    for index, row in enumerate(original_rows):
        if final_decisions[index]:
            continue
        label = original_labels[row.id]
        if label is None:
            rejected_utility[index] = -negative_penalty
            continue
        before = cer_stats(str(label), "").errors
        after = cer_stats(str(label), str(qwen[row.id].get("text", ""))).errors
        rejected_utility[index] = np.clip(before - after, -30.0, 30.0)
        rejected_helpful[index] = int(after < before)

    rejected_reports = []
    rejected_score_vectors = []
    for config_index, config in enumerate(CONFIGS):
        rejected_scores = np.zeros(len(original_rows), dtype=np.float64)
        for fold in range(len(folds)):
            train = np.asarray(
                [
                    index
                    for index, row in enumerate(original_rows)
                    if manifest.core_fold_by_id[row.id] != fold and not final_decisions[index]
                ],
                dtype=np.int64,
            )
            held = np.asarray(
                [
                    index
                    for index, row in enumerate(original_rows)
                    if manifest.core_fold_by_id[row.id] == fold and not final_decisions[index]
                ],
                dtype=np.int64,
            )
            counts = Counter(original_groups[index] for index in train)
            weights = np.asarray(
                [1.0 / counts[original_groups[index]] for index in train],
                dtype=np.float64,
            )
            model = _model(config, SEED + 1000 + 100 * config_index + fold)
            fold_matrix = matrices_by_fold[fold]
            if config["objective"] == "classification":
                model.fit(
                    fold_matrix[train], rejected_helpful[train], sample_weight=weights
                )
                rejected_scores[held] = _predict_help_probability(
                    model, fold_matrix[held]
                )
            else:
                model.fit(
                    fold_matrix[train],
                    rejected_utility[train],
                    sample_weight=weights,
                )
                rejected_scores[held] = model.predict(fold_matrix[held])
        held_scores = rejected_scores[~final_decisions]
        threshold_candidates = sorted(
            {
                float(np.max(held_scores) + 1e-9),
                *(float(np.quantile(held_scores, q)) for q in (
                    0.50, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95,
                    0.97, 0.98, 0.99, 0.995, 1.0,
                )),
            }
        )
        candidates = []
        for threshold in threshold_candidates:
            result = _evaluate_combined(
                original_rows,
                original_labels,
                original_groups,
                final_decisions,
                original_actions,
                qwen,
                best_scores,
                best["selected"]["threshold"],
                rejected_scores,
                threshold,
            )
            if result["rr"] >= 0.94:
                candidates.append(result)
        selected = max(
            candidates,
            key=lambda item: (
                item["overall"],
                item["group_bootstrap_delta_overall_p05"],
                -item["rejected_rescues"],
            ),
        )
        rejected_reports.append(
            {"config": config, "selected": selected, "candidates": candidates}
        )
        rejected_score_vectors.append(rejected_scores.copy())
    rejected_top_three = sorted(
        range(len(rejected_reports)),
        key=lambda index: rejected_reports[index]["selected"]["overall"],
        reverse=True,
    )[:3]
    for name, members in (
        ("rank_top3", rejected_top_three),
        ("rank_regression", regression_members),
        ("rank_all", list(range(len(rejected_score_vectors)))),
    ):
        rejected_scores = _fold_rank_average(
            [rejected_score_vectors[index] for index in members],
            original_rows,
            manifest.core_fold_by_id,
            ~final_decisions,
        )
        held_scores = rejected_scores[~final_decisions]
        threshold_candidates = sorted(
            {
                float(np.max(held_scores) + 1e-9),
                *(float(np.quantile(held_scores, q)) for q in np.linspace(0.5, 1.0, 41)),
            }
        )
        candidates = []
        for threshold in threshold_candidates:
            result = _evaluate_combined(
                original_rows,
                original_labels,
                original_groups,
                final_decisions,
                original_actions,
                qwen,
                best_scores,
                best["selected"]["threshold"],
                rejected_scores,
                threshold,
            )
            if result["rr"] >= 0.94:
                candidates.append(result)
        selected = max(
            candidates,
            key=lambda item: (
                item["overall"],
                item["group_bootstrap_delta_overall_p05"],
                -item["rejected_rescues"],
            ),
        )
        rejected_reports.append(
            {
                "config": {"objective": "rank", "kind": name, "members": members},
                "selected": selected,
                "candidates": candidates,
            }
        )
        rejected_score_vectors.append(rejected_scores.copy())
    combined_best_index = max(
        range(len(rejected_reports)),
        key=lambda index: (
            rejected_reports[index]["selected"]["overall"],
            rejected_reports[index]["selected"]["group_bootstrap_delta_overall_p05"],
        ),
    )
    combined_best = rejected_reports[combined_best_index]
    best_rejected_scores = rejected_score_vectors[combined_best_index]
    proceed = (
        combined_best["selected"]["overall"] >= 0.81
        and combined_best["selected"]["rr"] >= 0.94
        and combined_best["selected"]["group_bootstrap_delta_overall_p05"] >= 0.003
        and combined_best["selected"]["helpful"] >= 2 * combined_best["selected"]["harmful"]
    )
    if args.model_output is not None:
        if not args.prototype_features:
            raise ValueError("final Qwen ranker export requires prototype features")
        if args.model_output.exists():
            raise FileExistsError(args.model_output)
        full_prototypes = _fold_prototypes_by_id(
            original_rows,
            original_labels,
            original_groups,
            manifest.core_fold_by_id,
            held_fold=-1,
        )
        full_matrix, full_schema = _build_matrix(
            original_rows,
            utility_matrix[original_index],
            utility_schema,
            qwen,
            hotwords_by_id,
            final_decisions,
            original_actions,
            prototypes_by_id=full_prototypes,
        )
        if full_schema != schema:
            raise ValueError("final Qwen ranker feature schema drift")

        accepted_train = np.flatnonzero(final_decisions)
        accepted_counts = Counter(original_groups[index] for index in accepted_train)
        accepted_weights = np.asarray(
            [1.0 / accepted_counts[original_groups[index]] for index in accepted_train],
            dtype=np.float64,
        )
        accepted_model = _model(best["config"], SEED + 3200)
        if best["config"]["objective"] == "classification":
            accepted_model.fit(
                full_matrix[accepted_train],
                helpful[accepted_train],
                sample_weight=accepted_weights,
            )
        else:
            accepted_model.fit(
                full_matrix[accepted_train],
                np.clip(gains[accepted_train], -10, 10),
                sample_weight=accepted_weights * (1.0 + 2.0 * helpful[accepted_train]),
            )

        rejected_train = np.flatnonzero(~final_decisions)
        rejected_counts = Counter(original_groups[index] for index in rejected_train)
        rejected_weights = np.asarray(
            [1.0 / rejected_counts[original_groups[index]] for index in rejected_train],
            dtype=np.float64,
        )
        rejected_model = _model(combined_best["config"], SEED + 3300)
        if combined_best["config"]["objective"] == "classification":
            rejected_model.fit(
                full_matrix[rejected_train],
                rejected_helpful[rejected_train],
                sample_weight=rejected_weights,
            )
        else:
            rejected_model.fit(
                full_matrix[rejected_train],
                rejected_utility[rejected_train],
                sample_weight=rejected_weights,
            )
        model_payload = {
            "artifact_kind": "r38_qwen_prototype_ranker_bundle",
            "schema_version": "v1",
            "feature_schema": full_schema,
            "accepted_model": accepted_model,
            "accepted_config": best["config"],
            "accepted_threshold": float(best["selected"]["threshold"]),
            "rejected_model": rejected_model,
            "rejected_config": combined_best["config"],
            "rejected_threshold": float(
                combined_best["selected"]["rejected_threshold"]
            ),
            "prototype_labels": tuple(
                sorted(
                    {
                        normalize_text(str(label))
                        for label in original_labels.values()
                        if label is not None
                    }
                )
            ),
            "max_qwen_normalized_chars": MAX_QWEN_NORMALIZED_CHARS,
            "oof_selected": combined_best["selected"],
        }
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        args.model_output.write_bytes(pickle.dumps(model_payload, protocol=5))
    diagnostics = []
    accepted_threshold = float(best["selected"]["threshold"])
    rejected_threshold = float(combined_best["selected"]["rejected_threshold"])
    for index, row in enumerate(original_rows):
        label = original_labels[row.id]
        baseline_text = (
            row.texts[original_actions[index]] if final_decisions[index] else ""
        )
        qwen_text = str(qwen[row.id].get("text", ""))
        qwen_norm = normalize_text(qwen_text)
        guard = bool(qwen_norm and len(qwen_norm) <= MAX_QWEN_NORMALIZED_CHARS)
        score = (
            float(best_scores[index])
            if final_decisions[index]
            else float(best_rejected_scores[index])
        )
        threshold = accepted_threshold if final_decisions[index] else rejected_threshold
        use_qwen = bool(guard and score >= threshold)
        if label is None:
            baseline_error = qwen_error = six_oracle_error = final_error = None
        else:
            baseline_error = cer_stats(str(label), baseline_text).errors
            qwen_error = cer_stats(str(label), qwen_text).errors
            six_oracle_error = min(
                cer_stats(str(label), row.texts[action]).errors
                for action in ROUTER_ACTIONS
            )
            final_text = qwen_text if use_qwen else baseline_text
            final_error = cer_stats(str(label), final_text).errors
        diagnostics.append(
            {
                "id": row.id,
                "fold": int(manifest.core_fold_by_id[row.id]),
                "group": original_groups[index],
                "positive": label is not None,
                "baseline_accepted": bool(final_decisions[index]),
                "baseline_action": original_actions[index],
                "qwen_guard": guard,
                "qwen_score": score,
                "qwen_threshold": threshold,
                "qwen_selected": use_qwen,
                "qwen_normalized_length": len(qwen_norm),
                "baseline_error": baseline_error,
                "qwen_error": qwen_error,
                "six_oracle_error": six_oracle_error,
                "final_error": final_error,
            }
        )
    payload = {
        "artifact_kind": "r32_qwen_rescue_oof",
        "schema_version": "v1",
        "decision": "PROCEED_TO_LOCKED_DEV" if proceed else "REJECT",
        "promotion_gate": {
            "overall": 0.81,
            "rr": 0.94,
            "bootstrap_net_gain_p05": 20.0,
            "helpful_to_harmful_ratio": 2.0,
        },
        "fixed_guard": {"max_qwen_normalized_chars": MAX_QWEN_NORMALIZED_CHARS},
        "prototype_features": bool(args.prototype_features),
        "base_utility_selected": utility_selected,
        "qwen_accepted_oracle_gain_chars": int(np.maximum(gains, 0).sum()),
        "qwen_accepted_helpful_rows": int(helpful.sum()),
        "qwen_rejected_oracle_gain_chars": int(np.maximum(rejected_utility, 0).sum()),
        "qwen_rejected_helpful_rows": int(rejected_helpful.sum()),
        "feature_count": len(schema),
        "best": best,
        "reports": reports,
        "combined_best": combined_best,
        "rejected_reports": rejected_reports,
        "diagnostics": diagnostics,
        "provenance": {
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "lineage_sha256": _sha(args.lineage),
            "dev_manifest_sha256": _sha(args.dev_manifest),
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "qwen_decode_sha256": _sha(args.qwen_decode),
            **hotword_provenance,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"decision": payload["decision"], "best": combined_best["selected"]},
            ensure_ascii=False,
        )
    )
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
    parser.add_argument("--qwen-decode", type=Path, required=True)
    hotwords = parser.add_mutually_exclusive_group(required=True)
    hotwords.add_argument("--hotwords-file", type=Path)
    hotwords.add_argument("--fold-hotwords-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prototype-features", action="store_true")
    parser.add_argument("--model-output", type=Path)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
