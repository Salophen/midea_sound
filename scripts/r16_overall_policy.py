"""Train-OOF selection and one-shot validation for the R16 Overall policy.

R16 keeps the frozen R14 gate/router as its baseline, then adds:

1. a candidate character-gain router over primary/r3/tse/sensevoice/Whisper;
2. a bidirectional utility policy that may flip either side of the gate.

All margins are selected from group-disjoint train OOF predictions.  The
``validate`` command verifies the OOF provenance, refits train-only models,
freezes every prediction, and only then opens validation labels.  Internal-test
labels are never accepted by this script.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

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
from xh202615.metrics import cer_stats
from xh202615.r12_calibrated_gate import _validation_calibrated_scores
from xh202615.r12_candidate_router import (
    R14_ROUTER_ACTIONS,
    fit_train_candidate_router,
    predict_router_actions,
)
from xh202615.r12_text_presence import fit_train_text_presence, predict_text_presence
from xh202615.r16_overall_policy import (
    ACTION_VALUE_CANDIDATES,
    apply_action_value_router,
    apply_utility_flips,
    build_utility_matrix,
    fit_train_action_value_router,
    fit_train_utility_flip_policy,
    predict_action_values,
    predict_flip_utility,
    utility_flip_targets,
)


SEED = 20260812
N_SPLITS = 3
BOOTSTRAP_COUNT = 2000
RAW_RR_FLOOR = 0.94
BOOTSTRAP_RR_P05_FLOOR = 0.89
# R19 hybrid calibration plus the frozen R17 command corrector is the current
# development champion.  Future validation branches must beat the composed
# system, not the older R15-B gate/router baseline.
CHAMPION_OVERALL = 0.7922404933196301
TARGET_OVERALL = 0.81
ACTION_MARGINS = (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
_OOF_KIND = "r16_overall_policy_oof"
_POLICY_KIND = "r16_utility_policy"
_WHISPER_CONFIDENCE_FIELDS = (
    "avg_logprob",
    "min_logprob",
    "q10_logprob",
    "top1_mean",
    "top1_min",
    "margin_mean",
    "entropy_mean",
    "low_conf_ratio",
    "no_speech_prob",
    "eot_logprob",
    "compression_ratio",
    "token_count",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bytes_sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_new(path: Path, payload: str | bytes) -> None:
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, bytes):
        path.write_bytes(payload)
    else:
        path.write_text(payload, encoding="utf-8")


def _folds(groups: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    values = np.asarray(groups)
    if len(set(groups)) < N_SPLITS:
        raise ValueError("R16 OOF requires at least three groups")
    return [
        (np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64))
        for train, test in GroupKFold(n_splits=N_SPLITS).split(
            np.zeros(len(groups)), groups=values
        )
    ]


def _load_train(args):
    rows, lineage, split, roles, groups, records, cache_manifest = _common(args)
    train_parents = [sid for sid, role in split.roles_by_id.items() if role == "train"]
    train_labels = expand_train_labels(
        _load_labels(args.train_labels, train_parents, "train"),
        {
            sid: (item.parent_id, item.augmentation_id, item.role)
            for sid, item in lineage.items()
        },
    )
    all_labels = {row.id: None for row in rows}
    all_labels.update(train_labels)
    joined = _join(rows, groups, records, cache_manifest, all_labels)
    confidence_paths = list(getattr(args, "whisper_confidence", ()) or ())
    if confidence_paths:
        confidence: dict[str, dict[str, object]] = {}
        for path in confidence_paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                item = json.loads(line)
                sample_id = str(item["id"])
                if sample_id in confidence:
                    raise ValueError("Whisper confidence cache contains duplicate IDs")
                confidence[sample_id] = item
        expected_confidence = {
            row.id
            for row in rows
            if roles[row.id] == "validation"
            or (roles[row.id] == "train" and "__aug_" not in row.id)
        }
        if set(confidence) != expected_confidence:
            raise ValueError("Whisper confidence cache must exactly cover original train + validation")
        row_by_id = {row.id: row for row in rows}
        attached = []
        for item in joined:
            record = confidence.get(item.id)
            if record is None:
                attached.append(item)
                continue
            canonical = row_by_id[item.id]
            # The authenticated pVAD cache does not retain an audio path for
            # every validation row.  The frozen lineage manifest does retain
            # the content digest for every canonical sample, so bind the
            # confidence record to that digest instead of requiring a path.
            if record.get("audio_sha256") != lineage[item.id].command_audio_sha256:
                raise ValueError("Whisper confidence audio digest differs from canonical")
            if record.get("text_sha256") != hashlib.sha256(
                canonical.whisper_text.encode("utf-8")
            ).hexdigest():
                raise ValueError("Whisper confidence text digest differs from canonical")
            extra = dict(item.extra)
            for name in _WHISPER_CONFIDENCE_FIELDS:
                value = record.get(name)
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError(f"Whisper confidence field is invalid: {name}")
                extra[f"whisper_tf_{name}"] = float(value)
            attached.append(replace(item, extra=extra))
        joined = attached
    joined_by_id = {item.id: item for item in joined}
    train_rows = [row for row in rows if roles[row.id] == "train"]
    train_joined = [joined_by_id[row.id] for row in train_rows]
    labels = {row.id: train_labels[row.id] for row in train_rows}
    return (
        rows,
        lineage,
        split,
        roles,
        groups,
        records,
        cache_manifest,
        train_rows,
        train_joined,
        labels,
        joined,
    )


def _oof_text_scores(rows, labels, groups, folds) -> np.ndarray:
    scores = np.full(len(rows), np.nan, dtype=np.float64)
    for fold, (train_index, test_index) in enumerate(folds):
        fit_rows = [rows[index] for index in train_index]
        fit_labels = {row.id: labels[row.id] for row in fit_rows}
        model = fit_train_text_presence(fit_rows, fit_labels, seed=SEED + fold)
        scores[test_index] = predict_text_presence(
            model, [rows[index] for index in test_index]
        )
    if not np.isfinite(scores).all():
        raise ValueError("R16 text-presence OOF is incomplete")
    return scores


def _oof_action_values(rows, joined, labels, folds):
    incumbents: list[str | None] = [None] * len(rows)
    values = np.full(
        (len(rows), len(ACTION_VALUE_CANDIDATES)), np.nan, dtype=np.float64
    )
    for fold, (train_index, test_index) in enumerate(folds):
        fit_rows = [rows[index] for index in train_index]
        fit_joined = [joined[index] for index in train_index]
        fit_labels = {row.id: labels[row.id] for row in fit_rows}
        router = fit_train_candidate_router(
            fit_rows,
            fit_joined,
            fit_labels,
            seed=SEED,
            action_order=R14_ROUTER_ACTIONS,
        )
        fit_incumbents = predict_router_actions(router, fit_rows, fit_joined)
        action_model = fit_train_action_value_router(
            fit_rows,
            fit_joined,
            fit_labels,
            fit_incumbents,
            seed=SEED + fold,
        )
        held_rows = [rows[index] for index in test_index]
        held_joined = [joined[index] for index in test_index]
        held_incumbents = predict_router_actions(router, held_rows, held_joined)
        held_values = predict_action_values(
            action_model, held_rows, held_joined, held_incumbents
        )
        values[test_index] = held_values
        for index, action in zip(test_index, held_incumbents):
            incumbents[int(index)] = action
    if any(action is None for action in incumbents):
        raise ValueError("R16 incumbent OOF is incomplete")
    if np.isnan(values).any():
        raise ValueError("R16 action-value OOF is incomplete")
    return tuple(str(action) for action in incumbents), values


def _positive_errors(rows, labels, actions) -> tuple[np.ndarray, np.ndarray]:
    errors = np.zeros(len(rows), dtype=np.int64)
    refs = np.zeros(len(rows), dtype=np.int64)
    for index, (row, action) in enumerate(zip(rows, actions)):
        label = labels[row.id]
        if label is None:
            continue
        stat = cer_stats(str(label), row.texts[action])
        errors[index] = stat.errors
        refs[index] = stat.ref_chars
    return errors, refs


def _bootstrap_gain_p05(gains: np.ndarray, groups: Sequence[str]) -> float:
    names, codes = np.unique(np.asarray(groups), return_inverse=True)
    per_group = np.bincount(codes, weights=gains, minlength=len(names))
    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOTSTRAP_COUNT, dtype=np.float64)
    for index in range(BOOTSTRAP_COUNT):
        multiplicities = np.bincount(
            rng.integers(0, len(names), size=len(names)), minlength=len(names)
        )
        draws[index] = float(per_group @ multiplicities)
    return float(np.quantile(draws, 0.05))


def _select_action_margin(rows, labels, groups, incumbents, values):
    baseline_errors, refs = _positive_errors(rows, labels, incumbents)
    candidates = []
    action_sets = []
    for margin in ACTION_MARGINS:
        actions = apply_action_value_router(incumbents, values, margin=margin)
        final_errors, _ = _positive_errors(rows, labels, actions)
        gains = baseline_errors - final_errors
        selected = np.asarray(
            [left != right for left, right in zip(incumbents, actions)], dtype=np.bool_
        )
        positive = refs > 0
        selected_gains = gains[selected & positive]
        report = {
            "margin": float(margin),
            "override_count_all": int(selected.sum()),
            "override_count_positive": int((selected & positive).sum()),
            "helpful": int((selected_gains > 0).sum()),
            "harmful": int((selected_gains < 0).sum()),
            "ties": int((selected_gains == 0).sum()),
            "net_character_gain": int(gains.sum()),
            "baseline_micro_cer": float(baseline_errors.sum() / refs.sum()),
            "final_micro_cer": float(final_errors.sum() / refs.sum()),
        }
        candidates.append(report)
        action_sets.append(actions)
    best_index = max(
        range(len(candidates)),
        key=lambda index: (
            int(candidates[index]["net_character_gain"]),
            -int(candidates[index]["override_count_all"]),
            float(candidates[index]["margin"]),
        ),
    )
    selected = dict(candidates[best_index])
    actions = action_sets[best_index]
    final_errors, _ = _positive_errors(rows, labels, actions)
    selected["group_bootstrap_net_gain_p05"] = _bootstrap_gain_p05(
        baseline_errors - final_errors, groups
    )
    return selected, candidates, actions


def _metrics(rows, labels, decisions, actions) -> dict[str, float]:
    errors = refs = negatives = correct_rejects = 0
    for row, accepted, action in zip(rows, decisions, actions):
        label = labels[row.id]
        if label is None:
            negatives += 1
            correct_rejects += int(not accepted)
            continue
        stat = cer_stats(str(label), row.texts[action] if accepted else "")
        errors += stat.errors
        refs += stat.ref_chars
    cer = errors / refs
    rr = correct_rejects / negatives
    return {
        "cer": float(cer),
        "rr": float(rr),
        "overall": float(((1.0 - cer) + rr) / 2.0),
        "errors": int(errors),
        "ref_chars": int(refs),
        "false_accepts": int(negatives - correct_rejects),
    }


def _threshold_candidates(scores: np.ndarray) -> list[float]:
    values = np.asarray(scores, dtype=np.float64)
    quantiles = (0.0, 0.25, 0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0)
    # A finite value above the observed maximum represents "flip none" while
    # keeping the published JSON RFC-compliant (no non-standard Infinity).
    candidates = {float(values.max() + 1.0), 0.0}
    candidates.update(float(np.quantile(values, q)) for q in quantiles)
    candidates.add(float(values.min() - 1e-9))
    return sorted(candidates)


def _bootstrap_delta_p05(rows, labels, groups, actions, baseline, selected) -> float:
    group_names, codes = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = len(group_names)
    positive = np.asarray([labels[row.id] is not None for row in rows], dtype=np.bool_)
    negative = ~positive
    refs = np.zeros(len(rows), dtype=np.int64)
    base_errors = np.zeros(len(rows), dtype=np.int64)
    selected_errors = np.zeros(len(rows), dtype=np.int64)
    for index, (row, action) in enumerate(zip(rows, actions)):
        if not positive[index]:
            continue
        label = str(labels[row.id])
        refs[index] = cer_stats(label, "").ref_chars
        base_errors[index] = cer_stats(label, row.texts[action] if baseline[index] else "").errors
        selected_errors[index] = cer_stats(label, row.texts[action] if selected[index] else "").errors
    base_cr = ((~np.asarray(baseline, dtype=np.bool_)) & negative).astype(np.int64)
    selected_cr = ((~np.asarray(selected, dtype=np.bool_)) & negative).astype(np.int64)
    grouped = {
        "ref": np.bincount(codes, weights=refs, minlength=n_groups),
        "base_error": np.bincount(codes, weights=base_errors, minlength=n_groups),
        "selected_error": np.bincount(codes, weights=selected_errors, minlength=n_groups),
        "negative": np.bincount(codes, weights=negative, minlength=n_groups),
        "base_cr": np.bincount(codes, weights=base_cr, minlength=n_groups),
        "selected_cr": np.bincount(codes, weights=selected_cr, minlength=n_groups),
    }
    rng = np.random.default_rng(SEED)
    deltas: list[float] = []
    while len(deltas) < BOOTSTRAP_COUNT:
        multiplicities = np.bincount(
            rng.integers(0, n_groups, size=n_groups), minlength=n_groups
        )
        refs_n = float(grouped["ref"] @ multiplicities)
        negatives_n = float(grouped["negative"] @ multiplicities)
        if refs_n <= 0 or negatives_n <= 0:
            continue
        base_overall = (
            1.0
            - float(grouped["base_error"] @ multiplicities) / refs_n
            + float(grouped["base_cr"] @ multiplicities) / negatives_n
        ) / 2.0
        selected_overall = (
            1.0
            - float(grouped["selected_error"] @ multiplicities) / refs_n
            + float(grouped["selected_cr"] @ multiplicities) / negatives_n
        ) / 2.0
        deltas.append(selected_overall - base_overall)
    return float(np.quantile(np.asarray(deltas), 0.05))


def _select_flip_thresholds(rows, labels, groups, actions, base_decisions, flip_scores):
    base = np.asarray(base_decisions, dtype=np.bool_)
    accepted_thresholds = _threshold_candidates(flip_scores[base])
    rejected_thresholds = _threshold_candidates(flip_scores[~base])
    baseline_metrics = _metrics(rows, labels, base, actions)
    candidates = []
    best = None
    best_decisions = None
    for accepted_threshold in accepted_thresholds:
        for rejected_threshold in rejected_thresholds:
            decisions = apply_utility_flips(
                base,
                flip_scores,
                accepted_threshold=accepted_threshold,
                rejected_threshold=rejected_threshold,
            )
            metrics = _metrics(rows, labels, decisions, actions)
            if metrics["rr"] < RAW_RR_FLOOR:
                continue
            report = {
                "accepted_threshold": accepted_threshold,
                "rejected_threshold": rejected_threshold,
                **metrics,
                "delta_overall": float(metrics["overall"] - baseline_metrics["overall"]),
                "accepted_to_rejected": int((base & ~decisions).sum()),
                "rejected_to_accepted": int(((~base) & decisions).sum()),
            }
            candidates.append(report)
            key = (
                float(report["overall"]),
                -int(report["accepted_to_rejected"] + report["rejected_to_accepted"]),
                float(accepted_threshold),
                float(rejected_threshold),
            )
            if best is None or key > best[0]:
                best = (key, report)
                best_decisions = decisions
    if best is None or best_decisions is None:
        raise ValueError("no R16 utility threshold pair satisfies the RR floor")
    selected = dict(best[1])
    selected["group_bootstrap_delta_overall_p05"] = _bootstrap_delta_p05(
        rows, labels, groups, actions, base, best_decisions
    )
    return baseline_metrics, selected, candidates, best_decisions


def run_oof(args) -> int:
    (
        all_rows,
        _lineage,
        _split,
        roles,
        groups,
        _records,
        _cache_manifest,
        train_rows,
        train_joined,
        train_labels,
        all_joined,
    ) = _load_train(args)
    all_group_values = [groups[row.id] for row in train_rows]
    all_folds = _folds(all_group_values)

    artifact = _load_selection(args.selection_input)
    frozen = _frozen_selection(artifact["selection"])
    if isinstance(frozen.threshold, str):
        raise ValueError("R16 requires a finite frozen gate threshold")
    gate, router, _text, fit_rows, _fit_joined = _fit(
        all_rows,
        all_joined,
        {**{row.id: None for row in all_rows}, **train_labels},
        roles,
        include_validation=False,
        router_action_order=R14_ROUTER_ACTIONS,
    )
    if [row.id for row in fit_rows] != [row.id for row in train_rows]:
        raise ValueError("R16 gate OOF order differs from train order")
    if router.to_public_dict() != artifact["selection"]["router"]:
        raise ValueError("R16 baseline router identity differs from frozen R14")
    text_oof = _oof_text_scores(train_rows, train_labels, all_group_values, all_folds)
    calibrated = _validation_calibrated_scores(gate, dict(gate.oof_scores))
    gate_oof = _selection_scores_from_calibrated(frozen, calibrated, text_oof)
    base_decisions = np.asarray(gate_oof >= float(frozen.threshold), dtype=np.bool_)

    if args.original_only and args.selection_original_only:
        raise ValueError("R16 training-surface options are mutually exclusive")
    training_surface = (
        "original_only"
        if args.original_only
        else (
            "augmented_train_original_selection"
            if args.selection_original_only
            else "augmented_all"
        )
    )
    if args.original_only:
        keep = np.asarray(["__aug_" not in row.id for row in train_rows], dtype=np.bool_)
        train_rows = [row for row, selected in zip(train_rows, keep) if selected]
        train_joined = [row for row, selected in zip(train_joined, keep) if selected]
        train_labels = {row.id: train_labels[row.id] for row in train_rows}
        gate_oof = gate_oof[keep]
        base_decisions = base_decisions[keep]
    group_values = [groups[row.id] for row in train_rows]
    folds = _folds(group_values)
    selection_mask = np.asarray(
        [
            not args.selection_original_only or "__aug_" not in row.id
            for row in train_rows
        ],
        dtype=np.bool_,
    )
    selection_index = np.flatnonzero(selection_mask)

    incumbents, action_values = _oof_action_values(
        train_rows, train_joined, train_labels, folds
    )
    selection_rows = [train_rows[index] for index in selection_index]
    selection_labels = {row.id: train_labels[row.id] for row in selection_rows}
    selection_groups = [group_values[index] for index in selection_index]
    action_selected, action_candidates, _selection_actions = _select_action_margin(
        selection_rows,
        selection_labels,
        selection_groups,
        [incumbents[index] for index in selection_index],
        action_values[selection_index],
    )
    action_margin = float(action_selected["margin"])
    final_actions = apply_action_value_router(
        incumbents, action_values, margin=action_margin
    )
    utility_matrix, utility_schema = build_utility_matrix(
        train_rows,
        train_joined,
        gate_oof,
        base_decisions,
        incumbents,
        final_actions,
        action_values,
        gate_threshold=float(frozen.threshold),
        action_margin=action_margin,
    )
    targets = utility_flip_targets(
        train_rows, train_labels, base_decisions, final_actions
    )
    flip_scores = np.full(len(train_rows), np.nan, dtype=np.float64)
    for fold, (train_index, test_index) in enumerate(folds):
        policy = fit_train_utility_flip_policy(
            utility_matrix[train_index],
            utility_schema,
            targets[train_index],
            base_decisions[train_index],
            [group_values[index] for index in train_index],
            seed=SEED + fold,
        )
        flip_scores[test_index] = predict_flip_utility(
            policy,
            utility_matrix[test_index],
            utility_schema,
            base_decisions[test_index],
        )
    if not np.isfinite(flip_scores).all():
        raise ValueError("R16 flip-policy OOF is incomplete")
    baseline_metrics, selected, threshold_candidates, _selection_decisions = _select_flip_thresholds(
        selection_rows,
        selection_labels,
        selection_groups,
        [final_actions[index] for index in selection_index],
        base_decisions[selection_index],
        flip_scores[selection_index],
    )
    final_decisions = apply_utility_flips(
        base_decisions,
        flip_scores,
        accepted_threshold=float(selected["accepted_threshold"]),
        rejected_threshold=float(selected["rejected_threshold"]),
    )
    final_policy = fit_train_utility_flip_policy(
        utility_matrix,
        utility_schema,
        targets,
        base_decisions,
        group_values,
        seed=SEED,
    )
    proceed = (
        int(action_selected["net_character_gain"]) > 0
        and float(action_selected["group_bootstrap_net_gain_p05"]) >= 0.0
        and float(selected["delta_overall"]) > 0.0
        and float(selected["group_bootstrap_delta_overall_p05"]) >= 0.0
        and float(selected["rr"]) >= RAW_RR_FLOOR
    )
    policy_payload = {
        "artifact_kind": _POLICY_KIND,
        "schema_version": "v1",
        "action_margin": action_margin,
        "accepted_threshold": float(selected["accepted_threshold"]),
        "rejected_threshold": float(selected["rejected_threshold"]),
        "gate_threshold": float(frozen.threshold),
        "utility_policy": final_policy,
    }
    policy_bytes = pickle.dumps(policy_payload, protocol=5)
    _write_new(args.policy_output, policy_bytes)
    payload = {
        "artifact_kind": _OOF_KIND,
        "schema_version": "v1",
        "decision": "PROCEED_TO_VALIDATION" if proceed else "REJECT",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "row_count": len(train_rows),
        "selection_row_count": len(selection_rows),
        "group_count": len(set(group_values)),
        "training_surface": training_surface,
        "raw_rr_floor": RAW_RR_FLOOR,
        "action_value": {
            "candidate_actions": list(ACTION_VALUE_CANDIDATES),
            "margin_grid": list(ACTION_MARGINS),
            "candidates": action_candidates,
            "selected": action_selected,
        },
        "utility_flip": {
            "baseline_metrics": baseline_metrics,
            "selected": selected,
            "candidate_count": len(threshold_candidates),
            "utility_model": final_policy.to_public_dict(),
        },
        "policy_sha256": _bytes_sha(policy_bytes),
        "provenance": {
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "lineage_sha256": _sha(args.lineage),
            "split_sha256": _sha(args.split_manifest),
            "train_labels_sha256": _sha(args.train_labels),
            "selection_sha256": _sha(args.selection_input),
            "whisper_confidence_sha256": [
                _sha(path) for path in (getattr(args, "whisper_confidence", ()) or ())
            ],
        },
    }
    _write_new(
        args.output,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    if args.predictions_output is not None:
        lines = [
            json.dumps(
                {
                    "id": row.id,
                    "group": groups[row.id],
                    "gate_score": float(gate_oof[index]),
                    "base_accepted": bool(base_decisions[index]),
                    "incumbent_action": incumbents[index],
                    "router_action": final_actions[index],
                    "flip_score": float(flip_scores[index]),
                    "accepted": bool(final_decisions[index]),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for index, row in enumerate(train_rows)
        ]
        _write_new(args.predictions_output, "".join(lines))
    print(
        json.dumps(
            {
                "decision": payload["decision"],
                "action_value": action_selected,
                "utility_flip": selected,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _bootstrap_rr_p05(decisions, labels, rows, groups) -> float:
    negative = np.asarray([labels[row.id] is None for row in rows], dtype=np.bool_)
    correct = ((~np.asarray(decisions, dtype=np.bool_)) & negative).astype(np.int64)
    names, codes = np.unique(np.asarray(groups), return_inverse=True)
    per_correct = np.bincount(codes, weights=correct, minlength=len(names))
    per_negative = np.bincount(codes, weights=negative, minlength=len(names))
    rng = np.random.default_rng(SEED)
    samples: list[float] = []
    while len(samples) < BOOTSTRAP_COUNT:
        mult = np.bincount(rng.integers(0, len(names), size=len(names)), minlength=len(names))
        n = float(per_negative @ mult)
        if n > 0:
            samples.append(float(per_correct @ mult) / n)
    return float(np.quantile(np.asarray(samples), 0.05))


def run_validate(args) -> int:
    oof = json.loads(args.oof_input.read_text(encoding="utf-8"))
    if oof.get("artifact_kind") != _OOF_KIND or oof.get("schema_version") != "v1":
        raise ValueError("R16 OOF artifact kind/schema is invalid")
    if oof.get("decision") != "PROCEED_TO_VALIDATION":
        raise ValueError("R16 OOF did not authorize validation")
    for key, path in (
        ("canonical_sha256", args.canonical_input_jsonl),
        ("lineage_sha256", args.lineage),
        ("split_sha256", args.split_manifest),
        ("train_labels_sha256", args.train_labels),
        ("selection_sha256", args.selection_input),
    ):
        if oof.get("provenance", {}).get(key) != _sha(path):
            raise ValueError(f"R16 OOF provenance mismatch for {key}")
    expected_confidence_sha = [
        _sha(path) for path in (getattr(args, "whisper_confidence", ()) or ())
    ]
    if oof.get("provenance", {}).get("whisper_confidence_sha256", []) != expected_confidence_sha:
        raise ValueError("R16 OOF provenance mismatch for Whisper confidence cache")
    policy_bytes = args.policy_input.read_bytes()
    if oof.get("policy_sha256") != _bytes_sha(policy_bytes):
        raise ValueError("R16 utility policy digest differs from OOF artifact")

    (
        all_rows,
        _lineage,
        _split,
        roles,
        groups,
        _records,
        _cache_manifest,
        train_rows,
        train_joined,
        train_labels,
        all_joined,
    ) = _load_train(args)
    artifact = _load_selection(args.selection_input)
    frozen = _frozen_selection(artifact["selection"])
    gate, router, text, _fit_rows, _ = _fit(
        all_rows,
        all_joined,
        {**{row.id: None for row in all_rows}, **train_labels},
        roles,
        include_validation=False,
        router_action_order=R14_ROUTER_ACTIONS,
    )
    if router.to_public_dict() != artifact["selection"]["router"]:
        raise ValueError("R16 validation router identity differs from frozen R14")
    # Unpickling an HGBR artifact before the baseline refit perturbs sklearn's
    # process-global serialization state and therefore its byte-level model
    # digest, even though predictions are unchanged.  Keep the exact R14
    # identity guard first, then deserialize the independently hashed policy.
    policy_payload = pickle.loads(policy_bytes)
    if (
        not isinstance(policy_payload, dict)
        or policy_payload.get("artifact_kind") != _POLICY_KIND
        or policy_payload.get("schema_version") != "v1"
    ):
        raise ValueError("R16 utility policy artifact is invalid")
    training_surface = str(oof.get("training_surface", "augmented_all"))
    if training_surface not in {
        "augmented_all",
        "original_only",
        "augmented_train_original_selection",
    }:
        raise ValueError("R16 OOF training surface is invalid")
    if training_surface == "original_only":
        train_rows = [row for row in train_rows if "__aug_" not in row.id]
        joined_by_train_id = {row.id: row for row in train_joined}
        train_joined = [joined_by_train_id[row.id] for row in train_rows]
        train_labels = {row.id: train_labels[row.id] for row in train_rows}
    train_incumbents = predict_router_actions(router, train_rows, train_joined)
    action_model = fit_train_action_value_router(
        train_rows,
        train_joined,
        train_labels,
        train_incumbents,
        seed=SEED,
    )

    joined_by_id = {item.id: item for item in all_joined}
    validation_rows = [row for row in all_rows if roles[row.id] == "validation"]
    validation_joined = [joined_by_id[row.id] for row in validation_rows]
    text_scores = predict_text_presence(text, validation_rows)
    gate_scores = _selection_scores(gate, frozen, validation_joined, text_scores)
    base_decisions = np.asarray(
        gate_scores >= float(policy_payload["gate_threshold"]), dtype=np.bool_
    )
    incumbents = predict_router_actions(router, validation_rows, validation_joined)
    action_values = predict_action_values(
        action_model, validation_rows, validation_joined, incumbents
    )
    final_actions = apply_action_value_router(
        incumbents, action_values, margin=float(policy_payload["action_margin"])
    )
    utility_matrix, utility_schema = build_utility_matrix(
        validation_rows,
        validation_joined,
        gate_scores,
        base_decisions,
        incumbents,
        final_actions,
        action_values,
        gate_threshold=float(policy_payload["gate_threshold"]),
        action_margin=float(policy_payload["action_margin"]),
    )
    flip_scores = predict_flip_utility(
        policy_payload["utility_policy"],
        utility_matrix,
        utility_schema,
        base_decisions,
    )
    final_decisions = apply_utility_flips(
        base_decisions,
        flip_scores,
        accepted_threshold=float(policy_payload["accepted_threshold"]),
        rejected_threshold=float(policy_payload["rejected_threshold"]),
    )

    # Models and every inference decision are frozen before validation labels
    # are loaded.  The labels below are used only for scoring/diagnostics.
    validation_labels = _load_labels(
        args.validation_labels,
        [row.id for row in validation_rows],
        "validation",
    )
    baseline_metrics = _metrics(
        validation_rows, validation_labels, base_decisions, incumbents
    )
    routed_metrics = _metrics(
        validation_rows, validation_labels, base_decisions, final_actions
    )
    final_metrics = _metrics(
        validation_rows, validation_labels, final_decisions, final_actions
    )
    expected = artifact["selection"]["validation_raw_metrics"]
    for key in ("cer", "rr", "overall"):
        if abs(float(baseline_metrics[key]) - float(expected[key])) > 1e-12:
            raise ValueError(f"R16 frozen baseline replay drift for {key}")
    rr_p05 = _bootstrap_rr_p05(
        final_decisions,
        validation_labels,
        validation_rows,
        [groups[row.id] for row in validation_rows],
    )
    adopted = (
        final_metrics["overall"] > CHAMPION_OVERALL
        and final_metrics["rr"] >= RAW_RR_FLOOR
        and rr_p05 >= BOOTSTRAP_RR_P05_FLOOR
    )
    target_reached = adopted and final_metrics["overall"] >= TARGET_OVERALL
    route_changed = np.asarray(
        [left != right for left, right in zip(incumbents, final_actions)], dtype=np.bool_
    )
    accepted_to_rejected = base_decisions & ~final_decisions
    rejected_to_accepted = (~base_decisions) & final_decisions
    payload = {
        "artifact_kind": "r16_overall_policy_validation",
        "schema_version": "v1",
        "decision": "TARGET_REACHED" if target_reached else ("ADOPT" if adopted else "REJECT"),
        "target_overall": TARGET_OVERALL,
        "champion_overall": CHAMPION_OVERALL,
        "baseline_metrics": baseline_metrics,
        "action_value_metrics": routed_metrics,
        "final_metrics": final_metrics,
        "delta_vs_champion": {
            key: float(final_metrics[key] - (CHAMPION_OVERALL if key == "overall" else baseline_metrics[key]))
            for key in ("cer", "rr", "overall")
        },
        "rr_p05": rr_p05,
        "floors": {"raw_rr": RAW_RR_FLOOR, "bootstrap_rr_p05": BOOTSTRAP_RR_P05_FLOOR},
        "diagnostics": {
            "route_changed_count": int(route_changed.sum()),
            "accepted_to_rejected_count": int(accepted_to_rejected.sum()),
            "rejected_to_accepted_count": int(rejected_to_accepted.sum()),
            "final_false_accept_count": int(final_metrics["false_accepts"]),
        },
        "action_value_model": action_model.to_public_dict(),
        "utility_model": policy_payload["utility_policy"].to_public_dict(),
        "frozen_thresholds": {
            "action_margin": float(policy_payload["action_margin"]),
            "accepted_threshold": float(policy_payload["accepted_threshold"]),
            "rejected_threshold": float(policy_payload["rejected_threshold"]),
            "gate_threshold": float(policy_payload["gate_threshold"]),
        },
        "provenance": {
            "oof_sha256": _sha(args.oof_input),
            "policy_sha256": _sha(args.policy_input),
            "selection_sha256": _sha(args.selection_input),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
        },
    }
    _write_new(
        args.output,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    if args.predictions_output is not None:
        lines = [
            json.dumps(
                {
                    "id": row.id,
                    "group": groups[row.id],
                    "gate_score": float(gate_scores[index]),
                    "base_accepted": bool(base_decisions[index]),
                    "accepted": bool(final_decisions[index]),
                    "incumbent_action": incumbents[index],
                    "router_action": final_actions[index],
                    "flip_score": float(flip_scores[index]),
                    "recognition_text": row.texts[final_actions[index]]
                    if final_decisions[index]
                    else "",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for index, row in enumerate(validation_rows)
        ]
        _write_new(args.predictions_output, "".join(lines))
    if args.bundle_output is not None and adopted:
        bundle = {
            "artifact_kind": "r16_decision_bundle",
            "schema_version": "v1",
            "selection": frozen,
            "gate": gate,
            "router": router,
            "text": text,
            "action_value_router": action_model,
            "action_margin": float(policy_payload["action_margin"]),
            "utility_flip_policy": policy_payload["utility_policy"],
            "accepted_threshold": float(policy_payload["accepted_threshold"]),
            "rejected_threshold": float(policy_payload["rejected_threshold"]),
            "gate_threshold": float(policy_payload["gate_threshold"]),
            "provenance": payload["provenance"],
        }
        _write_new(args.bundle_output, pickle.dumps(bundle, protocol=5))
    print(
        json.dumps(
            {
                "decision": payload["decision"],
                "final_metrics": final_metrics,
                "rr_p05": rr_p05,
                "diagnostics": payload["diagnostics"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("oof", "validate"):
        item = sub.add_parser(command)
        item.add_argument("--canonical-input-jsonl", type=Path, required=True)
        item.add_argument("--lineage", type=Path, required=True)
        item.add_argument("--split-manifest", type=Path, required=True)
        item.add_argument("--cache-root", type=Path, required=True)
        item.add_argument("--train-labels", type=Path, required=True)
        item.add_argument("--selection-input", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--predictions-output", type=Path, default=None)
        item.add_argument(
            "--whisper-confidence",
            type=Path,
            action="append",
            default=[],
            help="R18 teacher-forced confidence JSONL shard; repeat for every shard",
        )
    oof = sub.choices["oof"]
    oof.add_argument("--policy-output", type=Path, required=True)
    oof.add_argument(
        "--original-only",
        action="store_true",
        help="Fit residual action/utility layers on original train rows only; the frozen gate still uses all augmented train rows",
    )
    oof.add_argument(
        "--selection-original-only",
        action="store_true",
        help="Fit residual layers on all augmented train rows but select OOF margins and thresholds on original rows only",
    )
    validate = sub.choices["validate"]
    validate.add_argument("--validation-labels", type=Path, required=True)
    validate.add_argument("--oof-input", type=Path, required=True)
    validate.add_argument("--policy-input", type=Path, required=True)
    validate.add_argument("--bundle-output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_oof(args) if args.command == "oof" else run_validate(args)


if __name__ == "__main__":
    raise SystemExit(main())
