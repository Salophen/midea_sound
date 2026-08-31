"""Nested OOF joint reject/retain/candidate policy aligned to Overall."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import _metrics, _sha
from scripts.r93_joint_candidate_utility_oof import FEATURE_NAMES, MODEL_SOURCES
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


ACTIONS = ("reject", *MODEL_SOURCES)
CONFIGS = (
    {"min_samples_leaf": 8, "max_features": 0.7},
    {"min_samples_leaf": 16, "max_features": 0.7},
    {"min_samples_leaf": 24, "max_features": 1.0},
)
THRESHOLDS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0)


def _apply(
    indexes: list[int],
    scores: np.ndarray,
    threshold: float,
    baseline_actions: list[str],
    action_texts: list[dict[str, str]],
    targets: np.ndarray,
) -> tuple[list[str], list[str], np.ndarray]:
    actions, texts = [], []
    gains = np.zeros(len(indexes), dtype=np.float64)
    for offset, index in enumerate(indexes):
        action = baseline_actions[index]
        order = np.argsort(scores[offset], kind="mergesort")[::-1]
        for action_index in order:
            candidate_action = ACTIONS[int(action_index)]
            if candidate_action != "reject" and not normalize_text(action_texts[index][candidate_action]):
                continue
            if candidate_action == action:
                break
            if float(scores[offset, action_index]) > threshold:
                action = candidate_action
            break
        text = "" if action == "reject" else action_texts[index][action]
        actions.append(action)
        texts.append(text)
        gains[offset] = float(targets[index, ACTIONS.index(action)])
    return actions, texts, gains


def _action_report(
    rows: list[dict],
    labels: dict[str, str | None],
    indexes: list[int],
    actions: list[str],
    texts: list[str],
    gains: np.ndarray,
    groups: list[str],
) -> dict:
    accepted = [action != "reject" for action in actions]
    metrics = _metrics([rows[index] for index in indexes], labels, accepted, texts)
    changed = gains != 0
    return {
        **metrics,
        "equivalent_net_gain": float(gains.sum()),
        "group_bootstrap_equivalent_gain_p05": float(_bootstrap_gain_p05(gains, groups)),
        "changed_utility_rows": int(changed.sum()),
    }


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R96 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R96 artifacts are append-only")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    ids = [str(row["id"]) for row in rows]
    r89 = {str(row["id"]): row for row in _read_jsonl(args.r89_decisions)}
    utility_rows = _read_jsonl(args.utility_rows)
    utility: dict[str, dict[str, dict]] = {}
    for row in utility_rows:
        utility.setdefault(str(row["id"]), {})[str(row["source"])] = row
    if set(ids) != set(labels) or set(ids) != set(r89) or set(ids) != set(utility):
        raise ValueError("R96 inputs must exactly cover combined development IDs")
    if any(set(values) != set(MODEL_SOURCES) for values in utility.values()):
        raise ValueError("utility rows do not cover the expected candidate sources")

    negatives = sum(value is None for value in labels.values())
    ref_chars = sum(cer_stats(str(value), "").ref_chars for value in labels.values() if value is not None)
    false_accept_equivalent_chars = ref_chars / negatives
    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    groups = [str(row["group"]) for row in rows]
    feature_width = len(FEATURE_NAMES) + 1
    features = np.zeros((len(rows), len(ACTIONS), feature_width), dtype=np.float32)
    targets = np.zeros((len(rows), len(ACTIONS)), dtype=np.float64)
    eligible = np.ones((len(rows), len(ACTIONS)), dtype=np.bool_)
    action_texts: list[dict[str, str]] = []
    baseline_actions: list[str] = []
    for index, sample_id in enumerate(ids):
        retain_text = str(r89[sample_id].get("selected_text", ""))
        baseline_action = "retain" if bool(r89[sample_id]["accepted"]) and normalize_text(retain_text) else "reject"
        baseline_actions.append(baseline_action)
        texts = {"reject": "", **{source: str(utility[sample_id][source]["candidate_text"]) for source in MODEL_SOURCES}}
        action_texts.append(texts)
        retain_feature = np.asarray(utility[sample_id]["retain"]["features"], dtype=np.float32)
        features[index, 0] = np.concatenate([retain_feature, np.asarray([1.0], dtype=np.float32)])
        for source_index, source in enumerate(MODEL_SOURCES, start=1):
            features[index, source_index] = np.asarray([*utility[sample_id][source]["features"], 0.0], dtype=np.float32)
            eligible[index, source_index] = bool(normalize_text(texts[source]))
        reference = labels[sample_id]
        if reference is None:
            baseline_cost = false_accept_equivalent_chars if baseline_action != "reject" else 0.0
            targets[index, 0] = baseline_cost
            targets[index, 1:] = baseline_cost - false_accept_equivalent_chars
        else:
            baseline_text = "" if baseline_action == "reject" else texts[baseline_action]
            baseline_cost = cer_stats(str(reference), baseline_text).errors
            targets[index, 0] = baseline_cost - cer_stats(str(reference), "").errors
            for source_index, source in enumerate(MODEL_SOURCES, start=1):
                targets[index, source_index] = baseline_cost - cer_stats(str(reference), texts[source]).errors

    def fit_predict(train_indexes: list[int], predict_indexes: list[int], config: dict, seed: int) -> np.ndarray:
        mask = np.zeros_like(eligible, dtype=np.bool_)
        mask[train_indexes] = eligible[train_indexes]
        group_counts = Counter(groups[index] for index in train_indexes)
        weights = np.zeros_like(targets)
        for index in train_indexes:
            weights[index, eligible[index]] = 1.0 / (group_counts[groups[index]] * int(eligible[index].sum()))
        model = ExtraTreesRegressor(
            n_estimators=140,
            min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=float(config["max_features"]),
            random_state=seed,
            n_jobs=1,
        )
        model.fit(features[mask], targets[mask], sample_weight=weights[mask])
        score = model.predict(features[predict_indexes].reshape(-1, feature_width))
        return score.reshape(len(predict_indexes), len(ACTIONS))

    outer_actions = list(baseline_actions)
    outer_texts = ["" if action == "reject" else action_texts[index][action] for index, action in enumerate(baseline_actions)]
    outer_gains = np.zeros(len(rows), dtype=np.float64)
    fold_reports = []
    unique_folds = sorted(set(int(value) for value in folds))
    for outer_fold in unique_folds:
        outer_train = [index for index in range(len(rows)) if folds[index] != outer_fold]
        outer_held = [index for index in range(len(rows)) if folds[index] == outer_fold]
        candidates = []
        for config_index, config in enumerate(CONFIGS):
            inner_scores = np.full((len(rows), len(ACTIONS)), np.nan, dtype=np.float64)
            for inner_fold in (fold for fold in unique_folds if fold != outer_fold):
                train = [index for index in outer_train if folds[index] != inner_fold]
                held = [index for index in outer_train if folds[index] == inner_fold]
                inner_scores[held] = fit_predict(
                    train, held, config,
                    20261020 + outer_fold * 1000 + config_index * 100 + inner_fold,
                )
            for threshold in THRESHOLDS:
                actions, texts, gains = _apply(
                    outer_train, inner_scores[outer_train], threshold,
                    baseline_actions, action_texts, targets,
                )
                report = _action_report(
                    rows, labels, outer_train, actions, texts, gains,
                    [groups[index] for index in outer_train],
                )
                candidates.append({"config_index": config_index, "config": config, "threshold": threshold, **report})
        viable = [
            item for item in candidates
            if item["rr"] >= 0.94 and item["group_bootstrap_equivalent_gain_p05"] > 0
        ]
        if viable:
            selected = max(
                viable,
                key=lambda item: (
                    item["group_bootstrap_equivalent_gain_p05"], item["overall"],
                    item["equivalent_net_gain"], item["threshold"],
                ),
            )
            scores = fit_predict(
                outer_train, outer_held, CONFIGS[int(selected["config_index"])],
                20261120 + outer_fold,
            )
            actions, texts, gains = _apply(
                outer_held, scores, float(selected["threshold"]),
                baseline_actions, action_texts, targets,
            )
        else:
            selected = None
            actions = [baseline_actions[index] for index in outer_held]
            texts = ["" if action == "reject" else action_texts[index][action] for index, action in zip(outer_held, actions)]
            gains = np.zeros(len(outer_held), dtype=np.float64)
        for offset, index in enumerate(outer_held):
            outer_actions[index] = actions[offset]
            outer_texts[index] = texts[offset]
            outer_gains[index] = gains[offset]
        fold_reports.append({
            "outer_fold": outer_fold,
            "inner_selected": selected,
            "outer_realized": _action_report(
                rows, labels, outer_held, actions, texts, gains,
                [groups[index] for index in outer_held],
            ),
        })

    baseline_texts = ["" if action == "reject" else action_texts[index][action] for index, action in enumerate(baseline_actions)]
    baseline = _metrics(rows, labels, [action != "reject" for action in baseline_actions], baseline_texts)
    final = _metrics(rows, labels, [action != "reject" for action in outer_actions], outer_texts)
    report = {
        **final,
        "equivalent_net_gain": float(outer_gains.sum()),
        "group_bootstrap_equivalent_gain_p05": float(_bootstrap_gain_p05(outer_gains, groups)),
        "action_changes": int(sum(left != right for left, right in zip(baseline_actions, outer_actions))),
        "rescued": int(sum(left == "reject" and right != "reject" for left, right in zip(baseline_actions, outer_actions))),
        "newly_rejected": int(sum(left != "reject" and right == "reject" for left, right in zip(baseline_actions, outer_actions))),
    }
    payload = {
        "artifact_kind": "r96_nested_overall_action_oof", "schema_version": "v1",
        "decision": "PROCEED" if report["overall"] > baseline["overall"] and report["rr"] >= 0.94 and report["group_bootstrap_equivalent_gain_p05"] > 0 else "REJECT",
        "objective": {"false_accept_equivalent_chars": false_accept_equivalent_chars, "rr_floor": 0.94},
        "protocol": "selector-nested five outer folds over R93 cross-fitted candidate utility rows",
        "baseline": baseline, "report": report, "fold_reports": fold_reports,
        "actions": ACTIONS, "configs": CONFIGS, "thresholds": THRESHOLDS,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "r89_sha256": _sha(args.r89_decisions), "utility_rows_sha256": _sha(args.utility_rows),
        },
    }
    decisions = [
        {
            "id": sample_id, "fold": int(folds[index]), "group": groups[index],
            "positive": labels[sample_id] is not None,
            "baseline_action": baseline_actions[index], "selected_action": outer_actions[index],
            "accepted": outer_actions[index] != "reject", "recognition_text": outer_texts[index],
            "equivalent_gain": float(outer_gains[index]),
        }
        for index, sample_id in enumerate(ids)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "report": report, "fold_reports": fold_reports}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--r89-decisions", type=Path, required=True)
    parser.add_argument("--utility-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
