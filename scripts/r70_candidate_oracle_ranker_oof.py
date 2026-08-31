"""Strict group-OOF candidate regret/oracle classifier over the R68 acceptance set."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.r52_prototype_candidate_ranker_oof as r52
from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


RAW_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "firered")
PROTOTYPE_BASES = ("r3", "sensevoice", "whisper", "qwen_hot")
PROTOTYPE_SOURCES = tuple(f"prototype_{source}" for source in PROTOTYPE_BASES)
SOURCES = (*RAW_SOURCES, *PROTOTYPE_SOURCES)
CONFIGS = (
    {"kind": "extra_regret", "min_samples_leaf": 3, "max_features": 0.8},
    {"kind": "hist_regret", "min_samples_leaf": 12, "max_leaf_nodes": 31},
    {"kind": "extra_oracle", "min_samples_leaf": 3, "max_features": 0.8},
    {"kind": "hist_oracle", "min_samples_leaf": 12, "max_leaf_nodes": 31},
)
MARGINS = (0.0, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50)


def _model(config: dict, seed: int):
    kind = str(config["kind"])
    if kind == "extra_regret":
        return ExtraTreesRegressor(
            n_estimators=240, min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=float(config["max_features"]), random_state=seed, n_jobs=1,
        )
    if kind == "extra_oracle":
        return ExtraTreesClassifier(
            n_estimators=240, min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=float(config["max_features"]), class_weight="balanced",
            random_state=seed, n_jobs=1,
        )
    if kind == "hist_regret":
        return HistGradientBoostingRegressor(
            max_iter=220, min_samples_leaf=int(config["min_samples_leaf"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]), learning_rate=0.05,
            l2_regularization=1.0, random_state=seed,
        )
    return HistGradientBoostingClassifier(
        max_iter=220, min_samples_leaf=int(config["min_samples_leaf"]),
        max_leaf_nodes=int(config["max_leaf_nodes"]), learning_rate=0.05,
        l2_regularization=1.0, class_weight="balanced", random_state=seed,
    )


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R70 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R70 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    hot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_hot)}
    nohot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_nohot)}
    firered = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.firered)}
    current = {str(item["id"]): item for item in _read_jsonl(args.current_decisions)}
    r65 = {str(item["id"]): item for item in _read_jsonl(args.r65_decisions)}
    r66 = {str(item["id"]): item for item in _read_jsonl(args.r66_decisions)}
    r67 = {str(item["id"]): item for item in _read_jsonl(args.r67_decisions)}
    ids = {str(row["id"]) for row in rows}
    if any(ids != set(values) for values in (labels, hot, nohot, firered, current, r65, r66, r67)):
        raise ValueError("R70 inputs must exactly cover combined development IDs")
    raw = {}
    audio = {}
    feature_current_sources = []
    current_sources = []
    accepted = []
    groups = []
    folds = []
    for row in rows:
        sample_id = str(row["id"])
        item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        texts.update(qwen_hot=hot[sample_id], qwen_nohot=nohot[sample_id], firered=firered[sample_id])
        raw[sample_id] = texts
        audio[sample_id] = dict(item.get("audio_features", {}))
        feature_current_sources.append("qwen_hot" if bool(row["qwen_selected"]) else str(row["baseline_action"]))
        if bool(r66[sample_id]["rescued"]):
            source = str(r67[sample_id]["ranker_best_source"])
        elif bool(r65[sample_id]["firered_selected"]):
            source = "firered"
        else:
            source = str(r65[sample_id]["base_source"])
        current_sources.append(source)
        accepted.append(bool(current[sample_id]["accepted"]))
        groups.append(str(row["group"]))
        folds.append(int(row["fold"]))
    r52.SOURCES = SOURCES
    r52.PROTOTYPE_SOURCES = PROTOTYPE_SOURCES
    predictions = [np.full((len(rows), len(SOURCES)), np.nan, dtype=np.float64) for _ in CONFIGS]
    held_texts = [None] * len(rows)
    fold_reports = []
    for held_fold in range(5):
        train_indexes = [
            index for index, row in enumerate(rows)
            if folds[index] != held_fold and labels[str(row["id"])] is not None
        ]
        held_indexes = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [
            (normalize_text(str(labels[str(rows[index]["id"])])), groups[index])
            for index in train_indexes
        ]
        matrices = []
        target_errors = None
        for split_name, indexes in (("train", train_indexes), ("held", held_indexes)):
            features = []
            errors = []
            for index in indexes:
                sample_id = str(rows[index]["id"])
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                texts = dict(raw[sample_id])
                for source in PROTOTYPE_BASES:
                    texts[f"prototype_{source}"] = r52._nearest(texts[source], prototypes)
                if split_name == "held":
                    held_texts[index] = texts
                shared = (
                    float(rows[index]["baseline_accepted"]),
                    float(rows[index]["qwen_score"] - rows[index]["qwen_threshold"]),
                    float(rows[index]["qwen_normalized_length"]),
                )
                features.extend(
                    r52._candidate_features(
                        texts, source, feature_current_sources[index], prototypes, audio[sample_id], shared,
                    )
                    for source in SOURCES
                )
                label = labels[sample_id]
                errors.append([
                    0.0 if label is None else min(30.0, float(cer_stats(str(label), texts[source]).errors))
                    for source in SOURCES
                ])
            matrices.append(np.asarray(features, dtype=np.float32))
            if split_name == "train":
                target_errors = np.asarray(errors, dtype=np.float32)
        train_matrix, held_matrix = matrices
        regrets = target_errors - target_errors.min(axis=1, keepdims=True)
        oracle_targets = (regrets == 0.0).astype(np.int8)
        counts = Counter(groups[index] for index in train_indexes)
        row_weights = np.asarray([1.0 / counts[groups[index]] for index in train_indexes], dtype=np.float32)
        weights = np.repeat(row_weights, len(SOURCES))
        for config_index, config in enumerate(CONFIGS):
            model = _model(config, 20260910 + 100 * config_index + held_fold)
            if str(config["kind"]).endswith("oracle"):
                model.fit(train_matrix, oracle_targets.reshape(-1), sample_weight=weights)
                positive_index = list(model.classes_).index(1)
                scores = -model.predict_proba(held_matrix)[:, positive_index]
            else:
                model.fit(train_matrix, regrets.reshape(-1), sample_weight=weights)
                scores = model.predict(held_matrix)
            predictions[config_index][held_indexes] = scores.reshape(len(held_indexes), len(SOURCES))
        fold_reports.append({
            "fold": held_fold, "train_rows": len(train_indexes), "held_rows": len(held_indexes),
            "feature_columns": train_matrix.shape[1], "train_matrix_mb": float(train_matrix.nbytes / 1_000_000),
        })
    if any(item is None for item in held_texts) or any(not np.isfinite(scores).all() for scores in predictions):
        raise ValueError("R70 OOF predictions or prototype texts incomplete")
    final_texts = [item for item in held_texts if item is not None]
    base_texts = [str(current[str(row["id"])]["text"]) for row in rows]
    baseline = _metrics(rows, labels, accepted, base_texts)
    strategies = []
    cache = {}
    for config_index, (config, scores) in enumerate(zip(CONFIGS, predictions)):
        candidates = []
        for margin in MARGINS:
            chosen_sources = []
            chosen_texts = []
            for index, row in enumerate(rows):
                if not accepted[index]:
                    chosen_sources.append(current_sources[index])
                    chosen_texts.append("")
                    continue
                best_index = int(np.argmin(scores[index]))
                current_index = SOURCES.index(current_sources[index])
                source = SOURCES[best_index] if scores[index, current_index] - scores[index, best_index] > margin else current_sources[index]
                chosen_sources.append(source)
                chosen_texts.append(final_texts[index][source])
            metric = _metrics(rows, labels, accepted, chosen_texts)
            gains = np.asarray([
                0 if labels[str(row["id"])] is None else cer_stats(str(labels[str(row["id"])]), base_texts[index]).errors - cer_stats(str(labels[str(row["id"])]), chosen_texts[index]).errors
                for index, row in enumerate(rows)
            ])
            changed = np.asarray([chosen_sources[index] != current_sources[index] for index in range(len(rows))]) & np.asarray(accepted)
            positive = np.asarray([labels[str(row["id"])] is not None for row in rows])
            changed_gains = gains[changed & positive]
            report = {
                **metric, "margin": margin, "net_character_gain_vs_r68": int(gains.sum()),
                "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains, groups)),
                "changed": int(changed.sum()), "helpful": int((changed_gains > 0).sum()),
                "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum()),
            }
            candidates.append(report)
            cache[(config_index, margin)] = (chosen_sources, chosen_texts, gains)
        selected = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["changed"]))
        strategies.append({"config_index": config_index, "config": config, "selected": selected, "candidates": candidates})
    best = max(strategies, key=lambda item: (item["selected"]["overall"], item["selected"]["group_bootstrap_net_gain_p05"]))
    report = best["selected"]
    chosen_sources, chosen_texts, gains = cache[(int(best["config_index"]), float(report["margin"]))]
    decisions = []
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        decisions.append({
            "id": sample_id, "fold": folds[index], "group": groups[index],
            "positive": labels[sample_id] is not None, "accepted": bool(accepted[index]),
            "current_source": current_sources[index], "selected_source": chosen_sources[index],
            "current_text": base_texts[index], "selected_text": chosen_texts[index],
            "gain": None if labels[sample_id] is None else int(gains[index]),
        })
    payload = {
        "artifact_kind": "r70_candidate_oracle_ranker_oof", "schema_version": "v1",
        "decision": "PROCEED" if report["overall"] > baseline["overall"] and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "baseline": baseline, "best_strategy": best, "strategies": strategies,
        "sources": SOURCES, "fold_reports": fold_reports,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "current_decisions_sha256": _sha(args.current_decisions), "firered_sha256": _sha(args.firered),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decisions), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "best": report, "config": best["config"], "max_train_matrix_mb": max(item["train_matrix_mb"] for item in fold_reports)}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True)
    parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--firered", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--current-decisions", type=Path, required=True)
    parser.add_argument("--r65-decisions", type=Path, required=True)
    parser.add_argument("--r66-decisions", type=Path, required=True)
    parser.add_argument("--r67-decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
