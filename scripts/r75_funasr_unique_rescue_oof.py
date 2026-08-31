"""Strict group-OOF FunASR specialist gate over the frozen R68 decisions."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.r65_firered_unique_rescue_oof as r65
from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


EXISTING_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25", "fire_red", "whisper_corrected")
CONFIGS = (
    {"kind": "extra", "min_samples_leaf": 2, "max_features": 0.8},
    {"kind": "extra", "min_samples_leaf": 4, "max_features": 1.0},
    {"kind": "extra", "min_samples_leaf": 8, "max_features": 0.8},
    {"kind": "hist", "min_samples_leaf": 12, "max_leaf_nodes": 15},
    {"kind": "extra_reg", "min_samples_leaf": 2, "max_features": 0.8},
    {"kind": "extra_reg", "min_samples_leaf": 5, "max_features": 1.0},
    {"kind": "hist_reg", "min_samples_leaf": 12, "max_leaf_nodes": 15},
)
THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 1.0, 1.5, 2.0, 3.0)


def _model(config: dict, seed: int):
    if config["kind"] == "extra_reg":
        return ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=float(config["max_features"]), random_state=seed, n_jobs=1,
        )
    if config["kind"] == "hist_reg":
        return HistGradientBoostingRegressor(
            max_iter=220, min_samples_leaf=int(config["min_samples_leaf"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]), learning_rate=0.05,
            l2_regularization=1.0, random_state=seed,
        )
    if config["kind"] == "hist":
        return HistGradientBoostingClassifier(
            max_iter=220, min_samples_leaf=int(config["min_samples_leaf"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]), learning_rate=0.05,
            l2_regularization=1.0, class_weight="balanced", random_state=seed,
        )
    return ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=int(config["min_samples_leaf"]),
        max_features=float(config["max_features"]), class_weight="balanced",
        random_state=seed, n_jobs=1,
    )


def _report(rows, labels, base, funasr, probabilities, threshold):
    accepted = []
    texts = []
    selected = []
    gains = []
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        accept = bool(base[sample_id]["accepted"])
        use_funasr = bool(accept and probabilities[index] >= threshold)
        old_text = str(base[sample_id]["text"])
        text = funasr[sample_id] if use_funasr else old_text
        if not accept:
            text = ""
        accepted.append(accept)
        texts.append(text)
        selected.append(use_funasr)
        label = labels[sample_id]
        gains.append(0 if label is None else cer_stats(str(label), old_text).errors - cer_stats(str(label), text).errors)
    gains_array = np.asarray(gains)
    selected_array = np.asarray(selected, dtype=np.bool_)
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows])
    changed_gains = gains_array[selected_array & positive]
    return {
        **_metrics(rows, labels, accepted, texts), "threshold": threshold,
        "net_character_gain_vs_r68": int(gains_array.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains_array, [str(row["group"]) for row in rows])),
        "funasr_selected": int(selected_array.sum()), "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum()),
    }, texts, selected, gains


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R75 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R75 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    base = {str(item["id"]): item for item in _read_jsonl(args.base_decisions)}
    decoded = {
        name: {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(path)}
        for name, path in (
            ("qwen_hot", args.qwen_hot), ("qwen_nohot", args.qwen_nohot),
            ("qwen_cap25", args.qwen_cap25), ("fire_red", args.firered),
            ("whisper_corrected", args.whisper_corrected), ("funasr", args.funasr),
        )
    }
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(base) or any(ids != set(values) for values in decoded.values()):
        raise ValueError("R75 inputs must exactly cover combined development IDs")
    texts_by_id = {}
    audio_by_id = {}
    groups = []
    folds = []
    for row in rows:
        sample_id = str(row["id"])
        item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        texts.update({name: values[sample_id] for name, values in decoded.items()})
        texts_by_id[sample_id] = texts
        audio_by_id[sample_id] = dict(item.get("audio_features", {}))
        groups.append(str(row["group"]))
        folds.append(int(row["fold"]))
    r65.RAW_SOURCES = EXISTING_SOURCES
    predictions = [np.full(len(rows), np.nan, dtype=np.float64) for _ in CONFIGS]
    target_counts = []
    feature_columns = None
    for held_fold in range(5):
        train_indexes = [index for index, row in enumerate(rows) if folds[index] != held_fold and labels[str(row["id"])] is not None]
        held_indexes = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [(normalize_text(str(labels[str(rows[index]["id"])])), groups[index]) for index in train_indexes]
        matrices = []
        for indexes in (train_indexes, held_indexes):
            values = []
            for index in indexes:
                sample_id = str(rows[index]["id"])
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                # r65's candidate slot is named "firered"; here it aliases FunASR.
                feature_texts = dict(texts_by_id[sample_id])
                feature_texts["firered"] = feature_texts["funasr"]
                values.append(r65._features(feature_texts, prototypes, audio_by_id[sample_id], rows[index]))
            matrices.append(np.asarray(values, dtype=np.float32))
        train_features, held_features = matrices
        feature_columns = train_features.shape[1]
        targets = []
        target_gains = []
        signed_gains = []
        for index in train_indexes:
            sample_id = str(rows[index]["id"])
            ref = str(labels[sample_id])
            old = (
                cer_stats(ref, str(base[sample_id]["text"])).errors
                if args.target_mode == "base_current"
                else min(cer_stats(ref, texts_by_id[sample_id][source]).errors for source in EXISTING_SOURCES)
            )
            new = cer_stats(ref, texts_by_id[sample_id]["funasr"]).errors
            gain = old - new
            targets.append(int(gain > 0))
            target_gains.append(max(0, gain))
            signed_gains.append(float(max(-30, min(30, gain))))
        targets_array = np.asarray(targets, dtype=np.int8)
        counts = Counter(groups[index] for index in train_indexes)
        weights = np.asarray([
            (1.0 + target_gains[position]) / counts[groups[index]]
            for position, index in enumerate(train_indexes)
        ], dtype=np.float32)
        regression_weights = np.asarray([
            1.0 / counts[groups[index]] for index in train_indexes
        ], dtype=np.float32)
        target_counts.append({"fold": held_fold, "positive_targets": int(targets_array.sum()), "train_rows": len(train_indexes), "held_rows": len(held_indexes)})
        for config_index, config in enumerate(CONFIGS):
            model = _model(config, 20260912 + config_index * 100 + held_fold)
            if str(config["kind"]).endswith("_reg"):
                model.fit(train_features, np.asarray(signed_gains, dtype=np.float32), sample_weight=regression_weights)
                predictions[config_index][held_indexes] = model.predict(held_features)
            else:
                model.fit(train_features, targets_array, sample_weight=weights)
                positive_index = list(model.classes_).index(1)
                predictions[config_index][held_indexes] = model.predict_proba(held_features)[:, positive_index]
    if any(not np.isfinite(values).all() for values in predictions):
        raise ValueError("R75 OOF predictions incomplete")
    strategies = []
    cache = {}
    for config_index, (config, probabilities) in enumerate(zip(CONFIGS, predictions)):
        candidates = []
        for threshold in THRESHOLDS:
            report, texts, selected, gains = _report(rows, labels, base, decoded["funasr"], probabilities, threshold)
            candidates.append(report)
            cache[(config_index, threshold)] = (texts, selected, gains, probabilities)
        chosen = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["funasr_selected"]))
        strategies.append({"config_index": config_index, "config": config, "selected": chosen, "candidates": candidates})
    best = max(strategies, key=lambda item: (item["selected"]["overall"], item["selected"]["group_bootstrap_net_gain_p05"]))
    report = best["selected"]
    texts, selected, gains, probabilities = cache[(int(best["config_index"]), float(report["threshold"]))]
    decisions = []
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        decisions.append({
            "id": sample_id, "fold": folds[index], "group": groups[index],
            "positive": labels[sample_id] is not None, "accepted": bool(base[sample_id]["accepted"]),
            "probability": float(probabilities[index]), "threshold": float(report["threshold"]),
            "scores_by_config": [float(values[index]) for values in predictions],
            "funasr_selected": bool(selected[index]), "base_text": base[sample_id]["text"],
            "selected_text": texts[index], "gain": None if labels[sample_id] is None else int(gains[index]),
        })
    payload = {
        "artifact_kind": "r79_funasr_stacking_capacity_oof" if args.target_mode == "base_current" else "r75_funasr_unique_rescue_oof", "schema_version": "v1",
        "decision": (
            "STACKING_CAPACITY_NOT_NESTED"
            if args.target_mode == "base_current"
            else "PROCEED" if report["overall"] > 0.8317500354655107 and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT"
        ),
        "base_overall": 0.8317500354655107,
        "target_definition": "funasr_error < r68_oof_current_error" if args.target_mode == "base_current" else "funasr_error < eleven_existing_candidate_oracle_error",
        "best_strategy": best, "strategies": strategies, "target_counts": target_counts,
        "feature_columns": feature_columns,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "base_decisions_sha256": _sha(args.base_decisions), "funasr_sha256": _sha(args.funasr),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decisions), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "best": report, "config": best["config"], "feature_columns": feature_columns}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True)
    parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--qwen-cap25", type=Path, required=True)
    parser.add_argument("--firered", type=Path, required=True)
    parser.add_argument("--whisper-corrected", type=Path, required=True)
    parser.add_argument("--funasr", type=Path, required=True)
    parser.add_argument("--base-decisions", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    parser.add_argument("--target-mode", choices=("existing_oracle", "base_current"), default="existing_oracle")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
