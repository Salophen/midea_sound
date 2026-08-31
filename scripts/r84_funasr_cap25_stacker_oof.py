"""Group-OOF stacker deciding when Nano cap25 should replace the R83 text."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.r65_firered_unique_rescue_oof as r65
from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from scripts.r75_funasr_unique_rescue_oof import CONFIGS, _model
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


EXISTING_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25", "fire_red", "whisper_corrected", "funasr_hot50")
CLASSIFIER_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
REGRESSOR_THRESHOLDS = (-0.25, -0.10, 0.0, 0.10, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0)


def _extra_features(texts: dict[str, str], base_row: dict) -> list[float]:
    candidate = normalize_text(texts["funasr_cap25"])
    hot50 = normalize_text(texts["funasr_hot50"])
    base_text = normalize_text(str(base_row["selected_text"]))
    values = [normalize_text(texts[source]) for source in EXISTING_SOURCES]
    return [
        r65._similarity(candidate, hot50),
        r65._similarity(candidate, base_text),
        r65._similarity(hot50, base_text),
        float(candidate == hot50), float(candidate == base_text), float(hot50 == base_text),
        float(len(candidate) - len(hot50)), float(len(candidate) - len(base_text)),
        float(sum(candidate == value for value in values)),
        float(base_row["classifier_score"]), float(base_row["regressor_score"]),
        float(base_row["funasr_selected"]),
    ]


def _report(rows, labels, base, cap25, scores, threshold):
    accepted, texts, selected, gains = [], [], [], []
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        accept = bool(base[sample_id]["accepted"])
        use_cap25 = bool(accept and scores[index] >= threshold)
        old_text = str(base[sample_id]["selected_text"])
        text = cap25[sample_id] if use_cap25 else old_text
        if not accept:
            text = ""
        accepted.append(accept)
        texts.append(text)
        selected.append(use_cap25)
        gains.append(0 if labels[sample_id] is None else cer_stats(str(labels[sample_id]), old_text).errors - cer_stats(str(labels[sample_id]), text).errors)
    gains_array = np.asarray(gains, dtype=np.int32)
    selected_array = np.asarray(selected, dtype=np.bool_)
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows], dtype=np.bool_)
    changed = gains_array[selected_array & positive]
    return {
        **_metrics(rows, labels, accepted, texts), "threshold": threshold,
        "net_character_gain_vs_r83": int(gains_array.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains_array, [str(row["group"]) for row in rows])),
        "cap25_selected": int(selected_array.sum()), "helpful": int((changed > 0).sum()),
        "harmful": int((changed < 0).sum()), "ties": int((changed == 0).sum()),
    }, texts, selected, gains


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R84 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R84 never overwrites artifacts")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    canonical = {str(row["id"]): row for row in _read_jsonl(args.canonical_input_jsonl)}
    base = {str(row["id"]): row for row in _read_jsonl(args.base_decisions)}
    decoded = {
        name: {str(row["id"]): str(row.get("text", "")) for row in _read_jsonl(path)}
        for name, path in (
            ("qwen_hot", args.qwen_hot), ("qwen_nohot", args.qwen_nohot),
            ("qwen_cap25", args.qwen_cap25), ("fire_red", args.firered),
            ("whisper_corrected", args.whisper_corrected), ("funasr_hot50", args.funasr_hot50),
            ("funasr_cap25", args.funasr_cap25),
        )
    }
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(base) or any(ids != set(values) for values in decoded.values()):
        raise ValueError("R84 inputs must exactly cover combined development IDs")

    texts_by_id, audio_by_id = {}, {}
    folds, groups = [], []
    for row in rows:
        sample_id = str(row["id"])
        item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        texts.update({name: values[sample_id] for name, values in decoded.items()})
        texts_by_id[sample_id] = texts
        audio_by_id[sample_id] = dict(item.get("audio_features", {}))
        folds.append(int(row["fold"]))
        groups.append(str(row["group"]))

    r65.RAW_SOURCES = EXISTING_SOURCES
    predictions = [np.full(len(rows), np.nan, dtype=np.float64) for _ in CONFIGS]
    target_counts = []
    oracle_gain = 0
    oracle_improved = 0
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        if labels[sample_id] is None or not bool(base[sample_id]["accepted"]):
            continue
        ref = str(labels[sample_id])
        old = cer_stats(ref, str(base[sample_id]["selected_text"])).errors
        new = cer_stats(ref, decoded["funasr_cap25"][sample_id]).errors
        if new < old:
            oracle_gain += old - new
            oracle_improved += 1

    feature_columns = None
    for held_fold in range(5):
        train_indexes = [index for index in range(len(rows)) if folds[index] != held_fold and labels[str(rows[index]["id"])] is not None]
        held_indexes = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [(normalize_text(str(labels[str(rows[index]["id"])])), groups[index]) for index in train_indexes]
        matrices = []
        for indexes in (train_indexes, held_indexes):
            values = []
            for index in indexes:
                sample_id = str(rows[index]["id"])
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                cap_feature_texts = dict(texts_by_id[sample_id])
                cap_feature_texts["firered"] = cap_feature_texts["funasr_cap25"]
                cap_features = r65._features(cap_feature_texts, prototypes, audio_by_id[sample_id], rows[index])
                if args.feature_mode == "paired":
                    base_feature_texts = dict(texts_by_id[sample_id])
                    base_feature_texts["firered"] = str(base[sample_id]["selected_text"])
                    base_features = r65._features(base_feature_texts, prototypes, audio_by_id[sample_id], rows[index])
                    pair_features = [left - right for left, right in zip(cap_features, base_features)]
                    cap_features = [*cap_features, *base_features, *pair_features]
                values.append(cap_features + _extra_features(texts_by_id[sample_id], base[sample_id]))
            matrices.append(np.asarray(values, dtype=np.float32))
        train_features, held_features = matrices
        feature_columns = int(train_features.shape[1])
        targets, signed_gains, positive_gains = [], [], []
        for index in train_indexes:
            sample_id = str(rows[index]["id"])
            ref = str(labels[sample_id])
            old = cer_stats(ref, str(base[sample_id]["selected_text"])).errors
            new = cer_stats(ref, decoded["funasr_cap25"][sample_id]).errors
            gain = old - new
            targets.append(int(gain > 0))
            signed_gains.append(float(max(-30, min(30, gain))))
            positive_gains.append(max(0, gain))
        targets_array = np.asarray(targets, dtype=np.int8)
        counts = Counter(groups[index] for index in train_indexes)
        if args.weight_mode == "magnitude":
            classifier_weights = np.asarray([(1.0 + abs(signed_gains[position])) / counts[groups[index]] for position, index in enumerate(train_indexes)], dtype=np.float32)
            regression_weights = np.asarray([(1.0 + abs(signed_gains[position])) / counts[groups[index]] for position, index in enumerate(train_indexes)], dtype=np.float32)
        else:
            classifier_weights = np.asarray([(1.0 + positive_gains[position]) / counts[groups[index]] for position, index in enumerate(train_indexes)], dtype=np.float32)
            regression_weights = np.asarray([1.0 / counts[groups[index]] for index in train_indexes], dtype=np.float32)
        target_counts.append({"fold": held_fold, "positive_targets": int(targets_array.sum()), "train_rows": len(train_indexes), "held_rows": len(held_indexes)})
        for config_index, config in enumerate(CONFIGS):
            model = _model(config, 20260914 + config_index * 100 + held_fold)
            if str(config["kind"]).endswith("_reg"):
                model.fit(train_features, np.asarray(signed_gains, dtype=np.float32), sample_weight=regression_weights)
                predictions[config_index][held_indexes] = model.predict(held_features)
            else:
                model.fit(train_features, targets_array, sample_weight=classifier_weights)
                positive_index = list(model.classes_).index(1)
                predictions[config_index][held_indexes] = model.predict_proba(held_features)[:, positive_index]
    if any(not np.isfinite(values).all() for values in predictions):
        raise ValueError("R84 OOF predictions incomplete")

    strategies, cache = [], {}
    for config_index, (config, scores) in enumerate(zip(CONFIGS, predictions)):
        thresholds = REGRESSOR_THRESHOLDS if str(config["kind"]).endswith("_reg") else CLASSIFIER_THRESHOLDS
        candidates = []
        for threshold in thresholds:
            report, texts, selected, gains = _report(rows, labels, base, decoded["funasr_cap25"], scores, threshold)
            candidates.append(report)
            cache[(config_index, threshold)] = (texts, selected, gains, scores)
        chosen = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["cap25_selected"]))
        strategies.append({"config_index": config_index, "config": config, "selected": chosen, "candidates": candidates})
    best = max(strategies, key=lambda item: (item["selected"]["overall"], item["selected"]["group_bootstrap_net_gain_p05"]))
    report = best["selected"]
    texts, selected, gains, scores = cache[(int(best["config_index"]), float(report["threshold"]))]
    decisions = []
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        decisions.append({
            "id": sample_id, "fold": folds[index], "group": groups[index],
            "positive": labels[sample_id] is not None, "accepted": bool(base[sample_id]["accepted"]),
            "scores_by_config": [float(values[index]) for values in predictions],
            "score": float(scores[index]), "threshold": float(report["threshold"]),
            "cap25_selected": bool(selected[index]), "base_text": base[sample_id]["selected_text"],
            "selected_text": texts[index], "gain": None if labels[sample_id] is None else int(gains[index]),
        })
    payload = {
        "artifact_kind": "r84_funasr_cap25_stacker_oof", "schema_version": "v1",
        "decision": "PROCEED" if report["overall"] > args.base_overall and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "base_overall": args.base_overall,
        "target_definition": "nano_cap25_error < r83_cross_fitted_selected_error",
        "candidate_oracle_gain_vs_r83": oracle_gain, "candidate_oracle_improved_rows_vs_r83": oracle_improved,
        "best_strategy": best, "strategies": strategies, "target_counts": target_counts,
        "feature_columns": feature_columns, "weight_mode": args.weight_mode,
        "feature_mode": args.feature_mode,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "base_decisions_sha256": _sha(args.base_decisions), "funasr_cap25_sha256": _sha(args.funasr_cap25),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "candidate_oracle_gain_vs_r83": oracle_gain, "best": report, "config": best["config"], "feature_columns": feature_columns}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True)
    parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--qwen-cap25", type=Path, required=True)
    parser.add_argument("--firered", type=Path, required=True)
    parser.add_argument("--whisper-corrected", type=Path, required=True)
    parser.add_argument("--funasr-hot50", type=Path, required=True)
    parser.add_argument("--funasr-cap25", type=Path, required=True)
    parser.add_argument("--base-decisions", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    parser.add_argument("--base-overall", type=float, default=0.8375596023887038)
    parser.add_argument("--weight-mode", choices=("original", "magnitude"), default="original")
    parser.add_argument("--feature-mode", choices=("candidate", "paired"), default="candidate")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
