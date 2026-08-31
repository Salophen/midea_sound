"""Strict group-OOF FireRed specialist gate over the frozen R52 decisions."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import ExtraTreesClassifier


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.r52_prototype_candidate_ranker_oof as r52
from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


RAW_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot")
CONFIGS = (
    {"min_samples_leaf": 3, "max_features": 0.8},
    {"min_samples_leaf": 6, "max_features": 1.0},
)
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
NUMBER_CHARS = set("0123456789一二三四五六七八九十百千万两半")
DEVICE_TERMS = ("空调", "灯", "窗帘", "烟机", "洗衣机", "洗碗机", "屏幕", "冰箱", "新风", "风速", "温度")
ACTION_TERMS = ("打开", "开启", "关闭", "关掉", "播放", "停止", "调到", "调高", "调低", "调为", "升高", "降低")


def _similarity(left: str, right: str) -> float:
    return float(Levenshtein.normalized_similarity(normalize_text(left), normalize_text(right)))


def _features(texts: dict[str, str], prototypes: tuple[str, ...], audio: dict, row: dict) -> list[float]:
    fire = normalize_text(texts["firered"])
    values = [normalize_text(texts[source]) for source in RAW_SOURCES]
    similarities = [_similarity(fire, value) for value in values]
    lengths = [len(value) for value in values]
    prototype_scores = [r52._prototype_summary(value, prototypes) for value in [fire, *values]]
    pairwise = [
        _similarity(values[left], values[right])
        for left in range(len(values)) for right in range(left + 1, len(values))
    ]
    return [
        float(len(fire)), float(not fire),
        float(sum("\u4e00" <= char <= "\u9fff" for char in fire)),
        float(any(char in NUMBER_CHARS for char in fire)),
        float(sum(term in fire for term in DEVICE_TERMS)),
        float(sum(term in fire for term in ACTION_TERMS)),
        float(np.mean(similarities)), float(np.max(similarities)),
        float(np.min(similarities)), float(np.std(similarities)),
        float(sum(fire == value for value in values)),
        *similarities,
        *[float(len(fire) - length) for length in lengths],
        *prototype_scores[0],
        *[score[0] for score in prototype_scores[1:]],
        float(np.mean(pairwise)), float(np.max(pairwise)),
        float(np.min(pairwise)), float(np.std(pairwise)),
        float(row["baseline_accepted"]),
        float(row["qwen_score"] - row["qwen_threshold"]),
        float(row["qwen_normalized_length"]),
        float(row.get("has_number", False)), float(row.get("multi_action", False)),
        float(audio.get("presence_score", 0.0)),
        float(audio.get("enhanced_cosine", 0.0)),
        float(audio.get("mixture_cosine", 0.0)),
        float(audio.get("max_cosine", 0.0)),
        float(audio.get("latency_ms", 0.0)) / 1000.0,
    ]


def _report(rows, labels, base, firered, probabilities, threshold):
    selected_texts = []
    gains = []
    selected = []
    accepted = []
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        decision = base[sample_id]
        accept = bool(decision["accepted"])
        use_fire = bool(accept and probabilities[index] >= threshold)
        text = firered[sample_id] if use_fire else str(decision["selected_text"])
        if not accept:
            text = ""
        selected_texts.append(text)
        accepted.append(accept)
        if labels[sample_id] is None:
            gains.append(0)
        else:
            gains.append(int(decision["selected_error"]) - cer_stats(str(labels[sample_id]), text).errors)
        selected.append(use_fire)
    gains_array = np.asarray(gains)
    selected_array = np.asarray(selected, dtype=np.bool_)
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows])
    changed_gains = gains_array[selected_array & positive]
    return {
        **_metrics(rows, labels, accepted, selected_texts),
        "threshold": threshold,
        "net_character_gain_vs_r52": int(gains_array.sum()),
        "group_bootstrap_net_gain_p05": float(
            _bootstrap_gain_p05(gains_array, [str(row["group"]) for row in rows])
        ),
        "firered_selected": int(selected_array.sum()),
        "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()),
        "ties": int((changed_gains == 0).sum()),
    }, selected_texts, selected, gains


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R65 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R65 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    hot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_hot)}
    nohot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_nohot)}
    firered = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.firered)}
    base = {str(item["id"]): item for item in _read_jsonl(args.r52_decisions)}
    ids = {str(row["id"]) for row in rows}
    if any(ids != set(values) for values in (labels, hot, nohot, firered, base)):
        raise ValueError("R65 inputs must exactly cover combined development IDs")
    raw = {}
    folds = []
    groups = []
    for row in rows:
        sample_id = str(row["id"])
        item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        texts.update(qwen_hot=hot[sample_id], qwen_nohot=nohot[sample_id], firered=firered[sample_id])
        raw[sample_id] = texts
        folds.append(int(row["fold"]))
        groups.append(str(row["group"]))

    predictions = [np.full(len(rows), np.nan, dtype=np.float64) for _ in CONFIGS]
    target_counts = []
    feature_columns = None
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
        for indexes in (train_indexes, held_indexes):
            matrix = []
            for index in indexes:
                sample_id = str(rows[index]["id"])
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                matrix.append(_features(raw[sample_id], prototypes, dict(canonical[sample_id].get("audio_features", {})), rows[index]))
            matrices.append(np.asarray(matrix, dtype=np.float32))
        train_features, held_features = matrices
        feature_columns = train_features.shape[1]
        targets = []
        target_gains = []
        for index in train_indexes:
            sample_id = str(rows[index]["id"])
            ref = str(labels[sample_id])
            old = min(cer_stats(ref, raw[sample_id][source]).errors for source in RAW_SOURCES)
            new = cer_stats(ref, raw[sample_id]["firered"]).errors
            gain = old - new
            targets.append(int(gain > 0))
            target_gains.append(max(0, gain))
        targets_array = np.asarray(targets, dtype=np.int8)
        group_counts = Counter(groups[index] for index in train_indexes)
        weights = np.asarray([
            (1.0 + target_gains[position]) / group_counts[groups[index]]
            for position, index in enumerate(train_indexes)
        ], dtype=np.float32)
        target_counts.append({"fold": held_fold, "positive_targets": int(targets_array.sum()), "train_rows": len(train_indexes), "held_rows": len(held_indexes)})
        for config_index, config in enumerate(CONFIGS):
            model = ExtraTreesClassifier(
                n_estimators=240,
                min_samples_leaf=config["min_samples_leaf"],
                max_features=config["max_features"],
                class_weight="balanced",
                random_state=20260908 + config_index * 100 + held_fold,
                n_jobs=1,
            )
            model.fit(train_features, targets_array, sample_weight=weights)
            positive_index = list(model.classes_).index(1)
            predictions[config_index][held_indexes] = model.predict_proba(held_features)[:, positive_index]
    if any(not np.isfinite(values).all() for values in predictions):
        raise ValueError("R65 OOF predictions are incomplete")

    strategies = []
    cache = {}
    for config_index, (config, probabilities) in enumerate(zip(CONFIGS, predictions)):
        candidates = []
        for threshold in THRESHOLDS:
            report, texts, selected, gains = _report(rows, labels, base, firered, probabilities, threshold)
            candidates.append(report)
            cache[(config_index, threshold)] = (texts, selected, gains, probabilities)
        chosen = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["firered_selected"]))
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
            "firered_selected": bool(selected[index]), "base_source": base[sample_id]["selected_source"],
            "base_text": base[sample_id]["selected_text"], "selected_text": texts[index],
            "gain": None if labels[sample_id] is None else int(gains[index]),
        })
    payload = {
        "artifact_kind": "r65_firered_unique_rescue_oof", "schema_version": "v1",
        "decision": "PROCEED" if report["overall"] > 0.8276757937271677 and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "r52_overall": 0.8276757937271677,
        "target_definition": "firered_error < eight_raw_candidate_oracle_error",
        "best_strategy": best, "strategies": strategies,
        "target_counts": target_counts, "feature_columns": feature_columns,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "r52_decisions_sha256": _sha(args.r52_decisions), "firered_sha256": _sha(args.firered),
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
    parser.add_argument("--firered", type=Path, required=True)
    parser.add_argument("--r52-decisions", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
