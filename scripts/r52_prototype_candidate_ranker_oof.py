"""Strict group-OOF pairwise ranking with four fold-safe prototype candidates."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import ExtraTreesClassifier


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


RAW_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot")
PROTOTYPE_BASES = ("r3", "sensevoice", "whisper", "qwen_hot")
PROTOTYPE_SOURCES = tuple(f"prototype_{source}" for source in PROTOTYPE_BASES)
SOURCES = (*RAW_SOURCES, *PROTOTYPE_SOURCES)
CONFIGS = (
    {"min_samples_leaf": 8, "max_features": 0.8},
    {"min_samples_leaf": 16, "max_features": 1.0},
)
MARGINS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
NUMBER_CHARS = set("0123456789一二三四五六七八九十百千万两半")
DEVICE_TERMS = ("空调", "灯", "窗帘", "烟机", "洗衣机", "洗碗机", "屏幕", "冰箱", "新风", "风速", "温度")
ACTION_TERMS = ("打开", "开启", "关闭", "关掉", "播放", "停止", "调到", "调高", "调低", "调为", "升高", "降低")


def _similarity(left: str, right: str) -> float:
    return float(Levenshtein.normalized_similarity(normalize_text(left), normalize_text(right)))


def _nearest(text: str, prototypes: tuple[str, ...]) -> str:
    match = process.extractOne(
        normalize_text(text), prototypes, scorer=Levenshtein.normalized_similarity,
    )
    return "" if match is None else str(match[0])


def _prototype_summary(text: str, prototypes: tuple[str, ...]) -> tuple[float, ...]:
    norm = normalize_text(text)
    scores = sorted(
        (float(Levenshtein.normalized_similarity(norm, prototype)) for prototype in prototypes),
        reverse=True,
    )
    if not scores:
        return (0.0,) * 6
    first = scores[0]
    second = scores[min(1, len(scores) - 1)]
    return (first, second, float(np.mean(scores[:3])), float(np.mean(scores[:5])), first - second, float(first == 1.0))


def _candidate_features(
    texts: dict[str, str], source: str, current_source: str,
    prototypes: tuple[str, ...], audio: dict[str, object], shared: tuple[float, ...],
) -> list[float]:
    raw = texts[source]
    text = normalize_text(raw)
    norms = [normalize_text(texts[other]) for other in SOURCES]
    similarities = [_similarity(text, texts[other]) for other in SOURCES]
    lengths = [len(value) for value in norms]
    current = normalize_text(texts[current_source])
    return [
        float(len(text)), float(not text), float(max(0, len(raw) - len(text))),
        float(sum("\u4e00" <= char <= "\u9fff" for char in text)),
        float(any(char in NUMBER_CHARS for char in text)),
        float(sum(term in text for term in DEVICE_TERMS)),
        float(sum(term in text for term in ACTION_TERMS)),
        float(np.mean(similarities)), float(np.max(similarities)), float(np.min(similarities)), float(np.std(similarities)),
        float(sum(text == value for value in norms)), float(sum(bool(value) for value in norms)),
        _similarity(text, current), float(len(text) - len(current)),
        *similarities, *[float(len(text) - length) for length in lengths],
        *_prototype_summary(text, prototypes),
        float(source == current_source),
        *[float(source == candidate) for candidate in SOURCES],
        float(source in PROTOTYPE_SOURCES),
        float(normalize_text(texts["qwen_hot"]) == normalize_text(texts["qwen_nohot"])),
        float(audio.get("presence_score", 0.0)), float(audio.get("enhanced_cosine", 0.0)),
        float(audio.get("mixture_cosine", 0.0)), float(audio.get("max_cosine", 0.0)),
        float(audio.get("latency_ms", 0.0)) / 1000.0,
        *shared,
    ]


def _pair_matrix(features: np.ndarray, errors: np.ndarray, row_weights: np.ndarray):
    feature_count = features.shape[2]
    pair_count = len(SOURCES) * (len(SOURCES) - 1) // 2
    values = np.empty((len(features) * pair_count * 2, feature_count * 3), dtype=np.float32)
    targets = np.empty(len(values), dtype=np.int8)
    weights = np.empty(len(values), dtype=np.float32)
    cursor = 0
    for row_index in range(len(features)):
        for left in range(len(SOURCES)):
            for right in range(left + 1, len(SOURCES)):
                difference = float(errors[row_index, right] - errors[row_index, left])
                if difference == 0:
                    continue
                left_values = features[row_index, left]
                right_values = features[row_index, right]
                values[cursor] = np.concatenate((left_values - right_values, left_values, right_values))
                targets[cursor] = int(difference > 0)
                weights[cursor] = row_weights[row_index] * min(abs(difference), 10.0)
                cursor += 1
                values[cursor] = np.concatenate((right_values - left_values, right_values, left_values))
                targets[cursor] = int(difference < 0)
                weights[cursor] = weights[cursor - 1]
                cursor += 1
    return values[:cursor], targets[:cursor], weights[:cursor]


def _pair_scores(model, features: np.ndarray) -> np.ndarray:
    scores = np.zeros((len(features), len(SOURCES)), dtype=np.float64)
    positive_index = list(model.classes_).index(1)
    for left in range(len(SOURCES)):
        for right in range(left + 1, len(SOURCES)):
            left_values = features[:, left]
            right_values = features[:, right]
            matrix = np.hstack((left_values - right_values, left_values, right_values)).astype(np.float32, copy=False)
            probability = model.predict_proba(matrix)[:, positive_index]
            scores[:, left] += probability
            scores[:, right] += 1.0 - probability
    return scores / (len(SOURCES) - 1)


def _evaluate(rows, labels, accepted, current_sources, current_texts, held_texts, scores, margin):
    selected_sources: list[str] = []
    selected_texts: list[str] = []
    for index, row in enumerate(rows):
        if not accepted[index]:
            selected_sources.append(current_sources[index]); selected_texts.append(""); continue
        current = SOURCES.index(current_sources[index])
        best = int(np.argmax(scores[index]))
        source = SOURCES[best] if scores[index, best] - scores[index, current] > margin else current_sources[index]
        selected_sources.append(source); selected_texts.append(held_texts[index][source])
    metric = _metrics(rows, labels, accepted.tolist(), selected_texts)
    gains = np.asarray([
        0 if labels[str(row["id"])] is None else cer_stats(str(labels[str(row["id"])]), current_texts[index]).errors - cer_stats(str(labels[str(row["id"])]), selected_texts[index]).errors
        for index, row in enumerate(rows)
    ])
    changed = np.asarray([normalize_text(selected_texts[index]) != normalize_text(current_texts[index]) for index in range(len(rows))]) & accepted
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows])
    changed_gains = gains[changed & positive]
    report = {
        **metric, "margin": margin, "net_character_gain": int(gains.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains, [str(row["group"]) for row in rows])),
        "changed_text": int(changed.sum()), "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum()),
        "prototype_selected": int(sum(source in PROTOTYPE_SOURCES for source in selected_sources)),
    }
    return report, selected_sources, selected_texts


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R52 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R52 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    hot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_hot)}
    nohot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_nohot)}
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    if {str(row["id"]) for row in rows} != set(labels) or set(hot) != set(labels) or set(nohot) != set(labels):
        raise ValueError("R52 inputs must exactly cover combined development IDs")
    raw_texts: dict[str, dict[str, str]] = {}
    audio_by_id: dict[str, dict[str, object]] = {}
    current_sources: list[str] = []
    current_texts: list[str] = []
    accepted_values: list[bool] = []
    groups: list[str] = []
    folds: list[int] = []
    for row in rows:
        sample_id = str(row["id"]); item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        texts.update(qwen_hot=hot[sample_id], qwen_nohot=nohot[sample_id])
        raw_texts[sample_id] = texts; audio_by_id[sample_id] = dict(item.get("audio_features", {}))
        current_source = "qwen_hot" if bool(row["qwen_selected"]) else str(row["baseline_action"])
        accepted = bool(row["baseline_accepted"] or row["qwen_selected"])
        current_sources.append(current_source); current_texts.append(texts[current_source] if accepted else "")
        accepted_values.append(accepted); groups.append(str(row["group"])); folds.append(int(row["fold"]))
    accepted = np.asarray(accepted_values, dtype=np.bool_)
    baseline = _metrics(rows, labels, accepted_values, current_texts)
    predictions = [np.full((len(rows), len(SOURCES)), np.nan, dtype=np.float64) for _ in CONFIGS]
    held_texts: list[dict[str, str] | None] = [None] * len(rows)
    fold_reports = []
    for held_fold in range(5):
        train_indexes = [index for index in range(len(rows)) if folds[index] != held_fold and labels[str(rows[index]["id"])] is not None]
        held_indexes = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [(normalize_text(str(labels[str(rows[index]["id"])])), groups[index]) for index in train_indexes]
        matrices: list[np.ndarray] = []; target_sets: list[np.ndarray] = []
        for split_name, indexes in (("train", train_indexes), ("held", held_indexes)):
            row_features = []; row_targets = []
            for index in indexes:
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                texts = dict(raw_texts[str(rows[index]["id"])])
                for source in PROTOTYPE_BASES:
                    texts[f"prototype_{source}"] = _nearest(texts[source], prototypes)
                if split_name == "held":
                    held_texts[index] = texts
                shared = (float(rows[index]["baseline_accepted"]), float(rows[index]["qwen_score"] - rows[index]["qwen_threshold"]), float(rows[index]["qwen_normalized_length"]))
                row_features.append([_candidate_features(texts, source, current_sources[index], prototypes, audio_by_id[str(rows[index]["id"])], shared) for source in SOURCES])
                label = labels[str(rows[index]["id"])]
                row_targets.append([0.0 if label is None else min(30.0, float(cer_stats(str(label), texts[source]).errors)) for source in SOURCES])
            matrices.append(np.asarray(row_features, dtype=np.float32)); target_sets.append(np.asarray(row_targets, dtype=np.float32))
        train_features, held_features = matrices; train_targets, _ = target_sets
        group_counts = Counter(groups[index] for index in train_indexes)
        row_weights = np.asarray([1.0 / group_counts[groups[index]] for index in train_indexes], dtype=np.float32)
        pair_matrix, pair_targets, pair_weights = _pair_matrix(train_features, train_targets, row_weights)
        fold_reports.append({"fold": held_fold, "train_rows": len(train_indexes), "held_rows": len(held_indexes), "pair_rows": len(pair_matrix), "feature_columns": pair_matrix.shape[1], "pair_matrix_mb": float(pair_matrix.nbytes / 1_000_000)})
        for config_index, config in enumerate(CONFIGS):
            model = ExtraTreesClassifier(
                n_estimators=140, min_samples_leaf=config["min_samples_leaf"], max_features=config["max_features"],
                class_weight="balanced", random_state=20260901 + 100 * config_index + held_fold, n_jobs=1,
            )
            model.fit(pair_matrix, pair_targets, sample_weight=pair_weights)
            predictions[config_index][held_indexes] = _pair_scores(model, held_features)
    if any(item is None for item in held_texts) or any(not np.isfinite(values).all() for values in predictions):
        raise ValueError("R52 OOF predictions or prototype texts are incomplete")
    final_held_texts = [item for item in held_texts if item is not None]
    strategies = []; cache = {}
    for config_index, (config, scores) in enumerate(zip(CONFIGS, predictions)):
        candidates = []
        for margin in MARGINS:
            report, sources, texts = _evaluate(rows, labels, accepted, current_sources, current_texts, final_held_texts, scores, margin)
            candidates.append(report); cache[(config_index, margin)] = (sources, texts)
        selected = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["changed_text"]))
        strategies.append({"config_index": config_index, "config": config, "selected": selected, "candidates": candidates})
    best_strategy = max(strategies, key=lambda item: (item["selected"]["overall"], item["selected"]["group_bootstrap_net_gain_p05"]))
    best_report = dict(best_strategy["selected"])
    best_sources, best_texts = cache[(int(best_strategy["config_index"]), float(best_report["margin"]))]
    decision_rows = []
    for index, row in enumerate(rows):
        label = labels[str(row["id"])]
        current_error = None if label is None else cer_stats(str(label), current_texts[index]).errors
        final_error = None if label is None else cer_stats(str(label), best_texts[index]).errors
        decision_rows.append({
            "id": str(row["id"]), "fold": folds[index], "group": groups[index], "positive": label is not None,
            "accepted": bool(accepted[index]), "current_source": current_sources[index], "selected_source": best_sources[index],
            "current_text": current_texts[index], "selected_text": best_texts[index], "current_error": current_error,
            "selected_error": final_error, "gain": None if label is None else int(current_error - final_error),
        })
    payload = {
        "artifact_kind": "r52_prototype_candidate_ranker_oof", "schema_version": "v1",
        "decision": "PROCEED" if best_report["overall"] > baseline["overall"] and best_report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "baseline": baseline, "best_strategy": {**best_strategy, "selected": best_report}, "strategies": strategies,
        "sources": SOURCES, "prototype_bases": PROTOTYPE_BASES, "fold_reports": fold_reports,
        "provenance": {"labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows), "qwen_hot_sha256": _sha(args.qwen_hot), "qwen_nohot_sha256": _sha(args.qwen_nohot)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True); args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decision_rows), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "best": best_report, "config": best_strategy["config"], "max_pair_matrix_mb": max(item["pair_matrix_mb"] for item in fold_reports)}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True); parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True); parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
