"""Five-fold capacity probe for gating fold-safe prototypes over R51 decisions.

This is a stacking capacity probe, not the final strict estimate: its R51 OOF
incumbents are cross-fitted, but the upstream ranker is not nested again inside
each outer fold. A successful result must be confirmed by nested OOF.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from scripts.r52_prototype_candidate_ranker_oof import ACTION_TERMS, DEVICE_TERMS, PROTOTYPE_BASES
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


RAW_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot")
REGRESSION_CONFIGS = (
    {"kind": "extra", "min_samples_leaf": 5, "max_features": 0.8},
    {"kind": "extra", "min_samples_leaf": 10, "max_features": 1.0},
    {"kind": "hist", "min_samples_leaf": 15, "max_leaf_nodes": 15},
)
CLASSIFICATION_CONFIGS = (
    {"kind": "classifier", "min_samples_leaf": 5, "max_features": 0.8},
    {"kind": "classifier", "min_samples_leaf": 10, "max_features": 1.0},
)
REGRESSION_THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
CLASSIFICATION_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975)


def _sim(left: str, right: str) -> float:
    return float(Levenshtein.normalized_similarity(normalize_text(left), normalize_text(right)))


def _nearest_with_scores(text: str, prototypes: tuple[str, ...]) -> tuple[str, float, float]:
    matches = process.extract(
        normalize_text(text), prototypes, scorer=Levenshtein.normalized_similarity, limit=2,
    )
    if not matches:
        return "", 0.0, 0.0
    first = matches[0]
    second = matches[min(1, len(matches) - 1)]
    return str(first[0]), float(first[1]), float(second[1])


def _candidate_features(
    raw: dict[str, str], incumbent_text: str, incumbent_source: str,
    base_source: str, prototype_text: str, nearest: float, second: float,
    prototype_texts: dict[str, str], audio: dict[str, object], atlas: dict[str, object],
) -> list[float]:
    candidate = normalize_text(prototype_text)
    base = normalize_text(raw[base_source])
    incumbent = normalize_text(incumbent_text)
    raw_norms = [normalize_text(raw[source]) for source in RAW_SOURCES]
    candidate_sims = [_sim(candidate, raw[source]) for source in RAW_SOURCES]
    base_sims = [_sim(base, raw[source]) for source in RAW_SOURCES]
    prototype_norms = [normalize_text(prototype_texts[source]) for source in PROTOTYPE_BASES]
    return [
        float(len(candidate)), float(len(base)), float(len(incumbent)),
        float(len(candidate) - len(base)), float(len(candidate) - len(incumbent)),
        nearest, second, nearest - second,
        _sim(candidate, base), _sim(candidate, incumbent), _sim(base, incumbent),
        float(np.mean(candidate_sims)), float(np.max(candidate_sims)), float(np.std(candidate_sims)),
        float(np.mean(base_sims)), float(np.max(base_sims)), float(np.std(base_sims)),
        *candidate_sims, *base_sims,
        float(sum(candidate == value for value in prototype_norms)),
        float(sum(candidate == value for value in raw_norms)),
        float(sum(term in candidate for term in DEVICE_TERMS)),
        float(sum(term in candidate for term in ACTION_TERMS)),
        float(sum(term in incumbent for term in DEVICE_TERMS)),
        float(sum(term in incumbent for term in ACTION_TERMS)),
        *[float(base_source == source) for source in PROTOTYPE_BASES],
        *[float(incumbent_source == source) for source in RAW_SOURCES],
        float(normalize_text(raw["qwen_hot"]) == normalize_text(raw["qwen_nohot"])),
        float(audio.get("presence_score", 0.0)), float(audio.get("enhanced_cosine", 0.0)),
        float(audio.get("mixture_cosine", 0.0)), float(audio.get("max_cosine", 0.0)),
        float(audio.get("latency_ms", 0.0)) / 1000.0,
        float(atlas["baseline_accepted"]),
        float(atlas["qwen_score"] - atlas["qwen_threshold"]),
        float(atlas["qwen_normalized_length"]),
    ]


def _regressor(config: dict[str, object], seed: int):
    if config["kind"] == "hist":
        return HistGradientBoostingRegressor(
            max_iter=180, min_samples_leaf=int(config["min_samples_leaf"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]), learning_rate=0.05,
            l2_regularization=1.0, random_state=seed,
        )
    return ExtraTreesRegressor(
        n_estimators=180, min_samples_leaf=int(config["min_samples_leaf"]),
        max_features=float(config["max_features"]), random_state=seed, n_jobs=1,
    )


def _classifier(config: dict[str, object], seed: int):
    return ExtraTreesClassifier(
        n_estimators=180, min_samples_leaf=int(config["min_samples_leaf"]),
        max_features=float(config["max_features"]), class_weight="balanced",
        random_state=seed, n_jobs=1,
    )


def _evaluate(rows, labels, incumbents, accepted, candidate_texts, scores, threshold):
    selected_texts = []; selected_sources = []
    for index, row in enumerate(rows):
        if not accepted[index]:
            selected_texts.append(""); selected_sources.append("incumbent"); continue
        best = int(np.argmax(scores[index]))
        if scores[index, best] > threshold:
            selected_texts.append(candidate_texts[index][best]); selected_sources.append(f"prototype_{PROTOTYPE_BASES[best]}")
        else:
            selected_texts.append(incumbents[index]); selected_sources.append("incumbent")
    metric = _metrics(rows, labels, accepted.tolist(), selected_texts)
    gains = np.asarray([
        0 if labels[str(row["id"])] is None else cer_stats(str(labels[str(row["id"])]), incumbents[index]).errors - cer_stats(str(labels[str(row["id"])]), selected_texts[index]).errors
        for index, row in enumerate(rows)
    ])
    changed = np.asarray([normalize_text(selected_texts[index]) != normalize_text(incumbents[index]) for index in range(len(rows))]) & accepted
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows])
    changed_gains = gains[changed & positive]
    report = {
        **metric, "threshold": threshold, "net_character_gain_over_r51": int(gains.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains, [str(row["group"]) for row in rows])),
        "changed_text": int(changed.sum()), "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum()),
    }
    return report, selected_sources, selected_texts


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R53 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R53 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    r51 = {str(item["id"]): item for item in _read_jsonl(args.r51_decisions)}
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    hot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_hot)}
    nohot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_nohot)}
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(r51) or ids != set(hot) or ids != set(nohot):
        raise ValueError("R53 inputs must exactly cover combined development IDs")
    raw_by_id = {}; audio_by_id = {}; incumbents = []; incumbent_sources = []; accepted_values = []; groups = []; folds = []
    for row in rows:
        sample_id = str(row["id"]); item = canonical[sample_id]
        raw = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}; raw.update(qwen_hot=hot[sample_id], qwen_nohot=nohot[sample_id])
        raw_by_id[sample_id] = raw; audio_by_id[sample_id] = dict(item.get("audio_features", {}))
        incumbents.append(str(r51[sample_id]["selected_text"])); incumbent_sources.append(str(r51[sample_id]["selected_source"])); accepted_values.append(bool(r51[sample_id]["accepted"]))
        groups.append(str(row["group"])); folds.append(int(row["fold"]))
    accepted = np.asarray(accepted_values, dtype=np.bool_)
    r51_metrics = _metrics(rows, labels, accepted_values, incumbents)
    regression_predictions = [np.full((len(rows), len(PROTOTYPE_BASES)), np.nan) for _ in REGRESSION_CONFIGS]
    classification_predictions = [np.full((len(rows), len(PROTOTYPE_BASES)), np.nan) for _ in CLASSIFICATION_CONFIGS]
    held_candidate_texts: list[list[str] | None] = [None] * len(rows)
    for held_fold in range(5):
        train_indexes = [index for index in range(len(rows)) if folds[index] != held_fold and accepted[index] and labels[str(rows[index]["id"])] is not None]
        held_indexes = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [(normalize_text(str(labels[str(rows[index]["id"])])), groups[index]) for index in train_indexes]
        matrices = []; targets = []
        for split_name, indexes in (("train", train_indexes), ("held", held_indexes)):
            values = []; gains = []
            for index in indexes:
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                raw = raw_by_id[str(rows[index]["id"])]
                details = {source: _nearest_with_scores(raw[source], prototypes) for source in PROTOTYPE_BASES}
                prototype_texts = {source: details[source][0] for source in PROTOTYPE_BASES}
                if split_name == "held": held_candidate_texts[index] = [prototype_texts[source] for source in PROTOTYPE_BASES]
                for source in PROTOTYPE_BASES:
                    text, nearest, second = details[source]
                    values.append(_candidate_features(raw, incumbents[index], incumbent_sources[index], source, text, nearest, second, prototype_texts, audio_by_id[str(rows[index]["id"])], rows[index]))
                    label = labels[str(rows[index]["id"])]
                    gains.append(0.0 if label is None else float(cer_stats(str(label), incumbents[index]).errors - cer_stats(str(label), text).errors))
            matrices.append(np.asarray(values, dtype=np.float32)); targets.append(np.asarray(gains, dtype=np.float32))
        train_matrix, held_matrix = matrices; train_gains, _ = targets
        group_counts = Counter(groups[index] for index in train_indexes)
        row_weights = np.asarray([1.0 / group_counts[groups[index]] for index in train_indexes], dtype=np.float32)
        weights = np.repeat(row_weights, len(PROTOTYPE_BASES))
        for config_index, config in enumerate(REGRESSION_CONFIGS):
            model = _regressor(config, 20260902 + 100 * config_index + held_fold)
            model.fit(train_matrix, np.clip(train_gains, -15.0, 15.0), sample_weight=weights)
            regression_predictions[config_index][held_indexes] = model.predict(held_matrix).reshape(len(held_indexes), len(PROTOTYPE_BASES))
        binary = (train_gains > 0).astype(np.int8)
        gain_weights = weights * (1.0 + np.minimum(np.abs(train_gains), 10.0))
        for config_index, config in enumerate(CLASSIFICATION_CONFIGS):
            model = _classifier(config, 20260903 + 100 * config_index + held_fold)
            model.fit(train_matrix, binary, sample_weight=gain_weights)
            positive_index = list(model.classes_).index(1)
            classification_predictions[config_index][held_indexes] = model.predict_proba(held_matrix)[:, positive_index].reshape(len(held_indexes), len(PROTOTYPE_BASES))
    if any(item is None for item in held_candidate_texts) or any(not np.isfinite(values).all() for values in (*regression_predictions, *classification_predictions)):
        raise ValueError("R53 OOF predictions are incomplete")
    candidate_texts = [item for item in held_candidate_texts if item is not None]
    strategies = []; cache = {}
    for family, configs, predictions, thresholds in (
        ("regression", REGRESSION_CONFIGS, regression_predictions, REGRESSION_THRESHOLDS),
        ("classification", CLASSIFICATION_CONFIGS, classification_predictions, CLASSIFICATION_THRESHOLDS),
    ):
        for config_index, (config, scores) in enumerate(zip(configs, predictions)):
            candidates = []
            for threshold in thresholds:
                report, sources, texts = _evaluate(rows, labels, incumbents, accepted, candidate_texts, scores, threshold)
                candidates.append(report); cache[(family, config_index, threshold)] = (sources, texts)
            selected = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["changed_text"]))
            strategies.append({"family": family, "config_index": config_index, "config": config, "selected": selected, "candidates": candidates})
    best_strategy = max(strategies, key=lambda item: (item["selected"]["overall"], item["selected"]["group_bootstrap_net_gain_p05"]))
    best = dict(best_strategy["selected"]); key = (str(best_strategy["family"]), int(best_strategy["config_index"]), float(best["threshold"]))
    best_sources, best_texts = cache[key]
    decision_rows = []
    for index, row in enumerate(rows):
        label = labels[str(row["id"])]
        incumbent_error = None if label is None else cer_stats(str(label), incumbents[index]).errors
        final_error = None if label is None else cer_stats(str(label), best_texts[index]).errors
        decision_rows.append({"id": str(row["id"]), "fold": folds[index], "group": groups[index], "positive": label is not None, "accepted": bool(accepted[index]), "incumbent_source": incumbent_sources[index], "selected_source": best_sources[index], "incumbent_text": incumbents[index], "selected_text": best_texts[index], "incumbent_error": incumbent_error, "selected_error": final_error, "gain": None if label is None else int(incumbent_error - final_error)})
    payload = {
        "artifact_kind": "r53_prototype_gate_capacity_oof", "schema_version": "v1", "protocol_status": "STACKING_CAPACITY_NOT_NESTED",
        "decision": "PROCEED_TO_NESTED_OOF" if best["overall"] > r51_metrics["overall"] and best["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "r51_baseline": r51_metrics, "best_strategy": {**best_strategy, "selected": best}, "strategies": strategies,
        "prototype_bases": PROTOTYPE_BASES,
        "provenance": {"labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows), "r51_decisions_sha256": _sha(args.r51_decisions)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True); args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decision_rows), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "r51": r51_metrics, "best": best, "family": best_strategy["family"], "config": best_strategy["config"]}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True); parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True); parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True); parser.add_argument("--r51-decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True); parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
