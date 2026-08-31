"""Materialize frozen R89 validation predictions without opening validation labels.

All trainable stages are reconstructed from the fixed combined-development folds.
Every estimator is single-threaded and fold models are released immediately.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.r52_prototype_candidate_ranker_oof as r52
import scripts.r57_three_view_acceptance_oof as r57
import scripts.r63_firered_prototype_ranker_oof as r63
import scripts.r65_firered_unique_rescue_oof as r65
import scripts.r75_funasr_unique_rescue_oof as r75
import scripts.r84_funasr_cap25_stacker_oof as r84
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


FOLDS = 5
R52_MARGIN = 0.025
R65_THRESHOLD = 0.45
R66_THRESHOLD = 0.823513548370085
R83_CLASSIFIER_THRESHOLD = 0.35
R83_REGRESSOR_THRESHOLD = -0.1
R89_RANK_THRESHOLD = 0.81


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(text, encoding="utf-8", newline="\n")


def _decode(path: Path) -> dict[str, str]:
    rows = _read_jsonl(path)
    result = {str(row["id"]): str(row.get("text", "")) for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate decode IDs: {path}")
    return result


def _sort_id(value: str) -> tuple[int, str]:
    return len(value), value


def _cdf_percentile(reference: np.ndarray, value: float) -> float:
    ordered = np.sort(np.asarray(reference, dtype=np.float64))
    if len(ordered) <= 1:
        return 0.0
    rank = int(np.searchsorted(ordered, value, side="right")) - 1
    return float(np.clip(rank / (len(ordered) - 1), 0.0, 1.0))


def _vote_text(values: list[str], fallback: str) -> str:
    normalized = [normalize_text(value) for value in values]
    counts = Counter(normalized)
    winner, count = max(counts.items(), key=lambda item: (item[1], item[0]))
    if count < 3 or list(counts.values()).count(count) > 1:
        return fallback
    return values[normalized.index(winner)]


def _qwen_gate_features(
    texts: dict[str, str], prototypes: tuple[str, ...], audio: dict, base_accepted: bool,
    base_action: str,
) -> list[float]:
    sources = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25")
    norms = [normalize_text(texts[source]) for source in sources]
    lengths = [len(value) for value in norms]
    pairwise = [
        r57._sim(norms[left], norms[right])
        for left in range(len(sources)) for right in range(left + 1, len(sources))
    ]
    qindex = sources.index("qwen_hot")
    qproto = r57._proto(norms[qindex], prototypes)
    qsimilarities = [r57._sim(norms[qindex], value) for value in norms]
    return [
        float(base_accepted),
        *[float(base_action == source) for source in BASE_SOURCES],
        float(np.mean(lengths)), float(np.std(lengths)), float(len(set(norms))),
        float(max(Counter(norms).values())), float(np.mean(pairwise)),
        float(np.max(pairwise)), float(np.min(pairwise)), float(np.std(pairwise)),
        float(lengths[qindex]), float(bool(norms[qindex])),
        float(np.mean(qsimilarities)), float(np.max(qsimilarities)),
        float(sum(norms[qindex] == value for value in norms)), *qproto,
        r57._sim(texts["qwen_hot"], texts["qwen_nohot"]),
        r57._sim(texts["qwen_hot"], texts["qwen_cap25"]),
        float(audio.get("presence_score", 0.0)),
        float(audio.get("enhanced_cosine", 0.0)),
        float(audio.get("mixture_cosine", 0.0)),
        float(audio.get("max_cosine", 0.0)),
        float(audio.get("latency_ms", 0.0)) / 1000.0,
    ]


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R92 paths must remain inside the current project")
    if args.predictions.exists() or args.attestation.exists():
        raise FileExistsError("R92 prediction artifacts are append-only")

    labels = json.loads(args.dev_labels.read_text(encoding="utf-8-sig"))
    atlas = sorted(_read_jsonl(args.atlas_rows), key=lambda row: _sort_id(str(row["id"])))
    dev_ids = [str(row["id"]) for row in atlas]
    if set(dev_ids) != set(labels) or len(dev_ids) != len(set(dev_ids)):
        raise ValueError("combined-development coverage mismatch")
    canonical = {str(row["id"]): row for row in _read_jsonl(args.canonical)}
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    val_ids = [str(value) for value in selection["ids"]]
    if len(val_ids) != 276 or len(set(val_ids)) != 276:
        raise ValueError("validation selection must contain 276 unique IDs")
    if any(canonical[sample_id].get("split") != "validation" for sample_id in val_ids):
        raise ValueError("selection contains a non-validation canonical row")
    folds = np.asarray([int(row["fold"]) for row in atlas], dtype=np.int8)
    groups = [str(row["group"]) for row in atlas]
    positive = np.asarray([labels[sample_id] is not None for sample_id in dev_ids], dtype=np.bool_)

    dev_decodes = {
        "qwen_hot": _decode(args.dev_qwen_hot),
        "qwen_nohot": _decode(args.dev_qwen_nohot),
        "qwen_cap25": _decode(args.dev_qwen_cap25),
        "firered": _decode(args.dev_firered),
        "whisper_corrected": _decode(args.dev_whisper_corrected),
        "funasr_hot50": _decode(args.dev_nano_hot50),
        "funasr_cap25": _decode(args.dev_nano_cap25),
    }
    val_decodes = {
        "qwen_hot": _decode(args.val_qwen_hot),
        "qwen_nohot": _decode(args.val_qwen_nohot),
        "qwen_cap25": _decode(args.val_qwen_cap25),
        "firered": _decode(args.val_firered),
        "whisper_corrected": _decode(args.val_whisper_corrected),
        "funasr_hot50": _decode(args.val_nano_hot50),
        "funasr_cap25": _decode(args.val_nano_cap25),
    }
    if any(set(values) != set(dev_ids) for values in dev_decodes.values()):
        raise ValueError("development decode coverage mismatch")
    if any(set(values) != set(val_ids) for values in val_decodes.values()):
        raise ValueError("validation decode coverage mismatch")

    def texts(sample_id: str, decodes: dict[str, dict[str, str]]) -> dict[str, str]:
        item = canonical[sample_id]
        result = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        result.update({name: values[sample_id] for name, values in decodes.items()})
        return result

    dev_texts = {sample_id: texts(sample_id, dev_decodes) for sample_id in dev_ids}
    val_texts = {sample_id: texts(sample_id, val_decodes) for sample_id in val_ids}
    dev_audio = {sample_id: dict(canonical[sample_id].get("audio_features", {})) for sample_id in dev_ids}
    val_audio = {sample_id: dict(canonical[sample_id].get("audio_features", {})) for sample_id in val_ids}

    prior_rows = _read_jsonl(args.validation_base)
    prior = {str(row["id"]): row for row in prior_rows}
    if len(prior) != len(prior_rows) or set(prior) != set(val_ids):
        raise ValueError("frozen historical base does not exactly cover validation")
    val_base_accepted = np.asarray([bool(prior[sample_id]["accepted"]) for sample_id in val_ids], dtype=np.bool_)
    val_base_action = [str(prior[sample_id]["router_action"]) for sample_id in val_ids]
    if any(action not in BASE_SOURCES for action in val_base_action):
        raise ValueError("unknown validation base action")

    # R47 closure: five group-disjoint models imitate the fixed OOF Qwen switch.
    qwen_votes = np.zeros((FOLDS, len(val_ids)), dtype=np.bool_)
    qwen_scores = np.zeros((FOLDS, len(val_ids)), dtype=np.float64)
    for held_fold in range(FOLDS):
        train = [index for index in range(len(dev_ids)) if folds[index] != held_fold]
        pool = tuple(sorted({normalize_text(str(labels[dev_ids[index]])) for index in train if positive[index]}))
        xtrain = np.asarray([
            _qwen_gate_features(dev_texts[dev_ids[index]], pool, dev_audio[dev_ids[index]], bool(atlas[index]["baseline_accepted"]), str(atlas[index]["baseline_action"]))
            for index in train
        ], dtype=np.float32)
        xval = np.asarray([
            _qwen_gate_features(val_texts[sample_id], pool, val_audio[sample_id], bool(val_base_accepted[index]), val_base_action[index])
            for index, sample_id in enumerate(val_ids)
        ], dtype=np.float32)
        target = np.asarray([bool(atlas[index]["qwen_selected"]) for index in train], dtype=np.int8)
        model = ExtraTreesClassifier(
            n_estimators=180, min_samples_leaf=5, max_features=0.8,
            class_weight="balanced", random_state=20260920 + held_fold, n_jobs=1,
        )
        model.fit(xtrain, target)
        score = model.predict_proba(xval)[:, list(model.classes_).index(1)]
        guard = np.asarray([0 < len(normalize_text(val_texts[sample_id]["qwen_hot"])) <= 20 for sample_id in val_ids])
        qwen_scores[held_fold] = score
        qwen_votes[held_fold] = guard & (score >= 0.5)
        print(json.dumps({"stage": "r47_qwen_closure", "fold": held_fold, "selected": int(qwen_votes[held_fold].sum())}))
        del model, xtrain, xval
        gc.collect()
    val_qwen_selected = qwen_votes.sum(axis=0) >= 3
    val_r47_accepted = val_base_accepted | val_qwen_selected
    val_r47_source = ["qwen_hot" if val_qwen_selected[index] else val_base_action[index] for index in range(len(val_ids))]
    val_r47_text = [val_texts[sample_id][val_r47_source[index]] if val_r47_accepted[index] else "" for index, sample_id in enumerate(val_ids)]
    val_qwen_mean = qwen_scores.mean(axis=0)

    # R52 pairwise ranker, reconstructed fold by fold. Each model casts a text vote.
    r52.SOURCES = r52.SOURCES
    r52.PROTOTYPE_SOURCES = tuple(source for source in r52.SOURCES if source.startswith("prototype_"))
    r52_text_votes: list[list[str]] = [[] for _ in val_ids]
    for held_fold in range(FOLDS):
        train = [index for index in range(len(dev_ids)) if folds[index] != held_fold and positive[index]]
        pool_pairs = [(normalize_text(str(labels[dev_ids[index]])), groups[index]) for index in train]
        train_features, train_targets = [], []
        for index in train:
            sample_id = dev_ids[index]
            prototypes = tuple(sorted({value for value, group in pool_pairs if group != groups[index] and value}))
            candidate = {source: dev_texts[sample_id][source] for source in (*BASE_SOURCES, "qwen_hot", "qwen_nohot")}
            for source in r52.PROTOTYPE_BASES:
                candidate[f"prototype_{source}"] = r52._nearest(candidate[source], prototypes)
            current_source = "qwen_hot" if bool(atlas[index]["qwen_selected"]) else str(atlas[index]["baseline_action"])
            shared = (float(atlas[index]["baseline_accepted"]), float(atlas[index]["qwen_score"] - atlas[index]["qwen_threshold"]), float(atlas[index]["qwen_normalized_length"]))
            train_features.append([r52._candidate_features(candidate, source, current_source, prototypes, dev_audio[sample_id], shared) for source in r52.SOURCES])
            ref = str(labels[sample_id])
            train_targets.append([min(30.0, float(cer_stats(ref, candidate[source]).errors)) for source in r52.SOURCES])
        train_features_array = np.asarray(train_features, dtype=np.float32)
        target_array = np.asarray(train_targets, dtype=np.float32)
        counts = Counter(groups[index] for index in train)
        weights = np.asarray([1.0 / counts[groups[index]] for index in train], dtype=np.float32)
        pair_x, pair_y, pair_w = r52._pair_matrix(train_features_array, target_array, weights)
        model = ExtraTreesClassifier(n_estimators=140, min_samples_leaf=8, max_features=0.8, class_weight="balanced", random_state=20260901 + held_fold, n_jobs=1)
        model.fit(pair_x, pair_y, sample_weight=pair_w)
        val_features, val_candidates = [], []
        pool = tuple(sorted({value for value, _group in pool_pairs}))
        for index, sample_id in enumerate(val_ids):
            candidate = {source: val_texts[sample_id][source] for source in (*BASE_SOURCES, "qwen_hot", "qwen_nohot")}
            for source in r52.PROTOTYPE_BASES:
                candidate[f"prototype_{source}"] = r52._nearest(candidate[source], pool)
            val_candidates.append(candidate)
            shared = (float(val_base_accepted[index]), float(val_qwen_mean[index] - 0.5), float(len(normalize_text(val_texts[sample_id]["qwen_hot"]))))
            val_features.append([r52._candidate_features(candidate, source, val_r47_source[index], pool, val_audio[sample_id], shared) for source in r52.SOURCES])
        scores = r52._pair_scores(model, np.asarray(val_features, dtype=np.float32))
        for index in range(len(val_ids)):
            if not val_r47_accepted[index]:
                r52_text_votes[index].append("")
                continue
            current_index = r52.SOURCES.index(val_r47_source[index])
            best_index = int(np.argmax(scores[index]))
            use_best = scores[index, best_index] - scores[index, current_index] > R52_MARGIN
            source = r52.SOURCES[best_index] if use_best else val_r47_source[index]
            r52_text_votes[index].append(val_candidates[index][source])
        print(json.dumps({"stage": "r52", "fold": held_fold, "pair_matrix_mb": round(pair_x.nbytes / 1_000_000, 2)}))
        del model, pair_x, pair_y, pair_w, train_features_array, target_array, scores, val_features
        gc.collect()
    val_r52_text = [_vote_text(r52_text_votes[index], val_r47_text[index]) if val_r47_accepted[index] else "" for index in range(len(val_ids))]

    # R65 FireRed specialist.
    r65_votes = np.zeros((FOLDS, len(val_ids)), dtype=np.bool_)
    original_r65_sources = (*BASE_SOURCES, "qwen_hot", "qwen_nohot")
    r65.RAW_SOURCES = original_r65_sources
    for held_fold in range(FOLDS):
        train = [index for index in range(len(dev_ids)) if folds[index] != held_fold and positive[index]]
        pool_pairs = [(normalize_text(str(labels[dev_ids[index]])), groups[index]) for index in train]
        xtrain, target, weights = [], [], []
        counts = Counter(groups[index] for index in train)
        for index in train:
            sample_id = dev_ids[index]
            prototypes = tuple(sorted({value for value, group in pool_pairs if group != groups[index] and value}))
            xtrain.append(r65._features(dev_texts[sample_id], prototypes, dev_audio[sample_id], atlas[index]))
            ref = str(labels[sample_id])
            old = min(cer_stats(ref, dev_texts[sample_id][source]).errors for source in original_r65_sources)
            gain = old - cer_stats(ref, dev_texts[sample_id]["firered"]).errors
            target.append(int(gain > 0))
            weights.append((1.0 + max(0, gain)) / counts[groups[index]])
        pool = tuple(sorted({value for value, _group in pool_pairs}))
        synthetic = [
            {"baseline_accepted": bool(val_base_accepted[index]), "qwen_score": float(val_qwen_mean[index]), "qwen_threshold": 0.5, "qwen_normalized_length": len(normalize_text(val_texts[sample_id]["qwen_hot"])), "has_number": False, "multi_action": False}
            for index, sample_id in enumerate(val_ids)
        ]
        xval = np.asarray([r65._features(val_texts[sample_id], pool, val_audio[sample_id], synthetic[index]) for index, sample_id in enumerate(val_ids)], dtype=np.float32)
        model = ExtraTreesClassifier(n_estimators=240, min_samples_leaf=3, max_features=0.8, class_weight="balanced", random_state=20260908 + held_fold, n_jobs=1)
        model.fit(np.asarray(xtrain, dtype=np.float32), np.asarray(target, dtype=np.int8), sample_weight=np.asarray(weights, dtype=np.float32))
        score = model.predict_proba(xval)[:, list(model.classes_).index(1)]
        r65_votes[held_fold] = val_r47_accepted & (score >= R65_THRESHOLD)
        print(json.dumps({"stage": "r65", "fold": held_fold, "selected": int(r65_votes[held_fold].sum())}))
        del model, xtrain, xval
        gc.collect()
    val_r65_fire = r65_votes.sum(axis=0) >= 3
    val_r65_text = [val_texts[sample_id]["firered"] if val_r65_fire[index] else val_r52_text[index] for index, sample_id in enumerate(val_ids)]

    # R66 acceptance rescue with the original ten-source frozen feature family.
    r66_sources = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25", "firered")
    r57.SOURCES = r66_sources
    r66_votes = np.zeros((FOLDS, len(val_ids)), dtype=np.bool_)
    for held_fold in range(FOLDS):
        train = [index for index in range(len(dev_ids)) if folds[index] != held_fold]
        pool_pairs = [(normalize_text(str(labels[dev_ids[index]])), groups[index]) for index in train if positive[index]]
        counts = Counter(groups[index] for index in train)
        xtrain, weights = [], []
        for index in train:
            prototypes = tuple(sorted({value for value, group in pool_pairs if group != groups[index] and value}))
            xtrain.append(r57._features(dev_texts[dev_ids[index]], prototypes, dev_audio[dev_ids[index]], atlas[index]))
            weights.append(1.0 / counts[groups[index]])
        pool = tuple(sorted({value for value, _group in pool_pairs}))
        synthetic = [
            {"baseline_accepted": bool(val_base_accepted[index]), "baseline_action": val_base_action[index], "qwen_guard": bool(normalize_text(val_texts[sample_id]["qwen_hot"])), "qwen_score": float(val_qwen_mean[index]), "qwen_threshold": 0.5, "qwen_normalized_length": len(normalize_text(val_texts[sample_id]["qwen_hot"]))}
            for index, sample_id in enumerate(val_ids)
        ]
        xval = np.asarray([r57._features(val_texts[sample_id], pool, val_audio[sample_id], synthetic[index]) for index, sample_id in enumerate(val_ids)], dtype=np.float32)
        model = r57._model(r57.CONFIGS[3], 20260909 + 300 + held_fold)
        model.fit(np.asarray(xtrain, dtype=np.float32), positive[train].astype(np.int8), sample_weight=np.asarray(weights, dtype=np.float32))
        score = model.predict_proba(xval)[:, list(model.classes_).index(1)]
        r66_votes[held_fold] = (~val_r47_accepted) & (score > R66_THRESHOLD)
        print(json.dumps({"stage": "r66", "fold": held_fold, "rescued": int(r66_votes[held_fold].sum())}))
        del model, xtrain, xval
        gc.collect()
    val_rescued = r66_votes.sum(axis=0) >= 3
    val_r68_accepted = val_r47_accepted | val_rescued

    # R67 ranker supplies text only for R66-rescued rows.
    r52.SOURCES = r63.SOURCES
    r52.PROTOTYPE_SOURCES = r63.PROTOTYPE_SOURCES
    r67_text_votes: list[list[str]] = [[] for _ in val_ids]
    for held_fold in range(FOLDS):
        train = [index for index in range(len(dev_ids)) if folds[index] != held_fold and positive[index]]
        pool_pairs = [(normalize_text(str(labels[dev_ids[index]])), groups[index]) for index in train]
        train_features, train_targets = [], []
        for index in train:
            sample_id = dev_ids[index]
            prototypes = tuple(sorted({value for value, group in pool_pairs if group != groups[index] and value}))
            candidate = {source: dev_texts[sample_id][source] for source in (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "firered")}
            for source in r63.PROTOTYPE_BASES:
                candidate[f"prototype_{source}"] = r52._nearest(candidate[source], prototypes)
            current_source = "qwen_hot" if bool(atlas[index]["qwen_selected"]) else str(atlas[index]["baseline_action"])
            shared = (float(atlas[index]["baseline_accepted"]), float(atlas[index]["qwen_score"] - atlas[index]["qwen_threshold"]), float(atlas[index]["qwen_normalized_length"]))
            train_features.append([r52._candidate_features(candidate, source, current_source, prototypes, dev_audio[sample_id], shared) for source in r63.SOURCES])
            ref = str(labels[sample_id])
            train_targets.append([min(30.0, float(cer_stats(ref, candidate[source]).errors)) for source in r63.SOURCES])
        feature_array = np.asarray(train_features, dtype=np.float32)
        target_array = np.asarray(train_targets, dtype=np.float32)
        counts = Counter(groups[index] for index in train)
        weights = np.asarray([1.0 / counts[groups[index]] for index in train], dtype=np.float32)
        pair_x, pair_y, pair_w = r52._pair_matrix(feature_array, target_array, weights)
        model = ExtraTreesClassifier(n_estimators=140, min_samples_leaf=8, max_features=0.8, class_weight="balanced", random_state=20260906 + held_fold, n_jobs=1)
        model.fit(pair_x, pair_y, sample_weight=pair_w)
        pool = tuple(sorted({value for value, _group in pool_pairs}))
        val_features, candidates = [], []
        for index, sample_id in enumerate(val_ids):
            candidate = {source: val_texts[sample_id][source] for source in (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "firered")}
            for source in r63.PROTOTYPE_BASES:
                candidate[f"prototype_{source}"] = r52._nearest(candidate[source], pool)
            candidates.append(candidate)
            shared = (float(val_base_accepted[index]), float(val_qwen_mean[index] - 0.5), float(len(normalize_text(val_texts[sample_id]["qwen_hot"]))))
            val_features.append([r52._candidate_features(candidate, source, val_r47_source[index], pool, val_audio[sample_id], shared) for source in r63.SOURCES])
        scores = r52._pair_scores(model, np.asarray(val_features, dtype=np.float32))
        for index in range(len(val_ids)):
            best = int(np.argmax(scores[index]))
            r67_text_votes[index].append(candidates[index][r63.SOURCES[best]])
        print(json.dumps({"stage": "r67", "fold": held_fold, "pair_matrix_mb": round(pair_x.nbytes / 1_000_000, 2)}))
        del model, pair_x, pair_y, pair_w, feature_array, target_array, scores, val_features
        gc.collect()
    val_r68_text = [
        _vote_text(r67_text_votes[index], val_texts[sample_id]["firered"]) if val_rescued[index]
        else val_r65_text[index] if val_r68_accepted[index] else ""
        for index, sample_id in enumerate(val_ids)
    ]

    # R83: five fold-specific frozen config0/config6 gates, then majority vote.
    r83_dev = {str(row["id"]): row for row in _read_jsonl(args.dev_r83_decisions)}
    existing_sources = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25", "fire_red", "whisper_corrected")
    r65.RAW_SOURCES = existing_sources
    r83_votes = np.zeros((FOLDS, len(val_ids)), dtype=np.bool_)
    r83_cls_scores = np.zeros((FOLDS, len(val_ids)), dtype=np.float64)
    r83_reg_scores = np.zeros((FOLDS, len(val_ids)), dtype=np.float64)
    for held_fold in range(FOLDS):
        train = [index for index in range(len(dev_ids)) if folds[index] != held_fold and positive[index]]
        pool_pairs = [(normalize_text(str(labels[dev_ids[index]])), groups[index]) for index in train]
        counts = Counter(groups[index] for index in train)
        xtrain, yclass, ygain, cweights, rweights = [], [], [], [], []
        for index in train:
            sample_id = dev_ids[index]
            prototypes = tuple(sorted({value for value, group in pool_pairs if group != groups[index] and value}))
            feature_texts = dict(dev_texts[sample_id]); feature_texts["fire_red"] = feature_texts["firered"]; feature_texts["firered"] = feature_texts["funasr_hot50"]
            xtrain.append(r65._features(feature_texts, prototypes, dev_audio[sample_id], atlas[index]))
            ref = str(labels[sample_id])
            old = min(cer_stats(ref, feature_texts[source]).errors for source in existing_sources)
            gain = old - cer_stats(ref, feature_texts["funasr_hot50"]).errors
            yclass.append(int(gain > 0)); ygain.append(float(np.clip(gain, -30, 30)))
            cweights.append((1.0 + max(0, gain)) / counts[groups[index]])
            rweights.append(1.0 / counts[groups[index]])
        pool = tuple(sorted({value for value, _group in pool_pairs}))
        synthetic = [
            {"baseline_accepted": bool(val_base_accepted[index]), "qwen_score": float(val_qwen_mean[index]), "qwen_threshold": 0.5, "qwen_normalized_length": len(normalize_text(val_texts[sample_id]["qwen_hot"])), "has_number": False, "multi_action": False}
            for index, sample_id in enumerate(val_ids)
        ]
        xval = []
        for index, sample_id in enumerate(val_ids):
            feature_texts = dict(val_texts[sample_id]); feature_texts["fire_red"] = feature_texts["firered"]; feature_texts["firered"] = feature_texts["funasr_hot50"]
            xval.append(r65._features(feature_texts, pool, val_audio[sample_id], synthetic[index]))
        xtrain_array = np.asarray(xtrain, dtype=np.float32); xval_array = np.asarray(xval, dtype=np.float32)
        classifier = r75._model(r75.CONFIGS[0], 20260912 + held_fold)
        classifier.fit(xtrain_array, np.asarray(yclass, dtype=np.int8), sample_weight=np.asarray(cweights, dtype=np.float32))
        cls_score = classifier.predict_proba(xval_array)[:, list(classifier.classes_).index(1)]
        del classifier
        regressor = r75._model(r75.CONFIGS[6], 20260912 + 600 + held_fold)
        regressor.fit(xtrain_array, np.asarray(ygain, dtype=np.float32), sample_weight=np.asarray(rweights, dtype=np.float32))
        reg_score = regressor.predict(xval_array)
        r83_cls_scores[held_fold] = cls_score; r83_reg_scores[held_fold] = reg_score
        r83_votes[held_fold] = val_r68_accepted & ((cls_score >= R83_CLASSIFIER_THRESHOLD) | (reg_score >= R83_REGRESSOR_THRESHOLD))
        print(json.dumps({"stage": "r83", "fold": held_fold, "selected": int(r83_votes[held_fold].sum())}))
        del regressor, xtrain_array, xval_array, xtrain, xval
        gc.collect()
    val_r83_selected = r83_votes.sum(axis=0) >= 3
    val_r83_text = [val_texts[sample_id]["funasr_hot50"] if val_r83_selected[index] else val_r68_text[index] for index, sample_id in enumerate(val_ids)]

    # R89: seven paired-score models per fold, held-fold empirical CDF, majority vote.
    r87_rows = {str(row["id"]): row for row in _read_jsonl(args.dev_r87_decisions)}
    if set(r83_dev) != set(dev_ids) or set(r87_rows) != set(dev_ids):
        raise ValueError("R83/R87 development decision coverage mismatch")
    cap_existing = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25", "fire_red", "whisper_corrected", "funasr_hot50")
    r65.RAW_SOURCES = cap_existing
    r89_votes = np.zeros((FOLDS, len(val_ids)), dtype=np.bool_)
    r89_medians = np.zeros((FOLDS, len(val_ids)), dtype=np.float64)
    for held_fold in range(FOLDS):
        train = [index for index in range(len(dev_ids)) if folds[index] != held_fold and positive[index]]
        pool_pairs = [(normalize_text(str(labels[dev_ids[index]])), groups[index]) for index in train]
        counts = Counter(groups[index] for index in train)
        xtrain, yclass, ygain, cweights, rweights = [], [], [], [], []
        for index in train:
            sample_id = dev_ids[index]
            prototypes = tuple(sorted({value for value, group in pool_pairs if group != groups[index] and value}))
            feature_texts = dict(dev_texts[sample_id]); feature_texts["fire_red"] = feature_texts["firered"]
            cap_texts = dict(feature_texts); cap_texts["firered"] = cap_texts["funasr_cap25"]
            base_texts = dict(feature_texts); base_texts["firered"] = str(r83_dev[sample_id]["selected_text"])
            cap_features = r65._features(cap_texts, prototypes, dev_audio[sample_id], atlas[index])
            base_features = r65._features(base_texts, prototypes, dev_audio[sample_id], atlas[index])
            pair_features = [left - right for left, right in zip(cap_features, base_features)]
            xtrain.append([*cap_features, *base_features, *pair_features, *r84._extra_features(feature_texts, r83_dev[sample_id])])
            ref = str(labels[sample_id])
            gain = cer_stats(ref, str(r83_dev[sample_id]["selected_text"])).errors - cer_stats(ref, feature_texts["funasr_cap25"]).errors
            yclass.append(int(gain > 0)); ygain.append(float(np.clip(gain, -30, 30)))
            cweights.append((1.0 + max(0, gain)) / counts[groups[index]])
            rweights.append(1.0 / counts[groups[index]])
        pool = tuple(sorted({value for value, _group in pool_pairs}))
        xval = []
        for index, sample_id in enumerate(val_ids):
            feature_texts = dict(val_texts[sample_id]); feature_texts["fire_red"] = feature_texts["firered"]
            fold_base_text = feature_texts["funasr_hot50"] if r83_votes[held_fold, index] else val_r68_text[index]
            base_row = {"selected_text": fold_base_text, "classifier_score": float(r83_cls_scores[held_fold, index]), "regressor_score": float(r83_reg_scores[held_fold, index]), "funasr_selected": bool(r83_votes[held_fold, index])}
            cap_texts = dict(feature_texts); cap_texts["firered"] = cap_texts["funasr_cap25"]
            base_texts = dict(feature_texts); base_texts["firered"] = fold_base_text
            cap_features = r65._features(cap_texts, pool, val_audio[sample_id], {"baseline_accepted": bool(val_base_accepted[index]), "qwen_score": float(val_qwen_mean[index]), "qwen_threshold": 0.5, "qwen_normalized_length": len(normalize_text(val_texts[sample_id]["qwen_hot"])), "has_number": False, "multi_action": False})
            base_features = r65._features(base_texts, pool, val_audio[sample_id], {"baseline_accepted": bool(val_base_accepted[index]), "qwen_score": float(val_qwen_mean[index]), "qwen_threshold": 0.5, "qwen_normalized_length": len(normalize_text(val_texts[sample_id]["qwen_hot"])), "has_number": False, "multi_action": False})
            xval.append([*cap_features, *base_features, *[left - right for left, right in zip(cap_features, base_features)], *r84._extra_features(feature_texts, base_row)])
        xtrain_array = np.asarray(xtrain, dtype=np.float32); xval_array = np.asarray(xval, dtype=np.float32)
        fold_scores = np.zeros((len(val_ids), 7), dtype=np.float64)
        for config_index, config in enumerate(r75.CONFIGS):
            model = r75._model(config, 20260914 + config_index * 100 + held_fold)
            if str(config["kind"]).endswith("_reg"):
                model.fit(xtrain_array, np.asarray(ygain, dtype=np.float32), sample_weight=np.asarray(rweights, dtype=np.float32))
                fold_scores[:, config_index] = model.predict(xval_array)
            else:
                model.fit(xtrain_array, np.asarray(yclass, dtype=np.int8), sample_weight=np.asarray(cweights, dtype=np.float32))
                fold_scores[:, config_index] = model.predict_proba(xval_array)[:, list(model.classes_).index(1)]
            del model
            gc.collect()
        held_ids = [dev_ids[index] for index in range(len(dev_ids)) if folds[index] == held_fold]
        eligible_held = [
            sample_id for sample_id in held_ids
            if bool(r83_dev[sample_id]["accepted"])
            and normalize_text(dev_texts[sample_id]["funasr_cap25"]) != normalize_text(str(r83_dev[sample_id]["selected_text"]))
        ]
        references = np.asarray([r87_rows[sample_id]["scores_by_config"] for sample_id in eligible_held], dtype=np.float64)
        if references.shape[1:] != (7,) or len(references) < 2:
            raise ValueError("insufficient held-fold R87 calibration scores")
        percentiles = np.asarray([
            [_cdf_percentile(references[:, column], fold_scores[index, column]) for column in range(7)]
            for index in range(len(val_ids))
        ], dtype=np.float64)
        median = np.median(percentiles, axis=1)
        eligible_val = val_r68_accepted & np.asarray([normalize_text(val_texts[sample_id]["funasr_cap25"]) != normalize_text(val_r83_text[index]) for index, sample_id in enumerate(val_ids)])
        r89_medians[held_fold] = median
        r89_votes[held_fold] = eligible_val & (median >= R89_RANK_THRESHOLD)
        print(json.dumps({"stage": "r89", "fold": held_fold, "calibration_rows": len(references), "selected": int(r89_votes[held_fold].sum())}))
        del xtrain_array, xval_array, xtrain, xval, fold_scores, percentiles
        gc.collect()
    val_r89_selected = r89_votes.sum(axis=0) >= 3
    final_texts = [val_texts[sample_id]["funasr_cap25"] if val_r89_selected[index] else val_r83_text[index] for index, sample_id in enumerate(val_ids)]
    final_texts = [text if val_r68_accepted[index] else "" for index, text in enumerate(final_texts)]

    predictions = [
        {
            "id": sample_id,
            "accepted": bool(val_r68_accepted[index]),
            "recognition_text": final_texts[index],
            "base_action": val_base_action[index],
            "qwen_selected": bool(val_qwen_selected[index]),
            "r65_firered_selected": bool(val_r65_fire[index]),
            "r66_rescued": bool(val_rescued[index]),
            "r83_hot50_selected": bool(val_r83_selected[index]),
            "r89_cap25_selected": bool(val_r89_selected[index]),
            "r83_votes": int(r83_votes[:, index].sum()),
            "r89_votes": int(r89_votes[:, index].sum()),
            "r89_fold_median_percentiles": [float(value) for value in r89_medians[:, index]],
        }
        for index, sample_id in enumerate(val_ids)
    ]
    _write_new(args.predictions, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions))
    provenance_paths = [
        args.freeze_manifest, args.authorization, args.dev_labels, args.atlas_rows, args.canonical,
        args.selection, args.validation_base, args.dev_qwen_hot, args.dev_qwen_nohot,
        args.dev_qwen_cap25, args.dev_firered, args.dev_whisper_corrected,
        args.dev_nano_hot50, args.dev_nano_cap25, args.val_qwen_hot, args.val_qwen_nohot,
        args.val_qwen_cap25, args.val_firered, args.val_whisper_corrected,
        args.val_nano_hot50, args.val_nano_cap25, args.dev_r83_decisions, args.dev_r87_decisions,
    ]
    attestation = {
        "artifact_kind": "r92_r89_validation_prelabel_prediction_freeze",
        "schema_version": "v1",
        "validation_labels_opened": False,
        "validation_groups_used": False,
        "validation_evaluations_used": 0,
        "row_count": len(predictions),
        "accepted_count": int(val_r68_accepted.sum()),
        "qwen_selected_count": int(val_qwen_selected.sum()),
        "r65_firered_selected_count": int(val_r65_fire.sum()),
        "r66_rescued_count": int(val_rescued.sum()),
        "r83_hot50_selected_count": int(val_r83_selected.sum()),
        "r89_cap25_selected_count": int(val_r89_selected.sum()),
        "predictions_path": str(args.predictions),
        "predictions_sha256": _sha(args.predictions),
        "frozen_thresholds": {"r52_margin": R52_MARGIN, "r65": R65_THRESHOLD, "r66": R66_THRESHOLD, "r83_classifier": R83_CLASSIFIER_THRESHOLD, "r83_regressor": R83_REGRESSOR_THRESHOLD, "r89_rank": R89_RANK_THRESHOLD},
        "resource_policy": "CPU only; sklearn n_jobs=1; one fold-stage model resident at a time",
        "provenance": {str(path): _sha(path) for path in provenance_paths},
        "historical_artifact_incident": "Before authorization, two lines of historical prediction files and one historical result were displayed during inventory. No validation label file was opened; no displayed content was used to alter the frozen thresholds or post-authorization prediction rule.",
    }
    _write_new(args.attestation, json.dumps(attestation, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"stage": "prelabel_freeze_complete", "predictions_sha256": attestation["predictions_sha256"], "accepted": attestation["accepted_count"], "r83": attestation["r83_hot50_selected_count"], "r89": attestation["r89_cap25_selected_count"]}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "freeze_manifest", "authorization", "dev_labels", "atlas_rows", "canonical", "selection", "validation_base",
        "dev_qwen_hot", "dev_qwen_nohot", "dev_qwen_cap25", "dev_firered", "dev_whisper_corrected", "dev_nano_hot50", "dev_nano_cap25",
        "val_qwen_hot", "val_qwen_nohot", "val_qwen_cap25", "val_firered", "val_whisper_corrected", "val_nano_hot50", "val_nano_cap25",
        "dev_r83_decisions", "dev_r87_decisions", "predictions", "attestation",
    ):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
