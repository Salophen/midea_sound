"""Nested group-OOF joint candidate utility selector for R93.

The sealed R92 validation set is intentionally not an input.  Model family and
switch threshold are selected inside each outer training partition, then applied
once to that partition's held fold.  Empty final text is converted to reject.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import ExtraTreesRegressor


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import _metrics, _sha
from xh202615.metrics import cer_stats
from xh202615.r93_safety import reject_empty_accepted_texts
from xh202615.text import normalize_text


RAW_SOURCES = ("r3", "primary", "energy", "tse", "sensevoice", "whisper")
DECODE_SOURCES = (
    "qwen_hot", "qwen_nohot", "qwen_cap25", "firered",
    "whisper_corrected", "funasr_hot50", "funasr_cap25",
)
CANDIDATE_SOURCES = (*RAW_SOURCES, *DECODE_SOURCES)
MODEL_SOURCES = ("retain", *CANDIDATE_SOURCES)
CONFIGS = (
    {"min_samples_leaf": 8, "max_features": 0.7},
    {"min_samples_leaf": 16, "max_features": 0.7},
    {"min_samples_leaf": 24, "max_features": 1.0},
)
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def _sim(left: str, right: str) -> float:
    return float(Levenshtein.normalized_similarity(left, right))


def _finite(value: object) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if np.isfinite(result) else 0.0


FEATURE_NAMES = (
    *(f"source={source}" for source in MODEL_SOURCES),
    "candidate_length", "retain_length", "length_delta", "length_ratio",
    "candidate_nonempty", "same_as_retain", "similarity_to_retain",
    "exact_agreement_count", "similarity_mean", "similarity_max",
    "similarity_min", "similarity_std", "candidate_cjk_ratio",
    "candidate_ascii_ratio", "candidate_has_digit", "candidate_unique_ratio",
    "candidate_count", "candidate_unique_count", "candidate_length_mean",
    "candidate_length_std", "presence_score", "enhanced_cosine",
    "mixture_cosine", "max_cosine", "latency_seconds",
    "r83_classifier_score", "r83_regressor_score", "r89_median_rank",
    "r83_selected", "r89_selected",
)


def _candidate_feature(
    source: str,
    candidate: str,
    retain: str,
    candidates: dict[str, str],
    audio: dict,
    r83: dict,
    r89: dict,
) -> list[float]:
    norm = normalize_text(candidate)
    retain_norm = normalize_text(retain)
    norms = [normalize_text(candidates[name]) for name in CANDIDATE_SOURCES]
    nonempty_norms = [value for value in norms if value]
    similarities = [_sim(norm, value) for value in nonempty_norms] if norm and nonempty_norms else [0.0]
    counts = Counter(norms)
    cjk = sum("\u4e00" <= char <= "\u9fff" for char in norm)
    ascii_letters = sum(char.isascii() and char.isalpha() for char in norm)
    lengths = [len(value) for value in nonempty_norms] or [0]
    return [
        *[float(source == name) for name in MODEL_SOURCES],
        float(len(norm)), float(len(retain_norm)), float(len(norm) - len(retain_norm)),
        float(len(norm) / max(1, len(retain_norm))), float(bool(norm)),
        float(norm == retain_norm), _sim(norm, retain_norm) if norm and retain_norm else 0.0,
        float(counts[norm]), float(np.mean(similarities)), float(np.max(similarities)),
        float(np.min(similarities)), float(np.std(similarities)),
        float(cjk / max(1, len(norm))), float(ascii_letters / max(1, len(norm))),
        float(any(char.isdigit() for char in norm)),
        float(len(set(norm)) / max(1, len(norm))), float(len(nonempty_norms)),
        float(len(set(nonempty_norms))), float(np.mean(lengths)), float(np.std(lengths)),
        _finite(audio.get("presence_score")), _finite(audio.get("enhanced_cosine")),
        _finite(audio.get("mixture_cosine")), _finite(audio.get("max_cosine")),
        _finite(audio.get("latency_ms")) / 1000.0,
        _finite(r83.get("classifier_score")), _finite(r83.get("regressor_score")),
        _finite(r89.get("median_rank")), float(bool(r83.get("funasr_selected"))),
        float(bool(r89.get("cap25_selected"))),
    ]


def _fit_predict(
    features: np.ndarray,
    targets: np.ndarray,
    eligible: np.ndarray,
    folds: np.ndarray,
    groups: list[str],
    train_indexes: list[int],
    predict_indexes: list[int],
    config: dict,
    seed: int,
) -> np.ndarray:
    train_rows = [index for index in train_indexes if np.isfinite(targets[index]).any()]
    train_mask = np.zeros_like(eligible, dtype=np.bool_)
    train_mask[train_rows] = eligible[train_rows] & np.isfinite(targets[train_rows])
    xtrain = features[train_mask]
    ytrain = targets[train_mask]
    group_counts = Counter(groups[index] for index in train_rows)
    weights = np.zeros_like(targets, dtype=np.float64)
    for index in train_rows:
        count = max(1, int(eligible[index].sum()))
        weights[index, eligible[index]] = 1.0 / (group_counts[groups[index]] * count)
    model = ExtraTreesRegressor(
        n_estimators=120,
        min_samples_leaf=int(config["min_samples_leaf"]),
        max_features=float(config["max_features"]),
        random_state=seed,
        n_jobs=1,
    )
    model.fit(xtrain, ytrain, sample_weight=weights[train_mask])
    scores = model.predict(features[predict_indexes].reshape(-1, features.shape[-1]))
    return scores.reshape(len(predict_indexes), len(MODEL_SOURCES))


def _apply_scores(
    indexes: list[int],
    scores: np.ndarray,
    threshold: float,
    texts: list[dict[str, str]],
    targets: np.ndarray,
    accepted: np.ndarray,
) -> tuple[list[str], list[str], np.ndarray]:
    selected_sources: list[str] = []
    selected_texts: list[str] = []
    gains = np.zeros(len(indexes), dtype=np.int32)
    for offset, index in enumerate(indexes):
        retain = texts[index]["retain"]
        source = "retain"
        if accepted[index]:
            ordered = np.argsort(scores[offset], kind="mergesort")[::-1]
            for candidate_index in ordered:
                candidate_source = MODEL_SOURCES[int(candidate_index)]
                candidate_text = texts[index][candidate_source]
                if not normalize_text(candidate_text):
                    continue
                if candidate_source == "retain":
                    break
                if normalize_text(candidate_text) == normalize_text(retain):
                    continue
                if float(scores[offset, candidate_index]) > threshold:
                    source = candidate_source
                break
        text = texts[index][source] if accepted[index] else ""
        selected_sources.append(source)
        selected_texts.append(text)
        source_index = MODEL_SOURCES.index(source)
        if np.isfinite(targets[index, source_index]):
            gains[offset] = int(targets[index, source_index])
    return selected_sources, selected_texts, gains


def _strategy_report(gains: np.ndarray, sources: list[str], groups: list[str]) -> dict:
    changed = np.asarray([source != "retain" for source in sources], dtype=np.bool_)
    selected = gains[changed]
    return {
        "net_character_gain": int(gains.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains, groups)),
        "changed": int(changed.sum()),
        "helpful": int((selected > 0).sum()),
        "harmful": int((selected < 0).sum()),
        "ties": int((selected == 0).sum()),
    }


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R93 paths must remain inside the current project")
    if any(value.exists() for value in (args.output, args.decisions_output, args.utility_output)):
        raise FileExistsError("R93 artifacts are append-only")
    if "private" not in args.utility_output.parts:
        raise ValueError("label-aware utility rows must be written below a private directory")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    ids = [str(row["id"]) for row in rows]
    canonical = {str(row["id"]): row for row in _read_jsonl(args.canonical)}
    r83 = {str(row["id"]): row for row in _read_jsonl(args.r83_decisions)}
    r89 = {str(row["id"]): row for row in _read_jsonl(args.r89_decisions)}
    decodes = {
        source: {str(row["id"]): str(row.get("text", "")) for row in _read_jsonl(getattr(args, source))}
        for source in DECODE_SOURCES
    }
    candidate_bundle = None
    if args.candidate_bundle is not None:
        candidate_bundle = {
            str(row["id"]): {source: str(row["texts"].get(source, "")) for source in CANDIDATE_SOURCES}
            for row in _read_jsonl(args.candidate_bundle)
        }
    expected = set(ids)
    if any(set(value) != expected for value in (labels, r83, r89, *decodes.values())):
        raise ValueError("R93 inputs must exactly cover combined development IDs")
    if not expected.issubset(canonical):
        raise ValueError("canonical input misses development IDs")
    if candidate_bundle is not None and set(candidate_bundle) != expected:
        raise ValueError("candidate bundle must exactly cover development IDs")

    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    groups = [str(row["group"]) for row in rows]
    accepted = np.asarray([bool(r89[sample_id]["accepted"]) for sample_id in ids], dtype=np.bool_)
    texts: list[dict[str, str]] = []
    features = np.zeros((len(rows), len(MODEL_SOURCES), len(FEATURE_NAMES)), dtype=np.float32)
    targets = np.full((len(rows), len(MODEL_SOURCES)), np.nan, dtype=np.float32)
    eligible = np.zeros((len(rows), len(MODEL_SOURCES)), dtype=np.bool_)
    utility_rows = []
    for index, sample_id in enumerate(ids):
        source_texts = {source: str(canonical[sample_id].get(f"{source}_text", "")) for source in RAW_SOURCES}
        source_texts.update({source: decodes[source][sample_id] for source in DECODE_SOURCES})
        if candidate_bundle is not None:
            source_texts = candidate_bundle[sample_id]
        retain = str(r89[sample_id].get("selected_text", ""))
        all_texts = {"retain": retain, **source_texts}
        texts.append(all_texts)
        reference = labels[sample_id]
        retain_error = None if reference is None else cer_stats(str(reference), retain).errors
        for source_index, source in enumerate(MODEL_SOURCES):
            candidate = all_texts[source]
            features[index, source_index] = _candidate_feature(
                source, candidate, retain, source_texts,
                dict(canonical[sample_id].get("audio_features", {})), r83[sample_id], r89[sample_id],
            )
            eligible[index, source_index] = bool(normalize_text(candidate))
            gain = None if retain_error is None else retain_error - cer_stats(str(reference), candidate).errors
            if gain is not None and accepted[index]:
                targets[index, source_index] = float(np.clip(gain, -30, 30))
            utility_rows.append({
                "id": sample_id, "fold": int(folds[index]), "group": groups[index],
                "accepted": bool(accepted[index]), "positive": reference is not None,
                "source": source, "candidate_text": candidate,
                "candidate_nonempty": bool(eligible[index, source_index]),
                "same_as_retain": normalize_text(candidate) == normalize_text(retain),
                "gain_chars": None if gain is None else int(gain),
                "features": [float(value) for value in features[index, source_index]],
            })

    outer_sources = ["retain"] * len(rows)
    outer_texts = [str(r89[sample_id].get("selected_text", "")) for sample_id in ids]
    outer_gains = np.zeros(len(rows), dtype=np.int32)
    fold_reports = []
    unique_folds = sorted(set(int(value) for value in folds))
    for outer_fold in unique_folds:
        outer_train = [index for index in range(len(rows)) if folds[index] != outer_fold and accepted[index] and labels[ids[index]] is not None]
        outer_held = [index for index in range(len(rows)) if folds[index] == outer_fold]
        inner_folds = [fold for fold in unique_folds if fold != outer_fold]
        candidates = []
        for config_index, config in enumerate(CONFIGS):
            inner_scores = np.full((len(rows), len(MODEL_SOURCES)), np.nan, dtype=np.float64)
            for inner_fold in inner_folds:
                train_indexes = [index for index in outer_train if folds[index] != inner_fold]
                held_indexes = [index for index in outer_train if folds[index] == inner_fold]
                inner_scores[held_indexes] = _fit_predict(
                    features, targets, eligible, folds, groups, train_indexes, held_indexes,
                    config, 20260930 + outer_fold * 1000 + config_index * 100 + inner_fold,
                )
            for threshold in THRESHOLDS:
                sources, _selected_texts, gains = _apply_scores(
                    outer_train, inner_scores[outer_train], threshold, texts, targets, accepted,
                )
                report = _strategy_report(gains, sources, [groups[index] for index in outer_train])
                candidates.append({"config_index": config_index, "config": config, "threshold": threshold, **report})
        viable = [item for item in candidates if item["group_bootstrap_net_gain_p05"] > 0]
        if viable:
            selected = max(
                viable,
                key=lambda item: (
                    item["group_bootstrap_net_gain_p05"], item["net_character_gain"],
                    -item["harmful"], -item["changed"], item["threshold"],
                ),
            )
            config = CONFIGS[int(selected["config_index"])]
            scores = _fit_predict(
                features, targets, eligible, folds, groups, outer_train, outer_held,
                config, 20261030 + outer_fold,
            )
            sources, selected_texts, gains = _apply_scores(
                outer_held, scores, float(selected["threshold"]), texts, targets, accepted,
            )
        else:
            selected = {"config_index": None, "config": None, "threshold": None,
                        "net_character_gain": 0, "group_bootstrap_net_gain_p05": 0.0,
                        "changed": 0, "helpful": 0, "harmful": 0, "ties": 0}
            sources = ["retain"] * len(outer_held)
            selected_texts = [texts[index]["retain"] if accepted[index] else "" for index in outer_held]
            gains = np.zeros(len(outer_held), dtype=np.int32)
        for offset, index in enumerate(outer_held):
            outer_sources[index] = sources[offset]
            outer_texts[index] = selected_texts[offset]
            outer_gains[index] = gains[offset]
        fold_reports.append({
            "outer_fold": outer_fold, "train_rows": len(outer_train), "held_rows": len(outer_held),
            "inner_selected": selected,
            "outer_realized": _strategy_report(gains, sources, [groups[index] for index in outer_held]),
        })

    baseline_texts = [str(r89[sample_id].get("selected_text", "")) for sample_id in ids]
    baseline = _metrics(rows, labels, accepted.tolist(), baseline_texts)
    safe_values, empty_count = reject_empty_accepted_texts(accepted.tolist(), outer_texts)
    safe_accepted = np.asarray(safe_values, dtype=np.bool_)
    empty_to_reject = accepted & ~safe_accepted
    outer_texts = [text if safe_accepted[index] else "" for index, text in enumerate(outer_texts)]
    final = _metrics(rows, labels, safe_accepted.tolist(), outer_texts)
    changed_gains = outer_gains[np.asarray([source != "retain" for source in outer_sources])]
    report = {
        **final,
        "net_character_gain_vs_r89": int(baseline["errors"] - final["errors"]),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(outer_gains, groups)),
        "changed": int(sum(source != "retain" for source in outer_sources)),
        "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()),
        "ties": int((changed_gains == 0).sum()),
        "empty_text_to_reject": int(empty_count),
    }
    decisions = [
        {
            "id": sample_id, "fold": int(folds[index]), "group": groups[index],
            "accepted": bool(safe_accepted[index]), "positive": labels[sample_id] is not None,
            "selected_source": outer_sources[index], "selected_text": outer_texts[index],
            "gain": None if labels[sample_id] is None else int(outer_gains[index]),
        }
        for index, sample_id in enumerate(ids)
    ]
    payload = {
        "artifact_kind": "r93_nested_joint_candidate_utility_oof", "schema_version": "v1",
        "decision": "PROCEED" if report["overall"] > baseline["overall"] and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "protocol": "selector-nested five outer folds over previously cross-fitted candidate artifacts; config and threshold selected by four-fold inner group OOF",
        "baseline": baseline, "report": report, "fold_reports": fold_reports,
        "candidate_sources": MODEL_SOURCES, "feature_schema": FEATURE_NAMES,
        "configs": CONFIGS, "thresholds": THRESHOLDS,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "canonical_sha256": _sha(args.canonical), "r83_sha256": _sha(args.r83_decisions),
            "r89_sha256": _sha(args.r89_decisions),
            "candidate_bundle_sha256": None if args.candidate_bundle is None else _sha(args.candidate_bundle),
        },
    }
    for path in (args.output, args.decisions_output, args.utility_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions), encoding="utf-8", newline="\n")
    args.utility_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in utility_rows), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "report": report, "fold_reports": fold_reports}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "atlas_rows", "canonical", "r83_decisions", "r89_decisions", *DECODE_SOURCES):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    parser.add_argument("--utility-output", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
