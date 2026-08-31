"""Nested OOF selector for candidates from the frozen lightweight channel.

Acceptance decisions remain exactly those of R93-A.  The selector can only keep
the current recognized text or switch an accepted row to a channel candidate.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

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
from xh202615.r97_lightweight_l0b import _one_edit_candidates, generate_l0b_candidates
from xh202615.text import normalize_text


CONFIGS = (
    {"min_samples_leaf": 8, "max_features": 0.7},
    {"min_samples_leaf": 16, "max_features": 0.7},
    {"min_samples_leaf": 24, "max_features": 1.0},
)
THRESHOLDS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
CANDIDATE_CAP = 64
FEATURE_NAMES = (
    "candidate_length", "retain_length", "length_delta", "similarity_to_retain",
    "distance_to_retain", "origin_count", "max_similarity_to_existing",
    "mean_similarity_to_existing", "min_similarity_to_existing",
    "existing_unique_count", "cjk_ratio", "ascii_ratio", "has_digit",
    "has_percent", "domain_token_count", "candidate_unique_ratio",
)
DOMAIN_TOKENS = (
    "打开", "关闭", "开启", "停止", "空调", "灯光", "窗帘", "电视", "新风",
    "温度", "风量", "模式", "百分之", "客厅", "卧室", "书房", "厨房", "阳台",
)
ORIGIN_SOURCES = (
    "retain", "energy", "firered", "funasr_cap25", "funasr_hot50", "primary",
    "qwen_cap25", "qwen_hot", "qwen_nohot", "r3", "sensevoice", "tse",
    "whisper", "whisper_corrected",
)
PROVENANCE_FEATURE_NAMES = (
    *(f"origin={source}" for source in ORIGIN_SOURCES),
    "max_rule_support", "context_origin_count", "global_origin_count",
    "origin_source_count", "min_distance_from_origin",
    "r69_score", "r69_score_max", "r69_score_mean",
    "r77_probability", "r77_score_max", "r77_score_mean",
    "r83_classifier_score", "r83_regressor_score",
    "r89_median_rank", "r89_cap25_selected",
)


def _candidate_features(candidate: str, retain: str, existing: Sequence[str], origin_count: int) -> list[float]:
    similarities = [float(Levenshtein.normalized_similarity(candidate, text)) for text in existing]
    cjk = sum("\u4e00" <= char <= "\u9fff" for char in candidate)
    ascii_letters = sum(char.isascii() and char.isalpha() for char in candidate)
    return [
        float(len(candidate)), float(len(retain)), float(len(candidate) - len(retain)),
        float(Levenshtein.normalized_similarity(candidate, retain)),
        float(Levenshtein.distance(candidate, retain)), float(origin_count),
        float(max(similarities)), float(np.mean(similarities)), float(min(similarities)),
        float(len(existing)), float(cjk / max(1, len(candidate))),
        float(ascii_letters / max(1, len(candidate))), float(any(char.isdigit() for char in candidate)),
        float("%" in candidate or "百分之" in candidate),
        float(sum(token in candidate for token in DOMAIN_TOKENS)),
        float(len(set(candidate)) / max(1, len(candidate))),
    ]


def build_row_candidates(
    retain: str,
    source_texts: Sequence[str],
    model: Mapping[str, Any],
    hyperparameters: Mapping[str, int],
    *,
    candidate_cap: int = CANDIDATE_CAP,
) -> tuple[list[str], np.ndarray, list[int]]:
    retain_norm = normalize_text(retain)
    existing = {retain_norm}
    existing.update(normalize_text(text) for text in source_texts)
    existing.discard("")
    origins: dict[str, int] = defaultdict(int)
    for source in sorted(existing):
        generated = set(generate_l0b_candidates([source], model, **hyperparameters)) - existing
        for candidate in generated:
            origins[candidate] += 1
    ordered = sorted(
        origins,
        key=lambda candidate: (
            -origins[candidate],
            Levenshtein.distance(candidate, retain_norm),
            len(candidate),
            candidate,
        ),
    )[:candidate_cap]
    features = np.asarray(
        [_candidate_features(candidate, retain_norm, sorted(existing), origins[candidate]) for candidate in ordered],
        dtype=np.float32,
    )
    if not ordered:
        features = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    return ordered, features, [origins[candidate] for candidate in ordered]


def build_provenance_candidates(
    retain: str,
    source_texts: Mapping[str, str],
    model: Mapping[str, Any],
    hyperparameters: Mapping[str, int],
    row_signals: Sequence[float],
    *,
    candidate_cap: int = CANDIDATE_CAP,
) -> tuple[list[str], np.ndarray]:
    named = {"retain": normalize_text(retain)}
    named.update({source: normalize_text(source_texts.get(source, "")) for source in ORIGIN_SOURCES[1:]})
    existing = {text for text in named.values() if text}
    origins: dict[str, list[tuple[str, int, int, str]]] = defaultdict(list)
    for source in ORIGIN_SOURCES:
        text = named[source]
        if not text:
            continue
        edits = _one_edit_candidates(
            text, model,
            min_support=int(hyperparameters["min_support"]),
            context_min_support=int(hyperparameters["context_min_support"]),
        )
        for candidate, (priority, negative_support) in edits.items():
            if candidate not in existing:
                origins[candidate].append((source, int(priority), -int(negative_support), text))
    ordered = sorted(
        origins,
        key=lambda candidate: (
            -max(item[2] for item in origins[candidate]),
            -sum(item[1] == 0 for item in origins[candidate]),
            -len({item[0] for item in origins[candidate]}),
            Levenshtein.distance(candidate, named["retain"]),
            len(candidate), candidate,
        ),
    )[:candidate_cap]
    base_existing = sorted(existing)
    feature_rows: list[list[float]] = []
    for candidate in ordered:
        candidate_origins = origins[candidate]
        sources = {item[0] for item in candidate_origins}
        provenance = [
            *[float(source in sources) for source in ORIGIN_SOURCES],
            float(max(item[2] for item in candidate_origins)),
            float(sum(item[1] == 0 for item in candidate_origins)),
            float(sum(item[1] != 0 for item in candidate_origins)),
            float(len(sources)),
            float(min(Levenshtein.distance(candidate, item[3]) for item in candidate_origins)),
            *[float(value) for value in row_signals],
        ]
        feature_rows.append(
            _candidate_features(candidate, named["retain"], base_existing, len(sources)) + provenance
        )
    width = len(FEATURE_NAMES) + len(PROVENANCE_FEATURE_NAMES)
    features = np.asarray(feature_rows, dtype=np.float32)
    if not ordered:
        features = np.empty((0, width), dtype=np.float32)
    return ordered, features


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R99 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R99 artifacts are append-only")
    blind = json.loads(args.blind_report.read_text(encoding="utf-8"))
    if blind.get("decision") != "PROCEED_TO_SELECTOR_INTEGRATION":
        raise ValueError("independent L0-B blind gate did not pass")
    protocol = json.loads(args.protocol_seal.read_text(encoding="utf-8"))
    if protocol.get("model_sha256") != _sha(args.model):
        raise ValueError("selector model differs from frozen L0-B model")
    if protocol.get("sealed_validation_accessed") is not False:
        raise ValueError("sealed validation policy changed")
    model = json.loads(args.model.read_text(encoding="utf-8"))
    hyperparameters = dict(protocol["selected_hyperparameters"])
    optional_score_paths = (args.r69, args.r77, args.r83, args.r89)
    provenance_mode = all(path is not None for path in optional_score_paths)
    if any(path is not None for path in optional_score_paths) and not provenance_mode:
        raise ValueError("provenance mode requires r69, r77, r83 and r89 together")
    feature_config = None
    if provenance_mode:
        if args.feature_config is None:
            raise ValueError("provenance mode requires a frozen feature config")
        feature_config = json.loads(args.feature_config.read_text(encoding="utf-8"))
        if feature_config.get("schema_version") != "r100_lightweight_provenance_selector_v1":
            raise ValueError("unsupported R100 feature config")
        policy = feature_config.get("policy", {})
        if policy.get("network_downloads") != "forbidden" or policy.get("sealed_validation_usage") != "forbidden":
            raise ValueError("R100 safety policy changed")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    current = {str(row["id"]): row for row in _read_jsonl(args.current_decisions)}
    bundle = {str(row["id"]): row for row in _read_jsonl(args.candidate_bundle)}
    ids = [str(row["id"]) for row in rows]
    expected = set(ids)
    if set(labels) != expected or set(current) != expected or set(bundle) != expected:
        raise ValueError("R99 inputs must exactly cover combined development IDs")
    score_maps: dict[str, dict[str, dict[str, Any]]] = {}
    if provenance_mode:
        score_maps = {
            name: {str(row["id"]): row for row in _read_jsonl(path)}
            for name, path in zip(("r69", "r77", "r83", "r89"), optional_score_paths)
            if path is not None
        }
        if any(set(values) != expected for values in score_maps.values()):
            raise ValueError("R100 score inputs must exactly cover combined development IDs")
    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    groups = [str(row["group"]) for row in rows]
    accepted = np.asarray([bool(current[sample_id]["accepted"]) for sample_id in ids], dtype=np.bool_)
    retain_texts = [str(current[sample_id].get("recognition_text", "")) for sample_id in ids]

    candidates: list[list[str]] = []
    feature_rows: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for index, sample_id in enumerate(ids):
        if provenance_mode:
            r69_scores = [float(value) for value in score_maps["r69"][sample_id]["scores_by_config"]]
            r77_scores = [float(value) for value in score_maps["r77"][sample_id]["scores_by_config"]]
            row_signals = (
                float(score_maps["r69"][sample_id]["score"]), max(r69_scores), float(np.mean(r69_scores)),
                float(score_maps["r77"][sample_id]["probability"]), max(r77_scores), float(np.mean(r77_scores)),
                float(score_maps["r83"][sample_id]["classifier_score"]),
                float(score_maps["r83"][sample_id]["regressor_score"]),
                float(score_maps["r89"][sample_id]["median_rank"]),
                float(bool(score_maps["r89"][sample_id]["cap25_selected"])),
            )
            texts, features = build_provenance_candidates(
                retain_texts[index], bundle[sample_id]["texts"], model, hyperparameters, row_signals
            )
        else:
            texts, features, _ = build_row_candidates(
                retain_texts[index], list(bundle[sample_id]["texts"].values()), model, hyperparameters
            )
        candidates.append(texts)
        feature_rows.append(features)
        reference = labels[sample_id]
        if accepted[index] and reference is not None:
            retain_error = cer_stats(str(reference), retain_texts[index]).errors
            targets.append(np.asarray([
                np.clip(retain_error - cer_stats(str(reference), text).errors, -30, 30)
                for text in texts
            ], dtype=np.float32))
        else:
            targets.append(np.zeros(len(texts), dtype=np.float32))

    def fit_predict(train_indexes: list[int], predict_indexes: list[int], config: Mapping[str, float], seed: int) -> list[np.ndarray]:
        train_indexes = [index for index in train_indexes if accepted[index] and len(candidates[index])]
        if not train_indexes:
            return [np.zeros(len(candidates[index]), dtype=np.float32) for index in predict_indexes]
        group_counts = Counter(groups[index] for index in train_indexes)
        xtrain = np.concatenate([feature_rows[index] for index in train_indexes])
        ytrain = np.concatenate([targets[index] for index in train_indexes])
        weights = np.concatenate([
            np.full(len(candidates[index]), 1.0 / (group_counts[groups[index]] * len(candidates[index])))
            for index in train_indexes
        ])
        estimator = ExtraTreesRegressor(
            n_estimators=140,
            min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=float(config["max_features"]),
            random_state=seed,
            n_jobs=1,
        )
        estimator.fit(xtrain, ytrain, sample_weight=weights)
        predictions: list[np.ndarray] = []
        for index in predict_indexes:
            predictions.append(
                estimator.predict(feature_rows[index]) if len(candidates[index]) else np.empty(0)
            )
        return predictions

    def apply(indexes: list[int], predictions: Sequence[np.ndarray], threshold: float) -> tuple[list[str], np.ndarray, int]:
        selected: list[str] = []
        gains = np.zeros(len(indexes), dtype=np.float32)
        changes = 0
        for offset, index in enumerate(indexes):
            text = retain_texts[index]
            if accepted[index] and len(predictions[offset]):
                best = int(np.argmax(predictions[offset]))
                if float(predictions[offset][best]) > threshold:
                    text = candidates[index][best]
                    gains[offset] = targets[index][best]
                    changes += int(normalize_text(text) != normalize_text(retain_texts[index]))
            selected.append(text)
        return selected, gains, changes

    def gain_report(indexes: list[int], gains: np.ndarray, changes: int) -> dict[str, Any]:
        return {
            "net_character_gain": float(gains.sum()),
            "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(
                gains, [groups[index] for index in indexes]
            )),
            "changes": int(changes),
            "helpful": int((gains > 0).sum()),
            "harmful": int((gains < 0).sum()),
        }

    final_texts = list(retain_texts)
    final_gains = np.zeros(len(rows), dtype=np.float32)
    fold_reports: list[dict[str, Any]] = []
    unique_folds = sorted(set(int(value) for value in folds))
    for outer_fold in unique_folds:
        outer_train = [index for index in range(len(rows)) if folds[index] != outer_fold]
        outer_held = [index for index in range(len(rows)) if folds[index] == outer_fold]
        trials: list[dict[str, Any]] = []
        for config_index, config in enumerate(CONFIGS):
            inner_predictions: dict[int, np.ndarray] = {}
            for inner_fold in (fold for fold in unique_folds if fold != outer_fold):
                train = [index for index in outer_train if folds[index] != inner_fold]
                held = [index for index in outer_train if folds[index] == inner_fold]
                predicted = fit_predict(train, held, config, 20261200 + outer_fold * 100 + config_index * 10 + inner_fold)
                inner_predictions.update(zip(held, predicted))
            ordered_predictions = [inner_predictions[index] for index in outer_train]
            for threshold in THRESHOLDS:
                _, gains, changes = apply(outer_train, ordered_predictions, threshold)
                trials.append({
                    "config_index": config_index,
                    "config": config,
                    "threshold": threshold,
                    **gain_report(outer_train, gains, changes),
                })
        viable = [trial for trial in trials if trial["group_bootstrap_net_gain_p05"] > 0]
        if viable:
            chosen = max(viable, key=lambda trial: (
                trial["group_bootstrap_net_gain_p05"], trial["net_character_gain"],
                -trial["harmful"], trial["threshold"],
            ))
            predictions = fit_predict(
                outer_train, outer_held, CONFIGS[int(chosen["config_index"])], 20261300 + outer_fold
            )
            selected, gains, changes = apply(outer_held, predictions, float(chosen["threshold"]))
        else:
            chosen = None
            selected = [retain_texts[index] for index in outer_held]
            gains = np.zeros(len(outer_held), dtype=np.float32)
            changes = 0
        for offset, index in enumerate(outer_held):
            final_texts[index] = selected[offset]
            final_gains[index] = gains[offset]
        fold_reports.append({
            "outer_fold": outer_fold,
            "inner_selected": chosen,
            "outer_realized": gain_report(outer_held, gains, changes),
        })

    baseline_output = [retain_texts[index] if accepted[index] else "" for index in range(len(rows))]
    final_output = [final_texts[index] if accepted[index] else "" for index in range(len(rows))]
    baseline = _metrics(rows, labels, accepted.tolist(), baseline_output)
    final = _metrics(rows, labels, accepted.tolist(), final_output)
    report = {
        **final,
        "net_character_gain": float(final_gains.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(final_gains, groups)),
        "changes": int(sum(
            normalize_text(left) != normalize_text(right) for left, right in zip(retain_texts, final_texts)
        )),
        "helpful": int((final_gains > 0).sum()),
        "harmful": int((final_gains < 0).sum()),
    }
    passed = (
        report["overall"] > baseline["overall"]
        and report["rr"] >= 0.94
        and report["group_bootstrap_net_gain_p05"] > 0
    )
    feature_names = (
        (*FEATURE_NAMES, *PROVENANCE_FEATURE_NAMES) if provenance_mode else FEATURE_NAMES
    )
    payload = {
        "artifact_kind": (
            "r100_lightweight_provenance_selector_oof"
            if provenance_mode else "r99_lightweight_channel_selector_oof"
        ),
        "schema_version": "v1",
        "decision": "FREEZE_DEVELOPMENT_POLICY" if passed else "REJECT_SELECTOR",
        "protocol": "nested five outer folds; four inner folds select model and threshold",
        "acceptance_policy": "identical_to_r93a",
        "candidate_cap": CANDIDATE_CAP,
        "feature_names": feature_names,
        "configs": CONFIGS,
        "thresholds": THRESHOLDS,
        "baseline": baseline,
        "report": report,
        "fold_reports": fold_reports,
        "sealed_validation_accessed": False,
        "provenance": {
            "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "current_decisions_sha256": _sha(args.current_decisions),
            "candidate_bundle_sha256": _sha(args.candidate_bundle),
            "model_sha256": _sha(args.model),
            "protocol_seal_sha256": _sha(args.protocol_seal),
            "blind_report_sha256": _sha(args.blind_report),
            **({
                "feature_config_sha256": _sha(args.feature_config),
                "r69_sha256": _sha(args.r69), "r77_sha256": _sha(args.r77),
                "r83_sha256": _sha(args.r83), "r89_sha256": _sha(args.r89),
            } if provenance_mode else {}),
        },
    }
    decisions = [
        {
            "id": sample_id,
            "fold": int(folds[index]),
            "group": groups[index],
            "accepted": bool(accepted[index]),
            "baseline_text": baseline_output[index],
            "recognition_text": final_output[index],
            "switched": normalize_text(baseline_output[index]) != normalize_text(final_output[index]),
            "character_gain": float(final_gains[index]),
        }
        for index, sample_id in enumerate(ids)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    args.decisions_output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions),
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "report": report}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--current-decisions", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--protocol-seal", type=Path, required=True)
    parser.add_argument("--blind-report", type=Path, required=True)
    parser.add_argument("--feature-config", type=Path)
    parser.add_argument("--r69", type=Path)
    parser.add_argument("--r77", type=Path)
    parser.add_argument("--r83", type=Path)
    parser.add_argument("--r89", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
