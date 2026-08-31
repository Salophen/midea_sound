"""Strict group-OOF numeric ranker for six ASR plus two Qwen candidates."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


SOURCES = ("r3", "primary", "energy", "tse", "sensevoice", "whisper", "qwen_hot", "qwen_nohot")
BASE_SOURCES = SOURCES[:6]
MARGINS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
NUMBER_RE = re.compile(r"[0-9一二三四五六七八九十百千万两半]")
DEVICE_TERMS = ("空调", "灯", "窗帘", "烟机", "洗衣机", "洗碗机", "屏幕", "冰箱", "新风", "风速", "温度")
ACTION_TERMS = ("打开", "开启", "关闭", "关掉", "播放", "停止", "调到", "调高", "调低", "调为", "升高", "降低")
CONFIGS = (
    {"kind": "extra", "min_samples_leaf": 5, "max_features": 0.8},
    {"kind": "extra", "min_samples_leaf": 10, "max_features": 1.0},
    {"kind": "random", "min_samples_leaf": 8, "max_features": 0.8},
    {"kind": "hist", "min_samples_leaf": 15, "max_leaf_nodes": 15},
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _similarity(left: str, right: str) -> float:
    return float(Levenshtein.normalized_similarity(normalize_text(left), normalize_text(right)))


def _prototype_values(text: str, prototypes: tuple[str, ...]):
    norm = normalize_text(text)
    scores = sorted(
        (float(Levenshtein.normalized_similarity(norm, prototype)) for prototype in prototypes),
        reverse=True,
    )
    if not scores:
        return (0.0, 0.0, 0.0, 0.0)
    return (scores[0], scores[min(1, len(scores) - 1)], float(np.mean(scores[:5])), float(scores[0] == 1.0))


def _candidate_features(texts, source, current_source, prototypes, shared):
    text = normalize_text(texts[source])
    peers = [_similarity(text, texts[other]) for other in SOURCES]
    proto_max, proto_second, proto_top5, proto_exact = _prototype_values(text, prototypes)
    current = normalize_text(texts[current_source])
    return [
        float(len(text)),
        float(not text),
        float(sum(char in "，。？！,.?!" for char in texts[source])),
        float(np.mean(peers)),
        float(np.max(peers)),
        float(np.min(peers)),
        float(np.std(peers)),
        float(sum(text == normalize_text(texts[other]) for other in SOURCES)),
        _similarity(text, current),
        float(len(text) - len(current)),
        proto_max,
        proto_second,
        proto_top5,
        proto_max - proto_second,
        proto_exact,
        float(sum(term in text for term in DEVICE_TERMS)),
        float(sum(term in text for term in ACTION_TERMS)),
        float(bool(NUMBER_RE.search(text))),
        float(source == current_source),
        *[float(source == candidate) for candidate in SOURCES],
        *shared,
    ]


def _model(config, seed):
    if config["kind"] == "extra":
        return ExtraTreesRegressor(
            n_estimators=180,
            min_samples_leaf=config["min_samples_leaf"],
            max_features=config["max_features"],
            random_state=seed,
            n_jobs=1,
        )
    if config["kind"] == "random":
        return RandomForestRegressor(
            n_estimators=180,
            min_samples_leaf=config["min_samples_leaf"],
            max_features=config["max_features"],
            random_state=seed,
            n_jobs=1,
        )
    return HistGradientBoostingRegressor(
        max_iter=180,
        min_samples_leaf=config["min_samples_leaf"],
        max_leaf_nodes=config["max_leaf_nodes"],
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=seed,
    )


def _metrics(rows, labels, accepted, texts):
    errors = refs = negatives = correct_rejects = 0
    for index, row in enumerate(rows):
        label = labels[row["id"]]
        if label is None:
            negatives += 1
            correct_rejects += int(not accepted[index])
        else:
            stat = cer_stats(str(label), texts[index] if accepted[index] else "")
            errors += stat.errors
            refs += stat.ref_chars
    cer = errors / refs
    rr = correct_rejects / negatives
    return {"overall": ((1.0 - cer) + rr) / 2.0, "cer": cer, "rr": rr, "errors": errors, "ref_chars": refs, "false_accepts": negatives - correct_rejects}


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R50 paths must remain inside the current project")
    if args.output.exists():
        raise FileExistsError(args.output)
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    manifest = json.loads(args.dev_manifest.read_text(encoding="utf-8"))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    hot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_hot)}
    nohot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_nohot)}
    atlas = _read_jsonl(args.atlas_rows)
    if {str(row["id"]) for row in atlas} != set(labels) or set(hot) != set(labels) or set(nohot) != set(labels):
        raise ValueError("R50 inputs must exactly cover combined development IDs")
    rows = sorted(atlas, key=lambda item: (len(str(item["id"])), str(item["id"])))
    texts_by_id = {}
    current_sources = []
    current_texts = []
    accepted = []
    groups = []
    folds = []
    for row in rows:
        sample_id = str(row["id"])
        source_texts = {source: str(canonical[sample_id][f"{source}_text"]) for source in BASE_SOURCES}
        source_texts["qwen_hot"] = hot[sample_id]
        source_texts["qwen_nohot"] = nohot[sample_id]
        texts_by_id[sample_id] = source_texts
        if bool(row["qwen_selected"]):
            current_source = "qwen_hot"
        else:
            current_source = str(row["baseline_action"])
        final_accepted = bool(row["baseline_accepted"] or row["qwen_selected"])
        current_sources.append(current_source)
        current_texts.append(source_texts[current_source] if final_accepted else "")
        accepted.append(final_accepted)
        groups.append(str(row["group"]))
        folds.append(int(row["fold"]))
    accepted_array = np.asarray(accepted, dtype=np.bool_)
    baseline = _metrics(rows, labels, accepted, current_texts)
    targets = np.zeros((len(rows), len(SOURCES)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        label = labels[str(row["id"])]
        if label is None:
            continue
        for source_index, source in enumerate(SOURCES):
            targets[row_index, source_index] = min(30.0, float(cer_stats(str(label), texts_by_id[str(row["id"])][source]).errors))

    predictions_by_config = []
    reports = []
    for config_index, config in enumerate(CONFIGS):
        predictions = np.full((len(rows), len(SOURCES)), np.nan, dtype=np.float64)
        for held_fold in range(5):
            train_rows = [index for index, row in enumerate(rows) if folds[index] != held_fold and labels[str(row["id"])] is not None]
            held_rows = [index for index in range(len(rows)) if folds[index] == held_fold]
            pool = [(normalize_text(str(labels[str(rows[index]["id"])])), groups[index]) for index in train_rows]
            matrices = []
            for indexes in (train_rows, held_rows):
                values = []
                for index in indexes:
                    prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                    shared = [
                        float(rows[index]["baseline_accepted"]),
                        float(rows[index]["qwen_score"] - rows[index]["qwen_threshold"]),
                        float(rows[index]["qwen_normalized_length"]),
                    ]
                    values.extend(
                        _candidate_features(
                            texts_by_id[str(rows[index]["id"])], source, current_sources[index], prototypes, shared
                        )
                        for source in SOURCES
                    )
                matrices.append(np.asarray(values, dtype=np.float64))
            train_matrix, held_matrix = matrices
            counts = Counter(groups[index] for index in train_rows)
            weights = np.repeat(np.asarray([1.0 / counts[groups[index]] for index in train_rows]), len(SOURCES))
            model = _model(config, 20260829 + 100 * config_index + held_fold)
            model.fit(train_matrix, targets[train_rows].reshape(-1), sample_weight=weights)
            predictions[held_rows] = model.predict(held_matrix).reshape(len(held_rows), len(SOURCES))
        if not np.isfinite(predictions).all():
            raise ValueError("R50 OOF predictions are incomplete")
        candidates = []
        current_indexes = np.asarray([SOURCES.index(source) for source in current_sources])
        for margin in MARGINS:
            selected_sources = []
            selected_texts = []
            for index in range(len(rows)):
                if not accepted_array[index]:
                    selected_sources.append(current_sources[index])
                    selected_texts.append("")
                    continue
                best = int(np.argmin(predictions[index]))
                current = int(current_indexes[index])
                use_best = predictions[index, current] - predictions[index, best] > margin
                source = SOURCES[best] if use_best else current_sources[index]
                selected_sources.append(source)
                selected_texts.append(texts_by_id[str(rows[index]["id"])][source])
            metric = _metrics(rows, labels, accepted, selected_texts)
            gains = np.asarray([
                0 if labels[str(row["id"])] is None else cer_stats(str(labels[str(row["id"])]), current_texts[index]).errors - cer_stats(str(labels[str(row["id"])]), selected_texts[index]).errors
                for index, row in enumerate(rows)
            ])
            changed = np.asarray([selected_sources[index] != current_sources[index] for index in range(len(rows))]) & accepted_array
            changed_gains = gains[changed & np.asarray([labels[str(row["id"])] is not None for row in rows])]
            candidates.append({**metric, "margin": margin, "net_character_gain": int(gains.sum()), "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains, groups)), "changed": int(changed.sum()), "helpful": int((changed_gains > 0).sum()), "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum())})
        selected = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["changed"]))
        reports.append({"config": config, "selected": selected, "candidates": candidates})
        predictions_by_config.append(predictions)

    # Candidate-rank ensemble: average each model's within-row source ranks.
    rank_predictions = np.zeros_like(predictions_by_config[0])
    for predictions in predictions_by_config:
        order = np.argsort(predictions, axis=1, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        row_indexes = np.arange(len(rows))[:, None]
        ranks[row_indexes, order] = np.arange(len(SOURCES))[None, :]
        rank_predictions += ranks
    rank_predictions /= len(predictions_by_config)
    ensemble_candidates = []
    for rank_margin in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        selected_sources = []
        selected_texts = []
        for index in range(len(rows)):
            if not accepted_array[index]:
                selected_sources.append(current_sources[index]); selected_texts.append(""); continue
            best = int(np.argmin(rank_predictions[index])); current = SOURCES.index(current_sources[index])
            source = SOURCES[best] if rank_predictions[index, current] - rank_predictions[index, best] > rank_margin else current_sources[index]
            selected_sources.append(source); selected_texts.append(texts_by_id[str(rows[index]["id"])][source])
        metric = _metrics(rows, labels, accepted, selected_texts)
        gains = np.asarray([0 if labels[str(row["id"])] is None else cer_stats(str(labels[str(row["id"])]), current_texts[index]).errors - cer_stats(str(labels[str(row["id"])]), selected_texts[index]).errors for index, row in enumerate(rows)])
        changed = np.asarray([selected_sources[index] != current_sources[index] for index in range(len(rows))]) & accepted_array
        changed_gains = gains[changed & np.asarray([labels[str(row["id"])] is not None for row in rows])]
        ensemble_candidates.append({**metric, "rank_margin": rank_margin, "net_character_gain": int(gains.sum()), "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains, groups)), "changed": int(changed.sum()), "helpful": int((changed_gains > 0).sum()), "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum())})
    ensemble_selected = max(ensemble_candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["changed"]))
    best = max([*(report["selected"] for report in reports), ensemble_selected], key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"]))
    payload = {
        "artifact_kind": "r50_eight_candidate_ranker_oof",
        "schema_version": "v1",
        "decision": "PROCEED" if best["overall"] > baseline["overall"] and best["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "baseline": baseline,
        "reports": reports,
        "ensemble": {"selected": ensemble_selected, "candidates": ensemble_candidates},
        "best": best,
        "sources": SOURCES,
        "provenance": {"labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows), "qwen_hot_sha256": _sha(args.qwen_hot), "qwen_nohot_sha256": _sha(args.qwen_nohot)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "best": best}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True)
    parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
