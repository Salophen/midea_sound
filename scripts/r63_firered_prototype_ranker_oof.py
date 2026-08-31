"""Strict group-OOF prototype ranker with FireRedASR2 as a candidate."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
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


RAW_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "firered")
PROTOTYPE_BASES = ("r3", "sensevoice", "whisper", "qwen_hot")
PROTOTYPE_SOURCES = tuple(f"prototype_{source}" for source in PROTOTYPE_BASES)
SOURCES = (*RAW_SOURCES, *PROTOTYPE_SOURCES)
MARGINS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)


def _evaluate(
    rows, labels, accepted, current_sources, current_texts, held_texts, scores, margin,
):
    selected_sources = []
    selected_texts = []
    for index, row in enumerate(rows):
        if not accepted[index]:
            selected_sources.append(current_sources[index])
            selected_texts.append("")
            continue
        current = SOURCES.index(current_sources[index])
        best = int(np.argmax(scores[index]))
        source = (
            SOURCES[best]
            if scores[index, best] - scores[index, current] > margin
            else current_sources[index]
        )
        selected_sources.append(source)
        selected_texts.append(held_texts[index][source])
    metric = _metrics(rows, labels, accepted.tolist(), selected_texts)
    gains = np.asarray([
        0
        if labels[str(row["id"])] is None
        else cer_stats(str(labels[str(row["id"])]), current_texts[index]).errors
        - cer_stats(str(labels[str(row["id"])]), selected_texts[index]).errors
        for index, row in enumerate(rows)
    ])
    changed = np.asarray([
        normalize_text(selected_texts[index]) != normalize_text(current_texts[index])
        for index in range(len(rows))
    ]) & accepted
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows])
    changed_gains = gains[changed & positive]
    return {
        **metric,
        "margin": margin,
        "net_character_gain": int(gains.sum()),
        "group_bootstrap_net_gain_p05": float(
            _bootstrap_gain_p05(gains, [str(row["group"]) for row in rows])
        ),
        "changed_text": int(changed.sum()),
        "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()),
        "ties": int((changed_gains == 0).sum()),
        "firered_selected": int(sum(source == "firered" for source in selected_sources)),
        "prototype_selected": int(sum(source in PROTOTYPE_SOURCES for source in selected_sources)),
    }, selected_sources, selected_texts


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R63 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R63 never overwrites artifacts")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(
        _read_jsonl(args.atlas_rows),
        key=lambda item: (len(str(item["id"])), str(item["id"])),
    )
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    hot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_hot)}
    nohot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_nohot)}
    firered = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.firered)}
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(hot) or ids != set(nohot) or ids != set(firered):
        raise ValueError("R63 inputs must exactly cover combined development IDs")

    raw_texts = {}
    audio_by_id = {}
    current_sources = []
    current_texts = []
    accepted_values = []
    groups = []
    folds = []
    for row in rows:
        sample_id = str(row["id"])
        item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        texts.update(qwen_hot=hot[sample_id], qwen_nohot=nohot[sample_id], firered=firered[sample_id])
        raw_texts[sample_id] = texts
        audio_by_id[sample_id] = dict(item.get("audio_features", {}))
        current_source = "qwen_hot" if bool(row["qwen_selected"]) else str(row["baseline_action"])
        accepted = bool(row["baseline_accepted"] or row["qwen_selected"])
        current_sources.append(current_source)
        current_texts.append(texts[current_source] if accepted else "")
        accepted_values.append(accepted)
        groups.append(str(row["group"]))
        folds.append(int(row["fold"]))

    accepted = np.asarray(accepted_values, dtype=np.bool_)
    baseline = _metrics(rows, labels, accepted_values, current_texts)
    predictions = np.full((len(rows), len(SOURCES)), np.nan, dtype=np.float64)
    held_texts = [None] * len(rows)
    fold_reports = []

    # The imported helpers intentionally use module-level source lists.
    r52.SOURCES = SOURCES
    r52.PROTOTYPE_SOURCES = PROTOTYPE_SOURCES
    for held_fold in range(5):
        train_indexes = [
            index for index in range(len(rows))
            if folds[index] != held_fold and labels[str(rows[index]["id"])] is not None
        ]
        held_indexes = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [
            (normalize_text(str(labels[str(rows[index]["id"])])), groups[index])
            for index in train_indexes
        ]
        matrices = []
        train_targets = None
        for split_name, indexes in (("train", train_indexes), ("held", held_indexes)):
            row_features = []
            row_targets = []
            for index in indexes:
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                texts = dict(raw_texts[str(rows[index]["id"])])
                for source in PROTOTYPE_BASES:
                    texts[f"prototype_{source}"] = r52._nearest(texts[source], prototypes)
                if split_name == "held":
                    held_texts[index] = texts
                shared = (
                    float(rows[index]["baseline_accepted"]),
                    float(rows[index]["qwen_score"] - rows[index]["qwen_threshold"]),
                    float(rows[index]["qwen_normalized_length"]),
                )
                row_features.append([
                    r52._candidate_features(
                        texts, source, current_sources[index], prototypes,
                        audio_by_id[str(rows[index]["id"])], shared,
                    )
                    for source in SOURCES
                ])
                label = labels[str(rows[index]["id"])]
                row_targets.append([
                    0.0 if label is None else min(30.0, float(cer_stats(str(label), texts[source]).errors))
                    for source in SOURCES
                ])
            matrices.append(np.asarray(row_features, dtype=np.float32))
            if split_name == "train":
                train_targets = np.asarray(row_targets, dtype=np.float32)
        train_features, held_features = matrices
        group_counts = Counter(groups[index] for index in train_indexes)
        row_weights = np.asarray(
            [1.0 / group_counts[groups[index]] for index in train_indexes], dtype=np.float32,
        )
        pair_matrix, pair_targets, pair_weights = r52._pair_matrix(
            train_features, train_targets, row_weights,
        )
        model = ExtraTreesClassifier(
            n_estimators=140,
            min_samples_leaf=8,
            max_features=0.8,
            class_weight="balanced",
            random_state=20260906 + held_fold,
            n_jobs=1,
        )
        model.fit(pair_matrix, pair_targets, sample_weight=pair_weights)
        predictions[held_indexes] = r52._pair_scores(model, held_features)
        fold_reports.append({
            "fold": held_fold,
            "train_rows": len(train_indexes),
            "held_rows": len(held_indexes),
            "pair_rows": len(pair_matrix),
            "feature_columns": pair_matrix.shape[1],
            "pair_matrix_mb": float(pair_matrix.nbytes / 1_000_000),
        })

    if any(item is None for item in held_texts) or not np.isfinite(predictions).all():
        raise ValueError("R63 OOF predictions or prototype texts are incomplete")
    final_held_texts = [item for item in held_texts if item is not None]
    candidates = []
    cache = {}
    for margin in MARGINS:
        report, sources, texts = _evaluate(
            rows, labels, accepted, current_sources, current_texts,
            final_held_texts, predictions, margin,
        )
        candidates.append(report)
        cache[margin] = (sources, texts)
    selected = max(
        candidates,
        key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["changed_text"]),
    )
    best_sources, best_texts = cache[float(selected["margin"])]
    decision_rows = []
    for index, row in enumerate(rows):
        label = labels[str(row["id"])]
        current_error = None if label is None else cer_stats(str(label), current_texts[index]).errors
        final_error = None if label is None else cer_stats(str(label), best_texts[index]).errors
        ranker_best_index = int(np.argmax(predictions[index]))
        ranker_best_source = SOURCES[ranker_best_index]
        ranker_best_text = final_held_texts[index][ranker_best_source]
        decision_rows.append({
            "id": str(row["id"]), "fold": folds[index], "group": groups[index],
            "positive": label is not None, "accepted": bool(accepted[index]),
            "current_source": current_sources[index], "selected_source": best_sources[index],
            "current_text": current_texts[index], "selected_text": best_texts[index],
            "current_error": current_error, "selected_error": final_error,
            "gain": None if label is None else int(current_error - final_error),
            "ranker_best_source": ranker_best_source,
            "ranker_best_text": ranker_best_text,
            "ranker_best_score": float(predictions[index, ranker_best_index]),
        })
    payload = {
        "artifact_kind": "r63_firered_prototype_ranker_oof",
        "schema_version": "v1",
        "decision": "PROCEED" if selected["overall"] > baseline["overall"] and selected["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "baseline": baseline,
        "selected": selected,
        "candidates": candidates,
        "sources": SOURCES,
        "prototype_bases": PROTOTYPE_BASES,
        "config": {"n_estimators": 140, "min_samples_leaf": 8, "max_features": 0.8, "n_jobs": 1},
        "fold_reports": fold_reports,
        "provenance": {
            "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "qwen_hot_sha256": _sha(args.qwen_hot),
            "qwen_nohot_sha256": _sha(args.qwen_nohot),
            "firered_sha256": _sha(args.firered),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    args.decisions_output.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decision_rows),
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({
        "decision": payload["decision"], "baseline": baseline, "selected": selected,
        "max_pair_matrix_mb": max(item["pair_matrix_mb"] for item in fold_reports),
    }, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True)
    parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--firered", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
