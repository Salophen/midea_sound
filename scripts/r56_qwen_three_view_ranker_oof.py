"""Strict group-OOF pairwise ranker for six ASR and three Qwen views."""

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

import scripts.r51_pairwise_candidate_ranker_oof as r51
from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25")
MARGINS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)


def _evaluate(rows, labels, accepted, current_sources, current_texts, texts_by_id, scores, margin):
    selected_sources = []; selected_texts = []
    for index, row in enumerate(rows):
        if not accepted[index]:
            selected_sources.append(current_sources[index]); selected_texts.append(""); continue
        current = SOURCES.index(current_sources[index]); best = int(np.argmax(scores[index]))
        source = SOURCES[best] if scores[index, best] - scores[index, current] > margin else current_sources[index]
        selected_sources.append(source); selected_texts.append(texts_by_id[str(row["id"])][source])
    metric = _metrics(rows, labels, accepted.tolist(), selected_texts)
    gains = np.asarray([0 if labels[str(row["id"])] is None else cer_stats(str(labels[str(row["id"])]), current_texts[index]).errors - cer_stats(str(labels[str(row["id"])]), selected_texts[index]).errors for index, row in enumerate(rows)])
    changed = np.asarray([normalize_text(selected_texts[index]) != normalize_text(current_texts[index]) for index in range(len(rows))]) & accepted
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows]); changed_gains = gains[changed & positive]
    return {
        **metric, "margin": margin, "net_character_gain": int(gains.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains, [str(row["group"]) for row in rows])),
        "changed_text": int(changed.sum()), "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum()),
    }, selected_sources, selected_texts


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve(); paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths): raise ValueError("all R56 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists(): raise FileExistsError("R56 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig")); rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    hot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_hot)}
    nohot = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_nohot)}
    cap25 = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.qwen_cap25)}
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(hot) or ids != set(nohot) or ids != set(cap25): raise ValueError("R56 inputs must exactly cover combined development IDs")
    texts_by_id = {}; audio_by_id = {}; current_sources = []; current_texts = []; accepted_values = []; groups = []; folds = []
    for row in rows:
        sample_id = str(row["id"]); item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}; texts.update(qwen_hot=hot[sample_id], qwen_nohot=nohot[sample_id], qwen_cap25=cap25[sample_id])
        texts_by_id[sample_id] = texts; audio_by_id[sample_id] = dict(item.get("audio_features", {}))
        current_source = "qwen_hot" if bool(row["qwen_selected"]) else str(row["baseline_action"]); accepted = bool(row["baseline_accepted"] or row["qwen_selected"])
        current_sources.append(current_source); current_texts.append(texts[current_source] if accepted else ""); accepted_values.append(accepted); groups.append(str(row["group"])); folds.append(int(row["fold"]))
    accepted = np.asarray(accepted_values, dtype=np.bool_); baseline = _metrics(rows, labels, accepted_values, current_texts)
    targets = np.zeros((len(rows), len(SOURCES)), dtype=np.float64)
    for index, row in enumerate(rows):
        label = labels[str(row["id"])]
        if label is not None: targets[index] = [min(30.0, float(cer_stats(str(label), texts_by_id[str(row["id"])][source]).errors)) for source in SOURCES]
    predictions = np.full_like(targets, np.nan)
    # Reuse the generic R51 feature/pair helpers with a process-local source list.
    r51.SOURCES = SOURCES
    fold_reports = []
    for held_fold in range(5):
        train_indexes = [index for index in range(len(rows)) if folds[index] != held_fold and labels[str(rows[index]["id"])] is not None]
        held_indexes = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [(normalize_text(str(labels[str(rows[index]["id"])])), groups[index]) for index in train_indexes]
        matrices = []
        for indexes in (train_indexes, held_indexes):
            row_features = []
            for index in indexes:
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                shared = (float(rows[index]["baseline_accepted"]), float(rows[index]["qwen_score"] - rows[index]["qwen_threshold"]), float(rows[index]["qwen_normalized_length"]))
                row_features.append([r51._candidate_features(texts_by_id[str(rows[index]["id"])], source, current_sources[index], prototypes, audio_by_id[str(rows[index]["id"])], shared) for source in SOURCES])
            matrices.append(np.asarray(row_features, dtype=np.float64))
        train_features, held_features = matrices; group_counts = Counter(groups[index] for index in train_indexes)
        row_weights = np.asarray([1.0 / group_counts[groups[index]] for index in train_indexes], dtype=np.float64)
        pair_matrix, pair_targets, pair_weights = r51._pair_matrix(train_features, targets[train_indexes], row_weights)
        model = r51._pair_model({"kind": "pair_extra", "min_samples_leaf": 8, "max_features": 0.8}, 20260904 + held_fold)
        model.fit(pair_matrix, pair_targets, sample_weight=pair_weights); predictions[held_indexes] = r51._pair_scores(model, held_features)
        fold_reports.append({"fold": held_fold, "train_rows": len(train_indexes), "held_rows": len(held_indexes), "pair_rows": len(pair_matrix), "feature_columns": pair_matrix.shape[1], "pair_matrix_mb": float(pair_matrix.nbytes / 1_000_000)})
    if not np.isfinite(predictions).all(): raise ValueError("R56 OOF predictions are incomplete")
    candidates = []; cache = {}
    for margin in MARGINS:
        report, sources, texts = _evaluate(rows, labels, accepted, current_sources, current_texts, texts_by_id, predictions, margin)
        candidates.append(report); cache[margin] = (sources, texts)
    selected = max(candidates, key=lambda item: (item["overall"], item["group_bootstrap_net_gain_p05"], -item["changed_text"])); best_sources, best_texts = cache[float(selected["margin"])]
    decision_rows = []
    for index, row in enumerate(rows):
        label = labels[str(row["id"])]; current_error = None if label is None else cer_stats(str(label), current_texts[index]).errors; final_error = None if label is None else cer_stats(str(label), best_texts[index]).errors
        decision_rows.append({"id": str(row["id"]), "fold": folds[index], "group": groups[index], "positive": label is not None, "accepted": bool(accepted[index]), "current_source": current_sources[index], "selected_source": best_sources[index], "current_text": current_texts[index], "selected_text": best_texts[index], "current_error": current_error, "selected_error": final_error, "gain": None if label is None else int(current_error - final_error)})
    payload = {"artifact_kind": "r56_qwen_three_view_ranker_oof", "schema_version": "v1", "decision": "PROCEED" if selected["overall"] > baseline["overall"] and selected["group_bootstrap_net_gain_p05"] > 0 else "REJECT", "baseline": baseline, "selected": selected, "candidates": candidates, "sources": SOURCES, "config": {"kind": "pair_extra", "min_samples_leaf": 8, "max_features": 0.8, "n_estimators": 160}, "fold_reports": fold_reports, "provenance": {"labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows), "qwen_cap25_sha256": _sha(args.qwen_cap25)}}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n"); args.decisions_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decision_rows), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "selected": selected, "max_pair_matrix_mb": max(item["pair_matrix_mb"] for item in fold_reports)}, ensure_ascii=False)); return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--labels", type=Path, required=True); parser.add_argument("--canonical-input-jsonl", type=Path, required=True); parser.add_argument("--qwen-hot", type=Path, required=True); parser.add_argument("--qwen-nohot", type=Path, required=True); parser.add_argument("--qwen-cap25", type=Path, required=True); parser.add_argument("--atlas-rows", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); parser.add_argument("--decisions-output", type=Path, required=True); return parser.parse_args(argv)


if __name__ == "__main__": raise SystemExit(run(parse_args()))
