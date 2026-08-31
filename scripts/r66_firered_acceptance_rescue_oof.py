"""Strict group-OOF acceptance rescue with FireRed consensus features."""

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

import scripts.r57_three_view_acceptance_oof as r57
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from xh202615.text import normalize_text


SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25", "firered", "whisper_corrected", "funasr")
RESCUE_SOURCES = (*SOURCES, "medoid")
EXTRA_FALSE_ACCEPT_LIMITS = (0, 1)


def _threshold(scores: np.ndarray, negative_mask: np.ndarray, limit: int) -> float:
    values = np.sort(scores[negative_mask])[::-1]
    if limit == 0:
        return float(np.nextafter(values[0], np.inf))
    return float((values[limit - 1] + values[limit]) / 2.0)


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R66 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R66 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    base = {str(item["id"]): item for item in _read_jsonl(args.base_decisions)}
    decodes = {
        name: {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(path)}
        for name, path in (
            ("qwen_hot", args.qwen_hot), ("qwen_nohot", args.qwen_nohot),
            ("qwen_cap25", args.qwen_cap25), ("firered", args.firered),
            ("whisper_corrected", args.whisper_corrected), ("funasr", args.funasr),
        )
    }
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(base) or any(ids != set(values) for values in decodes.values()):
        raise ValueError("R66 inputs must exactly cover combined development IDs")
    texts_by_id = {}
    audio_by_id = {}
    groups = []
    folds = []
    for row in rows:
        sample_id = str(row["id"])
        item = canonical[sample_id]
        texts = {source: str(item[f"{source}_text"]) for source in BASE_SOURCES}
        texts.update({name: values[sample_id] for name, values in decodes.items()})
        texts_by_id[sample_id] = texts
        audio_by_id[sample_id] = dict(item.get("audio_features", {}))
        groups.append(str(row["group"]))
        folds.append(int(row["fold"]))
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows], dtype=np.bool_)
    base_accepted = np.asarray([bool(base[str(row["id"])]["accepted"]) for row in rows], dtype=np.bool_)
    predictions = [np.full(len(rows), np.nan, dtype=np.float64) for _ in r57.CONFIGS]
    r57.SOURCES = SOURCES
    for held_fold in range(5):
        train = [index for index in range(len(rows)) if folds[index] != held_fold]
        held = [index for index in range(len(rows)) if folds[index] == held_fold]
        pool = [
            (normalize_text(str(labels[str(rows[index]["id"])])), groups[index])
            for index in train if positive[index]
        ]
        matrices = []
        for indexes in (train, held):
            values = []
            for index in indexes:
                prototypes = tuple(sorted({text for text, group in pool if group != groups[index] and text}))
                sample_id = str(rows[index]["id"])
                values.append(r57._features(texts_by_id[sample_id], prototypes, audio_by_id[sample_id], rows[index]))
            matrices.append(np.asarray(values, dtype=np.float32))
        counts = Counter(groups[index] for index in train)
        weights = np.asarray([1.0 / counts[groups[index]] for index in train], dtype=np.float32)
        for config_index, config in enumerate(r57.CONFIGS):
            model = r57._model(config, 20260909 + 100 * config_index + held_fold)
            model.fit(matrices[0], positive[train].astype(np.int8), sample_weight=weights)
            predictions[config_index][held] = model.predict_proba(matrices[1])[:, list(model.classes_).index(1)]
    if any(not np.isfinite(scores).all() for scores in predictions):
        raise ValueError("R66 OOF predictions incomplete")
    rescue_texts = {source: [] for source in RESCUE_SOURCES}
    for row in rows:
        texts = texts_by_id[str(row["id"])]
        for source in RESCUE_SOURCES:
            if source == "medoid":
                chosen = max(SOURCES, key=lambda left: sum(r57._sim(texts[left], texts[right]) for right in SOURCES))
                rescue_texts[source].append(texts[chosen])
            else:
                rescue_texts[source].append(texts[source])
    candidates = []
    cache = {}
    rejected_negative = (~base_accepted) & (~positive)
    for config_index, (config, scores) in enumerate(zip(r57.CONFIGS, predictions)):
        for limit in EXTRA_FALSE_ACCEPT_LIMITS:
            threshold = _threshold(scores, rejected_negative, limit)
            rescued = (~base_accepted) & (scores > threshold)
            accepted = base_accepted | rescued
            for source in RESCUE_SOURCES:
                final_texts = [
                    str(base[str(row["id"])]["selected_text"])
                    if base_accepted[index]
                    else rescue_texts[source][index] if rescued[index] else ""
                    for index, row in enumerate(rows)
                ]
                metric = _metrics(rows, labels, accepted.tolist(), final_texts)
                report = {
                    **metric, "config_index": config_index, "config": config,
                    "extra_false_accept_limit": limit, "threshold": threshold,
                    "rescue_source": source, "newly_accepted": int(rescued.sum()),
                    "positive_rescued": int((rescued & positive).sum()),
                    "negative_rescued": int((rescued & ~positive).sum()),
                }
                candidates.append(report)
                cache[(config_index, limit, source)] = (accepted, rescued, final_texts)
    eligible = [item for item in candidates if item["rr"] >= 0.94]
    selected = max(eligible, key=lambda item: (item["overall"], -item["false_accepts"], item["positive_rescued"]))
    accepted, rescued, final_texts = cache[(int(selected["config_index"]), int(selected["extra_false_accept_limit"]), str(selected["rescue_source"]))]
    decisions = []
    scores = predictions[int(selected["config_index"])]
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        decisions.append({
            "id": sample_id, "fold": folds[index], "group": groups[index],
            "positive": bool(positive[index]), "accepted": bool(accepted[index]),
            "was_accepted": bool(base_accepted[index]), "rescued": bool(rescued[index]),
            "score": float(scores[index]), "threshold": float(selected["threshold"]),
            "scores_by_config": [float(values[index]) for values in predictions],
            "text": final_texts[index], "rescue_source": str(selected["rescue_source"]),
        })
    payload = {
        "artifact_kind": "r76_funasr_acceptance_rescue_oof", "schema_version": "v1",
        "decision": "PROCEED" if selected["overall"] > args.base_overall and selected["rr"] >= 0.94 else "REJECT",
        "rr_floor": 0.94, "base_overall": args.base_overall,
        "selected": selected, "candidates": candidates,
        "configs": r57.CONFIGS, "sources": SOURCES,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "base_decisions_sha256": _sha(args.base_decisions), "firered_sha256": _sha(args.firered),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decisions), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "selected": selected}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True)
    parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--qwen-cap25", type=Path, required=True)
    parser.add_argument("--firered", type=Path, required=True)
    parser.add_argument("--whisper-corrected", type=Path, required=True)
    parser.add_argument("--funasr", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--base-decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    parser.add_argument("--base-overall", type=float, default=0.8358997261249344)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
