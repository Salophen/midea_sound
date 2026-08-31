"""Formal fixed R89 merge using median within-fold ranks of seven R87 OOF scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import _metrics, _sha
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


def _fold_percentiles(scores: np.ndarray, folds: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    result = np.zeros_like(scores, dtype=np.float64)
    for fold in range(5):
        indexes = np.flatnonzero((folds == fold) & eligible)
        for column in range(scores.shape[1]):
            order = np.argsort(scores[indexes, column], kind="mergesort")
            ranks = np.empty(len(indexes), dtype=np.float64)
            ranks[order] = np.arange(len(indexes), dtype=np.float64)
            if len(indexes) > 1:
                ranks /= len(indexes) - 1
            result[indexes, column] = ranks
    return result


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R89 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R89 never overwrites artifacts")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    base = {str(row["id"]): row for row in _read_jsonl(args.base_decisions)}
    score_rows = {str(row["id"]): row for row in _read_jsonl(args.score_decisions)}
    cap25 = {str(row["id"]): str(row.get("text", "")) for row in _read_jsonl(args.funasr_cap25)}
    ids = {str(row["id"]) for row in rows}
    if any(ids != set(values) for values in (labels, base, score_rows, cap25)):
        raise ValueError("R89 inputs must exactly cover combined development IDs")

    scores = np.asarray([score_rows[str(row["id"])]["scores_by_config"] for row in rows], dtype=np.float64)
    if scores.shape != (len(rows), 7):
        raise ValueError("R89 requires exactly seven R87 cross-fitted scores")
    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    accepted = np.asarray([bool(base[str(row["id"])]["accepted"]) for row in rows], dtype=np.bool_)
    base_texts = [str(base[str(row["id"])]["selected_text"]) for row in rows]
    cap25_texts = [cap25[str(row["id"])] for row in rows]
    eligible = accepted & np.asarray([
        normalize_text(candidate) != normalize_text(current)
        for candidate, current in zip(cap25_texts, base_texts)
    ], dtype=np.bool_)
    percentiles = _fold_percentiles(scores, folds, eligible)
    median_rank = np.median(percentiles, axis=1)
    selected = eligible & (median_rank >= args.threshold)

    texts, gains, decisions = [], [], []
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        text = cap25_texts[index] if selected[index] else base_texts[index]
        if not accepted[index]:
            text = ""
        gain = 0 if labels[sample_id] is None else cer_stats(str(labels[sample_id]), base_texts[index]).errors - cer_stats(str(labels[sample_id]), text).errors
        texts.append(text)
        gains.append(gain)
        decisions.append({
            "id": sample_id, "fold": int(folds[index]), "group": str(row["group"]),
            "positive": labels[sample_id] is not None, "accepted": bool(accepted[index]),
            "eligible_changed": bool(eligible[index]), "median_rank": float(median_rank[index]),
            "threshold": args.threshold, "cap25_selected": bool(selected[index]),
            "base_text": base_texts[index], "selected_text": text,
            "gain": None if labels[sample_id] is None else int(gain),
        })
    gains_array = np.asarray(gains, dtype=np.int32)
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows], dtype=np.bool_)
    changed = gains_array[selected & positive]
    report = {
        **_metrics(rows, labels, accepted.tolist(), texts),
        "net_character_gain_vs_r83": int(gains_array.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains_array, [str(row["group"]) for row in rows])),
        "eligible_changed_rows": int(eligible.sum()), "cap25_selected": int(selected.sum()),
        "helpful": int((changed > 0).sum()), "harmful": int((changed < 0).sum()),
        "ties": int((changed == 0).sum()),
    }
    payload = {
        "artifact_kind": "r89_funasr_cap25_rank_merge", "schema_version": "v1",
        "decision": "TARGET_0_84_REACHED" if report["overall"] >= 0.84 and report["rr"] >= 0.94 and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "rule": "select cap25 iff accepted, normalized text differs, and median of seven within-fold OOF score percentiles >= threshold",
        "threshold": args.threshold, "report": report,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "base_decisions_sha256": _sha(args.base_decisions), "score_decisions_sha256": _sha(args.score_decisions),
            "funasr_cap25_sha256": _sha(args.funasr_cap25),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "report": report}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--base-decisions", type=Path, required=True)
    parser.add_argument("--score-decisions", type=Path, required=True)
    parser.add_argument("--funasr-cap25", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.81)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
