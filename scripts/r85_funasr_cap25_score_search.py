"""Search simple deterministic ensembles over the seven R84 cross-fitted scores."""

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


SUBSETS = {
    "all": (0, 1, 2, 3, 4, 5, 6),
    "classifiers": (0, 1, 2, 3),
    "regressors": (4, 5, 6),
    "extra_pair": (0, 1),
    "reg_pair": (4, 5),
    "cfg0_cfg5": (0, 5),
    "cfg0_cfg6": (0, 6),
    "cfg1_cfg5": (1, 5),
    "cfg1_cfg6": (1, 6),
    "cfg0_cfg1_cfg5": (0, 1, 5),
    "cfg0_cfg5_cfg6": (0, 5, 6),
}


def _fold_percentiles(scores: np.ndarray, folds: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    result = np.zeros_like(scores, dtype=np.float64)
    for fold in range(5):
        indexes = np.flatnonzero((folds == fold) & eligible)
        for column in range(scores.shape[1]):
            values = scores[indexes, column]
            order = np.argsort(values, kind="mergesort")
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
        raise ValueError("all R85 paths must remain inside the current project")
    if args.output.exists():
        raise FileExistsError("R85 never overwrites artifacts")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    decisions = {str(row["id"]): row for row in _read_jsonl(args.score_decisions)}
    cap25 = {str(row["id"]): str(row.get("text", "")) for row in _read_jsonl(args.funasr_cap25)}
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(decisions) or ids != set(cap25):
        raise ValueError("R85 inputs must exactly cover combined development IDs")

    scores = np.asarray([decisions[str(row["id"])]["scores_by_config"] for row in rows], dtype=np.float64)
    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    accepted = np.asarray([bool(decisions[str(row["id"])]["accepted"]) for row in rows], dtype=np.bool_)
    base_texts = [str(decisions[str(row["id"])]["base_text"]) for row in rows]
    candidate_texts = [cap25[str(row["id"])] for row in rows]
    eligible = accepted & np.asarray([
        normalize_text(candidate) != normalize_text(base)
        for candidate, base in zip(candidate_texts, base_texts)
    ], dtype=np.bool_)
    gains = np.asarray([
        0 if labels[str(row["id"])] is None else (
            cer_stats(str(labels[str(row["id"])]), base_texts[index]).errors
            - cer_stats(str(labels[str(row["id"])]), candidate_texts[index]).errors
        )
        for index, row in enumerate(rows)
    ], dtype=np.int32)
    percentiles = _fold_percentiles(scores, folds, eligible)

    candidates = []
    thresholds = tuple(float(value) for value in np.linspace(0.45, 0.98, 54))
    for subset_name, columns in SUBSETS.items():
        subset = percentiles[:, columns]
        aggregations = {
            "mean": subset.mean(axis=1),
            "min": subset.min(axis=1),
            "max": subset.max(axis=1),
            "median": np.median(subset, axis=1),
        }
        for aggregation_name, aggregate in aggregations.items():
            for threshold in thresholds:
                selected = eligible & (aggregate >= threshold)
                candidates.append({
                    "subset": subset_name, "columns": list(columns), "aggregation": aggregation_name,
                    "threshold": threshold, "net_character_gain_vs_r83": int(gains[selected].sum()),
                    "selected": int(selected.sum()), "helpful": int(((gains > 0) & selected).sum()),
                    "harmful": int(((gains < 0) & selected).sum()), "ties": int(((gains == 0) & selected).sum()),
                })
        for vote_threshold in (0.55, 0.65, 0.75, 0.85, 0.90):
            votes = (subset >= vote_threshold).sum(axis=1)
            for minimum_votes in range(1, len(columns) + 1):
                selected = eligible & (votes >= minimum_votes)
                candidates.append({
                    "subset": subset_name, "columns": list(columns), "aggregation": "votes",
                    "threshold": vote_threshold, "minimum_votes": minimum_votes,
                    "net_character_gain_vs_r83": int(gains[selected].sum()), "selected": int(selected.sum()),
                    "helpful": int(((gains > 0) & selected).sum()), "harmful": int(((gains < 0) & selected).sum()),
                    "ties": int(((gains == 0) & selected).sum()),
                })
    ordered = sorted(candidates, key=lambda item: (item["net_character_gain_vs_r83"], -item["harmful"], -item["selected"]), reverse=True)
    best = ordered[0]
    subset = percentiles[:, best["columns"]]
    if best["aggregation"] == "votes":
        chosen = eligible & ((subset >= best["threshold"]).sum(axis=1) >= best["minimum_votes"])
    else:
        aggregate = {"mean": subset.mean(axis=1), "min": subset.min(axis=1), "max": subset.max(axis=1), "median": np.median(subset, axis=1)}[best["aggregation"]]
        chosen = eligible & (aggregate >= best["threshold"])
    final_texts = [candidate if use else base for candidate, base, use in zip(candidate_texts, base_texts, chosen)]
    report = {
        **_metrics(rows, labels, accepted.tolist(), final_texts), **best,
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(np.where(chosen, gains, 0), [str(row["group"]) for row in rows])),
    }
    positive_gains = gains[eligible & (gains > 0)]
    payload = {
        "artifact_kind": "r85_funasr_cap25_score_search", "schema_version": "v1",
        "decision": "FORMALIZE" if report["errors"] <= 1743 and report["group_bootstrap_net_gain_p05"] > 0 else "CONTINUE_RANKER_WORK",
        "eligible_changed_rows": int(eligible.sum()),
        "oracle_gain_vs_r83": int(positive_gains.sum()), "oracle_improved_rows_vs_r83": int(len(positive_gains)),
        "best": report, "top_candidates": ordered[:30], "searched_candidates": len(candidates),
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "score_decisions_sha256": _sha(args.score_decisions), "funasr_cap25_sha256": _sha(args.funasr_cap25),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: payload[key] for key in ("decision", "eligible_changed_rows", "oracle_gain_vs_r83", "best")}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--score-decisions", type=Path, required=True)
    parser.add_argument("--funasr-cap25", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
