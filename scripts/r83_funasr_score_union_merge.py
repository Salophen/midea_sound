"""Deterministic merge of cross-fitted FunASR classifier/regressor scores."""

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


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R83 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R83 never overwrites artifacts")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    base = {str(row["id"]): row for row in _read_jsonl(args.base_decisions)}
    scores = {str(row["id"]): row for row in _read_jsonl(args.score_decisions)}
    funasr = {str(row["id"]): str(row.get("text", "")) for row in _read_jsonl(args.funasr)}
    ids = {str(row["id"]) for row in rows}
    if any(ids != set(values) for values in (labels, base, scores, funasr)):
        raise ValueError("R83 inputs must exactly cover combined development IDs")

    accepted = []
    texts = []
    gains = []
    decisions = []
    for row in rows:
        sample_id = str(row["id"])
        decision = base[sample_id]
        score_row = scores[sample_id]
        score_values = score_row["scores_by_config"]
        if len(score_values) < 7:
            raise ValueError("R83 requires seven cross-fitted R80 scores")
        accept = bool(decision["accepted"])
        use_funasr = bool(
            accept
            and (float(score_values[0]) >= args.classifier_threshold
                 or float(score_values[6]) >= args.regressor_threshold)
        )
        old_text = str(decision["text"])
        text = funasr[sample_id] if use_funasr else old_text
        if not accept:
            text = ""
        gain = 0 if labels[sample_id] is None else cer_stats(str(labels[sample_id]), old_text).errors - cer_stats(str(labels[sample_id]), text).errors
        accepted.append(accept)
        texts.append(text)
        gains.append(gain)
        decisions.append({
            "id": sample_id, "fold": int(row["fold"]), "group": str(row["group"]),
            "positive": labels[sample_id] is not None, "accepted": accept,
            "classifier_score": float(score_values[0]), "classifier_threshold": args.classifier_threshold,
            "regressor_score": float(score_values[6]), "regressor_threshold": args.regressor_threshold,
            "funasr_selected": use_funasr, "base_text": old_text, "selected_text": text,
            "gain": None if labels[sample_id] is None else int(gain),
        })

    gains_array = np.asarray(gains, dtype=np.int32)
    selected = np.asarray([row["funasr_selected"] for row in decisions], dtype=np.bool_)
    positive = np.asarray([labels[str(row["id"])] is not None for row in rows], dtype=np.bool_)
    changed = gains_array[selected & positive]
    report = {
        **_metrics(rows, labels, accepted, texts),
        "net_character_gain_vs_r68": int(gains_array.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(gains_array, [str(row["group"]) for row in rows])),
        "funasr_selected": int(selected.sum()),
        "helpful": int((changed > 0).sum()), "harmful": int((changed < 0).sum()),
        "ties": int((changed == 0).sum()),
    }
    payload = {
        "artifact_kind": "r83_funasr_score_union_merge", "schema_version": "v1",
        "decision": "PROCEED" if report["overall"] > args.base_overall and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "base_overall": args.base_overall,
        "rule": "config0_classifier >= classifier_threshold OR config6_hist_regressor >= regressor_threshold",
        "report": report,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "base_decisions_sha256": _sha(args.base_decisions), "score_decisions_sha256": _sha(args.score_decisions),
            "funasr_sha256": _sha(args.funasr),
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
    parser.add_argument("--funasr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    parser.add_argument("--classifier-threshold", type=float, default=0.35)
    parser.add_argument("--regressor-threshold", type=float, default=-0.1)
    parser.add_argument("--base-overall", type=float, default=0.8317500354655107)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
