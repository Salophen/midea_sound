"""Merge R66 acceptance rescue with the independent R67 OOF candidate ranking."""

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
        raise ValueError("all R68 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R68 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    acceptance = {str(item["id"]): item for item in _read_jsonl(args.acceptance_decisions)}
    ranking = {str(item["id"]): item for item in _read_jsonl(args.ranker_decisions)}
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(acceptance) or ids != set(ranking):
        raise ValueError("R68 inputs must exactly cover combined development IDs")
    accepted = []
    texts = []
    gains = []
    decisions = []
    for row in rows:
        sample_id = str(row["id"])
        accept = bool(acceptance[sample_id]["accepted"])
        rescued = bool(acceptance[sample_id]["rescued"])
        old_text = str(acceptance[sample_id]["text"])
        text = str(ranking[sample_id]["ranker_best_text"]) if rescued else old_text
        accepted.append(accept)
        texts.append(text)
        label = labels[sample_id]
        gain = 0 if label is None else cer_stats(str(label), old_text).errors - cer_stats(str(label), text).errors
        gains.append(gain)
        decisions.append({
            "id": sample_id, "fold": int(row["fold"]), "group": str(row["group"]),
            "positive": label is not None, "accepted": accept, "rescued": rescued,
            "text": text, "source": ranking[sample_id]["ranker_best_source"] if rescued else "r65_base",
            "gain_vs_r66": None if label is None else int(gain),
        })
    metric = _metrics(rows, labels, accepted, texts)
    gains_array = np.asarray(gains)
    changed = np.asarray([item["rescued"] for item in decisions], dtype=np.bool_)
    positive = np.asarray([item["positive"] for item in decisions], dtype=np.bool_)
    changed_gains = gains_array[changed & positive]
    report = {
        **metric, "net_character_gain_vs_r66": int(gains_array.sum()),
        "group_bootstrap_net_gain_p05": float(
            _bootstrap_gain_p05(gains_array, [str(row["group"]) for row in rows])
        ),
        "rescued": int(changed.sum()), "helpful": int((changed_gains > 0).sum()),
        "harmful": int((changed_gains < 0).sum()), "ties": int((changed_gains == 0).sum()),
    }
    payload = {
        "artifact_kind": "r68_two_stage_rescue_merge", "schema_version": "v1",
        "decision": "PROCEED" if report["overall"] > 0.8309955462547065 and report["group_bootstrap_net_gain_p05"] > 0 else "REJECT",
        "r66_overall": 0.8309955462547065, "report": report,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "acceptance_decisions_sha256": _sha(args.acceptance_decisions),
            "ranker_decisions_sha256": _sha(args.ranker_decisions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in decisions), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "report": report}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--acceptance-decisions", type=Path, required=True)
    parser.add_argument("--ranker-decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
