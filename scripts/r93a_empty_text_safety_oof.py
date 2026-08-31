"""Zero-parameter OOF replay: accepted empty text is converted to reject."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import _metrics, _sha
from xh202615.r93_safety import reject_empty_accepted_texts


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R93-A paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R93-A artifacts are append-only")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    decisions = {str(row["id"]): row for row in _read_jsonl(args.r89_decisions)}
    ids = [str(row["id"]) for row in rows]
    if set(ids) != set(labels) or set(ids) != set(decisions):
        raise ValueError("R93-A inputs must exactly cover combined development IDs")
    accepted = [bool(decisions[sample_id]["accepted"]) for sample_id in ids]
    texts = [str(decisions[sample_id].get("selected_text", "")) for sample_id in ids]
    safe_accepted, changed = reject_empty_accepted_texts(accepted, texts)
    baseline = _metrics(rows, labels, accepted, texts)
    final_texts = [text if safe_accepted[index] else "" for index, text in enumerate(texts)]
    final = _metrics(rows, labels, safe_accepted, final_texts)
    safe_rows = [
        {
            "id": sample_id,
            "fold": int(rows[index]["fold"]),
            "group": str(rows[index]["group"]),
            "accepted": bool(safe_accepted[index]),
            "recognition_text": final_texts[index],
            "empty_text_rejected": bool(accepted[index] and not safe_accepted[index]),
        }
        for index, sample_id in enumerate(ids)
    ]
    adopt = (
        changed > 0
        and final["errors"] <= baseline["errors"]
        and final["false_accepts"] <= baseline["false_accepts"]
        and final["rr"] >= 0.94
    )
    payload = {
        "artifact_kind": "r93a_empty_text_safety_oof",
        "schema_version": "v1",
        "decision": "ADOPT" if adopt else "REJECT",
        "rule": "accepted := accepted AND bool(normalize_text(recognition_text))",
        "label_free_rule": True,
        "baseline": baseline,
        "report": {**final, "empty_text_rejected": changed},
        "provenance": {
            "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "r89_decisions_sha256": _sha(args.r89_decisions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.decisions_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in safe_rows), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "report": payload["report"]}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--r89-decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
