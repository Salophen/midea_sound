"""Build a decision-level error atlas from strict Qwen ranker OOF diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r32_qwen_rescue_oof import _read_jsonl
from xh202615.metrics import cer_stats
from xh202615.postprocess import has_command_context
from xh202615.text import normalize_text


NUMBER_RE = re.compile(r"[0-9一二三四五六七八九十百千万两半]")
ACTION_TERMS = (
    "打开", "开启", "关闭", "关掉", "播放", "停止", "调高", "调低",
    "调到", "调为", "升高", "降低", "拉开", "拉上", "升起", "降下",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(text, encoding="utf-8", newline="\n")


def _bucket(reference: str) -> dict[str, object]:
    normalized = normalize_text(reference)
    return {
        "reference_length": len(normalized),
        "length_bucket": "short" if len(normalized) <= 8 else "long",
        "command_context": bool(has_command_context(normalized)),
        "has_number": bool(NUMBER_RE.search(normalized)),
        "multi_action": sum(term in normalized for term in ACTION_TERMS) >= 2,
    }


def _metric(errors: int, refs: int, false_accepts: int, negatives: int):
    cer = errors / refs
    rr = 1.0 - false_accepts / negatives
    return {
        "overall": ((1.0 - cer) + rr) / 2.0,
        "cer": cer,
        "rr": rr,
        "errors": errors,
        "ref_chars": refs,
        "false_accepts": false_accepts,
        "negative_rows": negatives,
    }


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R47 paths must remain inside the current project")
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    result = json.loads(args.oof_result.read_text(encoding="utf-8"))
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    canonical = {str(row["id"]): row for row in _read_jsonl(args.canonical_input_jsonl)}
    qwen = {str(row["id"]): row for row in _read_jsonl(args.qwen_decode)}
    diagnostics = result["diagnostics"]
    if {str(row["id"]) for row in diagnostics} != set(labels):
        raise ValueError("diagnostics do not exactly cover development labels")

    rows = []
    totals = Counter()
    category_counts = Counter()
    category_errors = Counter()
    fold_stats = defaultdict(Counter)
    slice_stats = defaultdict(Counter)
    for item in diagnostics:
        sample_id = str(item["id"])
        label = labels[sample_id]
        baseline_accepted = bool(item["baseline_accepted"])
        qwen_selected = bool(item["qwen_selected"])
        final_accepted = baseline_accepted or qwen_selected
        fold = int(item["fold"])
        if label is None:
            baseline_fa = int(baseline_accepted)
            final_fa = int(final_accepted)
            category = (
                "qwen_new_false_accept"
                if qwen_selected and not baseline_accepted
                else "baseline_false_accept"
                if baseline_accepted
                else "correct_reject"
            )
            row = {
                **item,
                "category": category,
                "final_accepted": final_accepted,
                "baseline_false_accept": bool(baseline_fa),
                "final_false_accept": bool(final_fa),
                "reference": None,
                "qwen_text": str(qwen[sample_id].get("text", "")),
                "recoverable_gain": 0,
            }
            totals["negative_rows"] += 1
            totals["baseline_false_accepts"] += baseline_fa
            totals["final_false_accepts"] += final_fa
            fold_stats[fold]["negative_rows"] += 1
            fold_stats[fold]["baseline_false_accepts"] += baseline_fa
            fold_stats[fold]["final_false_accepts"] += final_fa
            category_counts[category] += 1
            rows.append(row)
            continue

        reference = str(label)
        baseline_error = int(item["baseline_error"])
        qwen_error = int(item["qwen_error"])
        six_oracle_error = int(item["six_oracle_error"])
        final_error = int(item["final_error"])
        seven_oracle_error = min(six_oracle_error, qwen_error)
        recoverable_gain = final_error - seven_oracle_error
        if qwen_selected and qwen_error > baseline_error:
            category = "qwen_harmful_selection"
        elif not qwen_selected and qwen_error < final_error:
            category = "qwen_beneficial_but_missed"
        elif final_error > six_oracle_error:
            category = "base_candidate_ranking_gap"
        elif seven_oracle_error > 0:
            category = "candidate_coverage_gap"
        else:
            category = "oracle_matched"
        slices = _bucket(reference)
        row = {
            **item,
            **slices,
            "category": category,
            "final_accepted": final_accepted,
            "reference": reference,
            "qwen_text": str(qwen[sample_id].get("text", "")),
            "baseline_text": (
                str(canonical[sample_id][f"{item['baseline_action']}_text"])
                if baseline_accepted
                else ""
            ),
            "seven_oracle_error": seven_oracle_error,
            "recoverable_gain": recoverable_gain,
        }
        ref_chars = cer_stats(reference, "").ref_chars
        totals["positive_rows"] += 1
        totals["ref_chars"] += ref_chars
        totals["baseline_errors"] += baseline_error
        totals["final_errors"] += final_error
        totals["six_oracle_errors"] += six_oracle_error
        totals["seven_oracle_errors"] += seven_oracle_error
        totals["qwen_errors"] += qwen_error
        totals["ranking_headroom_chars"] += recoverable_gain
        totals["recognition_headroom_chars"] += seven_oracle_error
        category_counts[category] += 1
        category_errors[category] += final_error
        fold_stats[fold]["positive_rows"] += 1
        fold_stats[fold]["ref_chars"] += ref_chars
        fold_stats[fold]["baseline_errors"] += baseline_error
        fold_stats[fold]["final_errors"] += final_error
        for name in ("length_bucket", "command_context", "has_number", "multi_action"):
            key = f"{name}={slices[name]}"
            slice_stats[key]["rows"] += 1
            slice_stats[key]["ref_chars"] += ref_chars
            slice_stats[key]["errors"] += final_error
            slice_stats[key]["oracle_errors"] += seven_oracle_error
        rows.append(row)

    baseline = _metric(
        totals["baseline_errors"],
        totals["ref_chars"],
        totals["baseline_false_accepts"],
        totals["negative_rows"],
    )
    final = _metric(
        totals["final_errors"],
        totals["ref_chars"],
        totals["final_false_accepts"],
        totals["negative_rows"],
    )
    top_recoverable = sorted(
        (row for row in rows if row.get("recoverable_gain", 0) > 0),
        key=lambda row: (-row["recoverable_gain"], row["id"]),
    )[:50]
    payload = {
        "artifact_kind": "r47_strict_oof_error_atlas",
        "schema_version": "v1",
        "baseline": baseline,
        "final": final,
        "candidate_oracle": {
            "six_candidate_errors": totals["six_oracle_errors"],
            "six_plus_qwen_errors": totals["seven_oracle_errors"],
            "ranking_headroom_chars": totals["ranking_headroom_chars"],
            "recognition_headroom_chars": totals["recognition_headroom_chars"],
        },
        "categories": {
            key: {"rows": category_counts[key], "final_errors": category_errors[key]}
            for key in sorted(category_counts)
        },
        "folds": {str(key): dict(value) for key, value in sorted(fold_stats.items())},
        "slices": {key: dict(value) for key, value in sorted(slice_stats.items())},
        "top_recoverable": top_recoverable,
        "provenance": {
            "oof_result_sha256": _sha(args.oof_result),
            "labels_sha256": _sha(args.labels),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "qwen_decode_sha256": _sha(args.qwen_decode),
        },
    }
    rows_path = args.output_root / "rows.jsonl"
    _write_new(
        rows_path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )
    payload["rows_sha256"] = _sha(rows_path)
    _write_new(
        args.output_root / "atlas.json",
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )

    lines = [
        "# R47 strict OOF error atlas",
        "",
        f"- Overall: {final['overall']:.6f} (baseline {baseline['overall']:.6f})",
        f"- CER: {final['cer']:.6f}; RR: {final['rr']:.6f}",
        f"- Ranking headroom: {totals['ranking_headroom_chars']} characters",
        f"- Recognition headroom after seven-candidate oracle: {totals['recognition_headroom_chars']} characters",
        "",
        "## Categories",
        "",
        "| Category | Rows | Final errors |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| {key} | {category_counts[key]} | {category_errors[key]} |"
        for key in sorted(category_counts)
    )
    _write_new(args.output_root / "atlas.md", "\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "overall": final["overall"],
                "ranking_headroom_chars": totals["ranking_headroom_chars"],
                "recognition_headroom_chars": totals["recognition_headroom_chars"],
                "categories": dict(category_counts),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-result", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-decode", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
