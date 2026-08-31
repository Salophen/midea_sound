"""Learn fold-safe Whisper substitution rules and emit corrected OOF candidates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from rapidfuzz.distance import Levenshtein


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import _sha
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


CONFIGS = tuple(
    {"max_phrase": max_phrase, "min_count": min_count, "purity": purity, "min_margin": margin}
    for max_phrase in (1, 2, 4)
    for min_count in (2, 3, 4)
    for purity in (0.70, 0.80, 0.90)
    for margin in (1, 2)
)


def _counts(train_indexes, rows, labels, whisper, max_phrase):
    counts = defaultdict(Counter)
    for index in train_indexes:
        sample_id = str(rows[index]["id"])
        source = normalize_text(whisper[sample_id])
        target = normalize_text(str(labels[sample_id]))
        for opcode in Levenshtein.opcodes(source, target):
            if opcode.tag != "replace":
                continue
            left = source[opcode.src_start:opcode.src_end]
            right = target[opcode.dest_start:opcode.dest_end]
            if left and right and left != right and len(left) <= max_phrase and len(right) <= max_phrase:
                counts[left][right] += 1
    return counts


def _rules(counts, config):
    rules = {}
    for source, targets in counts.items():
        ordered = targets.most_common()
        target, count = ordered[0]
        second = ordered[1][1] if len(ordered) > 1 else 0
        total = sum(targets.values())
        if count >= config["min_count"] and count / total >= config["purity"] and count - second >= config["min_margin"]:
            rules[source] = target
    return rules


def _apply(text: str, rules: dict[str, str]) -> str:
    norm = normalize_text(text)
    lengths = sorted({len(source) for source in rules}, reverse=True)
    output = []
    position = 0
    while position < len(norm):
        matched = False
        for length in lengths:
            source = norm[position:position + length]
            if source in rules:
                output.append(rules[source])
                position += length
                matched = True
                break
        if not matched:
            output.append(norm[position])
            position += 1
    return "".join(output)


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R71 paths must remain inside the current project")
    if args.output.exists() or args.candidates_output.exists():
        raise FileExistsError("R71 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item: (len(str(item["id"])), str(item["id"])))
    ids = {str(row["id"]) for row in rows}
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    whisper = {sample_id: str(item["whisper_text"]) for sample_id, item in canonical.items() if sample_id in ids}
    current = {str(item["id"]): item for item in _read_jsonl(args.current_decisions)}
    if ids != set(labels) or ids != set(whisper) or ids != set(current):
        raise ValueError("R71 inputs must exactly cover combined development IDs")
    folds = [int(row["fold"]) for row in rows]
    reports = []
    candidate_cache = {}
    for config_index, config in enumerate(CONFIGS):
        corrected = {}
        fold_rule_counts = []
        for held_fold in range(5):
            train_indexes = [
                index for index, row in enumerate(rows)
                if folds[index] != held_fold and labels[str(row["id"])] is not None
            ]
            counts = _counts(train_indexes, rows, labels, whisper, int(config["max_phrase"]))
            rules = _rules(counts, config)
            fold_rule_counts.append(len(rules))
            for index, row in enumerate(rows):
                if folds[index] == held_fold:
                    sample_id = str(row["id"])
                    corrected[sample_id] = _apply(whisper[sample_id], rules)
        direct_before = direct_after = current_before = current_after = oracle_gain = changed = 0
        helpful = harmful = ties = 0
        for row in rows:
            sample_id = str(row["id"])
            label = labels[sample_id]
            if label is None:
                continue
            ref = str(label)
            old_whisper = cer_stats(ref, whisper[sample_id]).errors
            new_whisper = cer_stats(ref, corrected[sample_id]).errors
            direct_before += old_whisper
            direct_after += new_whisper
            old_current = cer_stats(ref, str(current[sample_id]["text"])).errors
            new_candidate = cer_stats(ref, corrected[sample_id]).errors
            current_before += old_current
            current_after += new_candidate if normalize_text(str(current[sample_id]["text"])) == normalize_text(whisper[sample_id]) else old_current
            oracle_gain += max(0, old_current - new_candidate) if bool(current[sample_id]["accepted"]) else 0
            if corrected[sample_id] != normalize_text(whisper[sample_id]):
                changed += 1
                helpful += new_whisper < old_whisper
                harmful += new_whisper > old_whisper
                ties += new_whisper == old_whisper
        report = {
            "config_index": config_index, "config": config, "fold_rule_counts": fold_rule_counts,
            "direct_whisper_before": direct_before, "direct_whisper_after": direct_after,
            "direct_net_gain": direct_before - direct_after,
            "current_exact_whisper_net_gain": current_before - current_after,
            "oracle_gain_over_current_accepted": oracle_gain,
            "changed_positive": changed, "helpful": helpful, "harmful": harmful, "ties": ties,
        }
        reports.append(report)
        candidate_cache[config_index] = corrected
    best = max(reports, key=lambda item: (item["direct_net_gain"], item["oracle_gain_over_current_accepted"], -item["harmful"]))
    corrected = candidate_cache[int(best["config_index"])]
    candidates = [
        {"id": str(row["id"]), "text": corrected[str(row["id"])], "fold": int(row["fold"]), "recipe": {"family": "fold_safe_whisper_confusion_corrector", **best["config"]}}
        for row in rows
    ]
    payload = {
        "artifact_kind": "r71_whisper_confusion_corrector_oof", "schema_version": "v1",
        "decision": "PROCEED_TO_RANKER" if best["direct_net_gain"] > 0 and best["oracle_gain_over_current_accepted"] >= 8 else "REJECT",
        "best": best, "reports": reports,
        "provenance": {
            "labels_sha256": _sha(args.labels), "atlas_rows_sha256": _sha(args.atlas_rows),
            "canonical_input_sha256": _sha(args.canonical_input_jsonl), "current_decisions_sha256": _sha(args.current_decisions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.candidates_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.candidates_output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in candidates), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "best": best}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--current-decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
