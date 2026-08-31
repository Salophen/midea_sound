"""Generate fixed-recipe fold-safe confusion-corrected candidates.

This is a candidate-capacity experiment, not a selector: labels are used only to
fit rules on the other four folds and to report held-fold oracle headroom.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import _sha
from scripts.r71_whisper_confusion_corrector_oof import _apply, _counts, _rules
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


RAW_SOURCES = ("r3", "primary", "energy", "tse", "sensevoice", "whisper")
DECODE_SOURCES = (
    "qwen_hot", "qwen_nohot", "qwen_cap25", "firered",
    "whisper_corrected", "funasr_hot50", "funasr_cap25",
)
SOURCES = (*RAW_SOURCES, *DECODE_SOURCES)
RECIPE = {"max_phrase": 4, "min_count": 2, "purity": 0.7, "min_margin": 1}


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R94 paths must remain inside the current project")
    if args.output.exists() or args.candidates_output.exists():
        raise FileExistsError("R94 artifacts are append-only")

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    ids = [str(row["id"]) for row in rows]
    expected = set(ids)
    canonical = {str(row["id"]): row for row in _read_jsonl(args.canonical)}
    current = {str(row["id"]): row for row in _read_jsonl(args.current_decisions)}
    source_maps = {
        source: {sample_id: str(canonical[sample_id].get(f"{source}_text", "")) for sample_id in ids}
        for source in RAW_SOURCES
    }
    source_maps.update({
        source: {str(row["id"]): str(row.get("text", "")) for row in _read_jsonl(getattr(args, source))}
        for source in DECODE_SOURCES
    })
    if set(labels) != expected or set(current) != expected or any(set(values) != expected for values in source_maps.values()):
        raise ValueError("R94 inputs must exactly cover combined development IDs")
    folds = [int(row["fold"]) for row in rows]
    groups = [str(row["group"]) for row in rows]

    corrected_by_source: dict[str, dict[str, str]] = {}
    reports = {}
    for source, source_map in source_maps.items():
        corrected: dict[str, str] = {}
        fold_rule_counts = []
        for held_fold in range(5):
            train_indexes = [
                index for index in range(len(rows))
                if folds[index] != held_fold and labels[ids[index]] is not None
            ]
            rules = _rules(
                _counts(train_indexes, rows, labels, source_map, RECIPE["max_phrase"]),
                RECIPE,
            )
            fold_rule_counts.append(len(rules))
            for index, sample_id in enumerate(ids):
                if folds[index] == held_fold:
                    corrected[sample_id] = _apply(source_map[sample_id], rules)
        corrected_by_source[source] = corrected
        direct_gain = oracle_gain = helpful = harmful = changed = 0
        for sample_id in ids:
            reference = labels[sample_id]
            if reference is None:
                continue
            old_error = cer_stats(str(reference), source_map[sample_id]).errors
            new_error = cer_stats(str(reference), corrected[sample_id]).errors
            direct_gain += old_error - new_error
            helpful += int(new_error < old_error)
            harmful += int(new_error > old_error)
            changed += int(normalize_text(corrected[sample_id]) != normalize_text(source_map[sample_id]))
            if bool(current[sample_id]["accepted"]):
                current_error = cer_stats(str(reference), str(current[sample_id]["selected_text"])).errors
                oracle_gain += max(0, current_error - new_error)
        reports[source] = {
            "direct_net_gain": direct_gain,
            "oracle_gain_over_r89_accepted": oracle_gain,
            "helpful": helpful,
            "harmful": harmful,
            "changed_positive": changed,
            "fold_rule_counts": fold_rule_counts,
        }

    oracle_gains = np.zeros(len(rows), dtype=np.int32)
    oracle_sources = []
    for index, sample_id in enumerate(ids):
        reference = labels[sample_id]
        if reference is None or not bool(current[sample_id]["accepted"]):
            oracle_sources.append("retain")
            continue
        current_error = cer_stats(str(reference), str(current[sample_id]["selected_text"])).errors
        errors = {
            source: cer_stats(str(reference), corrected_by_source[source][sample_id]).errors
            for source in SOURCES
        }
        source, best_error = min(errors.items(), key=lambda item: (item[1], item[0]))
        if best_error < current_error:
            oracle_gains[index] = current_error - best_error
            oracle_sources.append(source)
        else:
            oracle_sources.append("retain")
    oracle_p05 = float(_bootstrap_gain_p05(oracle_gains, groups))
    union = {
        "net_character_headroom": int(oracle_gains.sum()),
        "group_bootstrap_headroom_p05": oracle_p05,
        "helpful_rows": int((oracle_gains > 0).sum()),
        "source_counts": dict(sorted({source: oracle_sources.count(source) for source in set(oracle_sources)}.items())),
    }
    payload = {
        "artifact_kind": "r94_multisource_confusion_candidates_oof",
        "schema_version": "v1",
        "decision": "PROCEED_TO_NESTED_SELECTOR" if union["net_character_headroom"] >= 30 and oracle_p05 > 0 else "REJECT",
        "fixed_recipe": RECIPE,
        "reports": reports,
        "union_oracle_vs_r89": union,
        "warning": "oracle headroom is a capacity measurement and is not a deployable selection rule",
        "provenance": {
            "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "canonical_sha256": _sha(args.canonical),
            "current_decisions_sha256": _sha(args.current_decisions),
        },
    }
    candidate_rows = [
        {
            "id": sample_id,
            "fold": folds[index],
            "texts": {source: corrected_by_source[source][sample_id] for source in SOURCES},
            "recipe": {"family": "fold_safe_multisource_confusion_corrector", **RECIPE},
        }
        for index, sample_id in enumerate(ids)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.candidates_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.candidates_output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in candidate_rows), encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "union_oracle_vs_r89": union}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "atlas_rows", "canonical", "current_decisions", *DECODE_SOURCES):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
