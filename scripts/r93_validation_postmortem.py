"""Audit the sealed R92 validation result without tuning a new policy.

This script is deliberately descriptive: it computes fixed error decompositions and
candidate-oracle headroom, but it does not search thresholds or emit predictions.
Outputs must live outside the sealed R92 directory.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


RAW_SOURCES = ("r3", "primary", "energy", "tse", "sensevoice", "whisper")
DECODE_SOURCES = (
    "qwen_hot50",
    "qwen_nohot",
    "qwen_cap25",
    "firered",
    "whisper_corrected",
    "funasr_hot50",
    "funasr_cap25",
)


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _index(rows: list[dict], path: Path) -> dict[str, dict]:
    result = {str(row["id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate IDs: {path}")
    return result


def _metrics(
    ids: list[str],
    labels: Mapping[str, str | None],
    accepted: Mapping[str, bool],
    texts: Mapping[str, str],
) -> dict[str, int | float]:
    errors = ref_chars = false_accepts = negatives = accepted_rows = 0
    for sample_id in ids:
        is_accepted = bool(accepted[sample_id])
        accepted_rows += int(is_accepted)
        reference = labels[sample_id]
        if reference is None:
            negatives += 1
            false_accepts += int(is_accepted)
            continue
        stat = cer_stats(str(reference), str(texts[sample_id]) if is_accepted else "")
        errors += stat.errors
        ref_chars += stat.ref_chars
    cer = errors / ref_chars
    rr = 1.0 - false_accepts / negatives
    return {
        "overall": ((1.0 - cer) + rr) / 2.0,
        "cer": cer,
        "rr": rr,
        "errors": errors,
        "ref_chars": ref_chars,
        "false_accepts": false_accepts,
        "negative_rows": negatives,
        "accepted_rows": accepted_rows,
    }


def _length_bucket(reference: str | None) -> str:
    if reference is None:
        return "negative"
    length = len(normalize_text(str(reference)))
    if length <= 4:
        return "positive_le_4"
    if length <= 6:
        return "positive_5_6"
    if length <= 12:
        return "positive_7_12"
    return "positive_ge_13"


def build_report(
    labels: dict[str, str | None],
    development_labels: dict[str, str | None],
    predictions: dict[str, dict],
    canonical: dict[str, dict],
    decodes: dict[str, dict[str, str]],
    development_metrics: dict,
) -> dict:
    ids = list(predictions)
    expected = set(ids)
    if set(labels) != expected:
        raise ValueError("validation labels and predictions do not cover the same IDs")
    if not expected.issubset(canonical):
        raise ValueError("canonical input misses validation IDs")
    if any(set(values) != expected for values in decodes.values()):
        raise ValueError("a validation decode does not exactly cover predictions")

    accepted = {sample_id: bool(predictions[sample_id]["accepted"]) for sample_id in ids}
    final_text = {
        sample_id: str(predictions[sample_id].get("recognition_text", ""))
        for sample_id in ids
    }
    final = _metrics(ids, labels, accepted, final_text)

    candidates: dict[str, dict[str, str]] = {}
    for sample_id in ids:
        candidates[sample_id] = {
            source: str(canonical[sample_id].get(f"{source}_text", ""))
            for source in RAW_SOURCES
        }
        candidates[sample_id].update(
            {source: decodes[source][sample_id] for source in DECODE_SOURCES}
        )
    oracle_text = {
        sample_id: (
            ""
            if labels[sample_id] is None
            else min(
                candidates[sample_id].values(),
                key=lambda text: cer_stats(str(labels[sample_id]), text).errors,
            )
        )
        for sample_id in ids
    }
    oracle = _metrics(ids, labels, accepted, oracle_text)

    rejected_positive_ids = [
        sample_id
        for sample_id in ids
        if labels[sample_id] is not None and not accepted[sample_id]
    ]
    accepted_positive_ids = [
        sample_id
        for sample_id in ids
        if labels[sample_id] is not None and accepted[sample_id]
    ]
    rejected_positive_errors = sum(
        cer_stats(str(labels[sample_id]), "").errors
        for sample_id in rejected_positive_ids
    )
    coverage_rows = ranking_rows = matched_rows = 0
    coverage_oracle_errors = ranking_errors = 0
    for sample_id in accepted_positive_ids:
        final_error = cer_stats(str(labels[sample_id]), final_text[sample_id]).errors
        oracle_error = cer_stats(str(labels[sample_id]), oracle_text[sample_id]).errors
        if oracle_error:
            coverage_rows += 1
            coverage_oracle_errors += oracle_error
        elif final_error:
            ranking_rows += 1
            ranking_errors += final_error
        else:
            matched_rows += 1

    accepted_empty = [
        sample_id
        for sample_id in ids
        if accepted[sample_id] and not normalize_text(final_text[sample_id])
    ]
    stage_counts = {
        flag: sum(bool(row.get(flag)) for row in predictions.values())
        for flag in (
            "qwen_selected",
            "r65_firered_selected",
            "r66_rescued",
            "r83_hot50_selected",
            "r89_cap25_selected",
        )
    }
    validation_lengths = Counter(_length_bucket(value) for value in labels.values())
    development_lengths = Counter(
        _length_bucket(value) for value in development_labels.values()
    )
    development_overall = float(development_metrics["overall"])
    development_cer = float(development_metrics["cer"])
    development_rr = float(development_metrics["rr"])
    accepted_selection_regret = (
        int(final["errors"]) - rejected_positive_errors - coverage_oracle_errors
    )

    return {
        "artifact_kind": "r93_sealed_validation_postmortem",
        "schema_version": "v1",
        "policy": {
            "descriptive_only": True,
            "threshold_search_performed": False,
            "new_predictions_emitted": False,
            "r92_remains_sealed": True,
        },
        "development_vs_validation": {
            "development": {
                "overall": development_overall,
                "cer": development_cer,
                "rr": development_rr,
            },
            "validation": final,
            "gap_validation_minus_development": {
                "overall": final["overall"] - development_overall,
                "cer": final["cer"] - development_cer,
                "rr": final["rr"] - development_rr,
            },
        },
        "error_decomposition": {
            "final_errors": final["errors"],
            "rejected_positive_rows": len(rejected_positive_ids),
            "rejected_positive_errors": rejected_positive_errors,
            "accepted_candidate_coverage_gap_rows": coverage_rows,
            "accepted_candidate_oracle_residual_errors": coverage_oracle_errors,
            "accepted_candidate_ranking_gap_rows": ranking_rows,
            "accepted_candidate_ranking_gap_errors": ranking_errors,
            "accepted_selection_regret_errors": accepted_selection_regret,
            "accepted_oracle_matched_rows": matched_rows,
            "all_candidate_oracle": oracle,
            "maximum_existing_candidate_gain_chars": final["errors"] - oracle["errors"],
        },
        "structural_findings": {
            "accepted_empty_text_ids": accepted_empty,
            "accepted_empty_text_count": len(accepted_empty),
            "stage_selected_counts": stage_counts,
            "reference_exact_overlap": len(
                {
                    normalize_text(str(value))
                    for value in development_labels.values()
                    if value is not None
                }
                & {
                    normalize_text(str(value))
                    for value in labels.values()
                    if value is not None
                }
            ),
            "development_length_buckets": dict(sorted(development_lengths.items())),
            "validation_length_buckets": dict(sorted(validation_lengths.items())),
        },
        "training_direction": [
            "candidate_coverage_before_additional_routing_layers",
            "single_joint_candidate_utility_model_with_retain_and_abstain",
            "nested_group_disjoint_oof_for_model_and_threshold_selection",
            "non_empty_candidate_invariant_for_every_override",
            "short_command_and_unseen_expression_stress_slices",
            "rr_floor_as_constraint_not_as_primary_optimization_target",
        ],
    }


def _markdown(report: dict) -> str:
    comparison = report["development_vs_validation"]
    validation = comparison["validation"]
    gap = comparison["gap_validation_minus_development"]
    errors = report["error_decomposition"]
    structural = report["structural_findings"]
    return f"""# R93 sealed-validation postmortem

This is a descriptive audit of the already consumed R92 validation run. It does
not authorize a retry or validation-driven threshold tuning.

## Result and generalization gap

| Metric | development OOF | sealed validation | delta |
|---|---:|---:|---:|
| Overall | {comparison['development']['overall']:.6f} | {validation['overall']:.6f} | {gap['overall']:+.6f} |
| CER | {comparison['development']['cer']:.6f} | {validation['cer']:.6f} | {gap['cer']:+.6f} |
| RR | {comparison['development']['rr']:.6f} | {validation['rr']:.6f} | {gap['rr']:+.6f} |

The RR floor generalized; the missed target is a CER/generalization problem.

## Where the {errors['final_errors']} character errors come from

- False rejection: {errors['rejected_positive_errors']} errors across {errors['rejected_positive_rows']} positive rows.
- Candidate coverage: {errors['accepted_candidate_oracle_residual_errors']} residual errors across {errors['accepted_candidate_coverage_gap_rows']} accepted rows, even with an oracle over all existing candidates.
- Candidate selection regret: {errors['accepted_selection_regret_errors']} avoidable errors relative to the oracle; {errors['accepted_candidate_ranking_gap_errors']} of them are on {errors['accepted_candidate_ranking_gap_rows']} rows where an existing candidate is exactly correct.
- Existing-candidate oracle: Overall {errors['all_candidate_oracle']['overall']:.6f}, leaving only {errors['maximum_existing_candidate_gain_chars']} characters of total selector headroom.

## Structural findings

- Accepted empty text: {structural['accepted_empty_text_count']} rows ({', '.join(structural['accepted_empty_text_ids']) or 'none'}).
- Exact positive-reference overlap between development and validation: {structural['reference_exact_overlap']}.
- Development positive length buckets: `{json.dumps(structural['development_length_buckets'], ensure_ascii=False, sort_keys=True)}`.
- Validation positive length buckets: `{json.dumps(structural['validation_length_buckets'], ensure_ascii=False, sort_keys=True)}`.

## Updated training direction

1. Improve candidate generation and positive recall before adding selector layers.
2. Replace the cascade with one joint candidate-utility model whose choices include retain and abstain.
3. Select model and thresholds only through nested group-disjoint OOF; require group-bootstrap lower bounds.
4. Enforce non-empty override candidates before scoring.
5. Report short-command and unseen-expression stress slices for every experiment.
6. Keep RR as a hard constraint; optimize CER only among policies that satisfy it.
"""


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    path_values = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in path_values):
        raise ValueError("all R93 paths must remain inside the current project")
    sealed_root = (root / "output/r92_r89_frozen_validation_one_shot").resolve()
    if args.output_root.resolve().is_relative_to(sealed_root):
        raise ValueError("R93 outputs cannot modify the sealed R92 directory")
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    development_labels = json.loads(
        args.development_labels.read_text(encoding="utf-8-sig")
    )
    predictions = _index(_read_jsonl(args.predictions), args.predictions)
    canonical = _index(_read_jsonl(args.canonical), args.canonical)
    decodes = {
        source: {
            str(row["id"]): str(row.get("text", ""))
            for row in _read_jsonl(getattr(args, source))
        }
        for source in DECODE_SOURCES
    }
    development_payload = json.loads(
        args.development_result.read_text(encoding="utf-8")
    )
    development_metrics = development_payload.get("report", development_payload)
    report = build_report(
        labels,
        development_labels,
        predictions,
        canonical,
        decodes,
        development_metrics,
    )
    args.output_root.mkdir(parents=True)
    (args.output_root / "postmortem.json").write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (args.output_root / "postmortem.md").write_text(
        _markdown(report), encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--development-labels", type=Path, required=True)
    parser.add_argument("--development-result", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--canonical", type=Path, required=True)
    for source in DECODE_SOURCES:
        parser.add_argument(f"--{source.replace('_', '-')}", dest=source, type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
