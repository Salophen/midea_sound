"""Measure incremental OOF capacity from the frozen synthetic L0-B channel.

The R94 candidate bundle is already fold-safe.  The added channel was trained
only on synthetic development audio and frozen before its independent blind
test, so no combined-development label is used to create these candidates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.r16_overall_policy import _bootstrap_gain_p05
from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import _sha
from xh202615.metrics import cer_stats
from xh202615.r97_lightweight_l0b import generate_l0b_candidates
from xh202615.text import normalize_text


CAPACITY_GATES = {
    "incremental_saved_chars_min": 20,
    "incremental_helpful_rows_min": 15,
    "group_bootstrap_incremental_gain_p05_min_exclusive": 0,
    "empty_candidate_rows_max": 0,
}


def _row_capacity(
    reference: str,
    retained: str,
    source_texts: Sequence[str],
    model: Mapping[str, Any],
    hyperparameters: Mapping[str, int],
) -> dict[str, Any]:
    existing = {normalize_text(retained)}
    existing.update(normalize_text(text) for text in source_texts)
    existing.discard("")
    expanded = set(existing)
    for text in sorted(existing):
        expanded.update(generate_l0b_candidates([text], model, **hyperparameters))
    current_error = cer_stats(reference, normalize_text(retained)).errors
    existing_error = min(cer_stats(reference, text).errors for text in existing)
    expanded_error = min(cer_stats(reference, text).errors for text in expanded)
    return {
        "current_errors": current_error,
        "existing_oracle_errors": existing_error,
        "expanded_oracle_errors": expanded_error,
        "existing_headroom_chars": current_error - existing_error,
        "incremental_saved_chars": existing_error - expanded_error,
        "total_headroom_chars": current_error - expanded_error,
        "existing_candidate_count": len(existing),
        "expanded_candidate_count": len(expanded),
        "new_candidate_count": len(expanded - existing),
    }


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R98 paths must remain inside the current project")
    if args.output.exists() or args.rows_output.exists():
        raise FileExistsError("R98 artifacts are append-only")
    protocol = json.loads(args.protocol_seal.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_BLIND_GENERATION":
        raise ValueError("R98 requires the pre-blind frozen L0-B protocol")
    if protocol.get("model_sha256") != _sha(args.model):
        raise ValueError("R98 model differs from the frozen L0-B model")
    if protocol.get("sealed_validation_accessed") is not False:
        raise ValueError("sealed validation policy changed")
    model = json.loads(args.model.read_text(encoding="utf-8"))
    hyperparameters = dict(protocol["selected_hyperparameters"])

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    atlas = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    current = {str(row["id"]): row for row in _read_jsonl(args.current_decisions)}
    bundle = {str(row["id"]): row for row in _read_jsonl(args.candidate_bundle)}
    ids = [str(row["id"]) for row in atlas]
    expected = set(ids)
    if set(labels) != expected or set(current) != expected or set(bundle) != expected:
        raise ValueError("R98 inputs must exactly cover combined development IDs")

    gains = np.zeros(len(ids), dtype=np.int32)
    capacity_rows: list[dict[str, Any]] = []
    evaluated = empty_candidate_rows = 0
    for index, sample_id in enumerate(ids):
        reference = labels[sample_id]
        decision = current[sample_id]
        row: dict[str, Any] = {
            "id": sample_id,
            "fold": int(atlas[index]["fold"]),
            "group": str(atlas[index]["group"]),
            "eligible": False,
            "incremental_saved_chars": 0,
        }
        if reference is not None and bool(decision["accepted"]):
            retained = str(decision.get("recognition_text", ""))
            source_texts = [str(text) for text in bundle[sample_id]["texts"].values()]
            if retained and any(normalize_text(text) for text in source_texts):
                result = _row_capacity(str(reference), retained, source_texts, model, hyperparameters)
                row.update({"eligible": True, **result})
                gains[index] = int(result["incremental_saved_chars"])
                evaluated += 1
                empty_candidate_rows += int(result["expanded_candidate_count"] == 0)
        capacity_rows.append(row)

    groups = [str(row["group"]) for row in atlas]
    p05 = float(_bootstrap_gain_p05(gains, groups))
    helpful = int((gains > 0).sum())
    report = {
        "evaluated_accepted_positive_rows": evaluated,
        "incremental_saved_chars": int(gains.sum()),
        "incremental_helpful_rows": helpful,
        "group_bootstrap_incremental_gain_p05": p05,
        "empty_candidate_rows": empty_candidate_rows,
        "mean_new_candidate_count": float(np.mean([
            row.get("new_candidate_count", 0) for row in capacity_rows if row["eligible"]
        ])),
        "existing_oracle_headroom_chars": int(sum(
            row.get("existing_headroom_chars", 0) for row in capacity_rows
        )),
        "total_oracle_headroom_chars": int(sum(
            row.get("total_headroom_chars", 0) for row in capacity_rows
        )),
    }
    passed = (
        report["incremental_saved_chars"] >= CAPACITY_GATES["incremental_saved_chars_min"]
        and report["incremental_helpful_rows"] >= CAPACITY_GATES["incremental_helpful_rows_min"]
        and p05 > CAPACITY_GATES["group_bootstrap_incremental_gain_p05_min_exclusive"]
        and empty_candidate_rows <= CAPACITY_GATES["empty_candidate_rows_max"]
    )
    payload = {
        "artifact_kind": "r98_external_frozen_channel_capacity_oof",
        "schema_version": "v1",
        "decision": "PROCEED_TO_SELECTOR" if passed else "STOP_BEFORE_SELECTOR",
        "protocol": "R94 fold-safe candidates plus label-free synthetic-frozen L0-B expansion",
        "warning": "oracle capacity is not a deployable selection rule",
        "report": report,
        "gates": CAPACITY_GATES,
        "provenance": {
            "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "current_decisions_sha256": _sha(args.current_decisions),
            "candidate_bundle_sha256": _sha(args.candidate_bundle),
            "model_sha256": _sha(args.model),
            "protocol_seal_sha256": _sha(args.protocol_seal),
        },
        "sealed_validation_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.rows_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    args.rows_output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in capacity_rows),
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({"decision": payload["decision"], "report": report}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--current-decisions", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--protocol-seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
