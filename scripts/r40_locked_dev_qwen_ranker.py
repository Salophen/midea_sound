"""Apply the OOF-locked Qwen prototype ranker to locked development once."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import (
    _common,
    _join,
    _load_labels,
    expand_train_labels,
)
from scripts.r14_baseline_replay import _selection_scores
from scripts.r32_qwen_rescue_oof import (
    _bootstrap_overall_delta_p05,
    _build_matrix,
    _predict_help_probability,
    _read_jsonl,
)
from xh202615.command_corrector import correct_command_text
from xh202615.metrics import cer_stats
from xh202615.r12_candidate_router import predict_router_actions
from xh202615.r12_text_presence import predict_text_presence
from xh202615.r16_overall_policy import (
    apply_action_value_router,
    apply_utility_flips,
    build_utility_matrix,
    predict_action_values,
    predict_flip_utility,
)
from xh202615.r23_dev_protocol import load_r23_dev_manifest
from xh202615.text import normalize_text


COMMAND_CONFIG = {
    "enabled": True,
    "min_similarity": 0.95,
    "max_phrase_changes": 1,
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(text, encoding="utf-8", newline="\n")


def _metric(rows, labels, decisions, texts):
    errors = refs = negatives = correct_rejects = 0
    for index, row in enumerate(rows):
        label = labels[row.id]
        if label is None:
            negatives += 1
            correct_rejects += int(not decisions[index])
            continue
        stat = cer_stats(str(label), texts[index] if decisions[index] else "")
        errors += stat.errors
        refs += stat.ref_chars
    cer = errors / refs
    rr = correct_rejects / negatives
    return {
        "overall": float(((1.0 - cer) + rr) / 2.0),
        "cer": float(cer),
        "rr": float(rr),
        "errors": int(errors),
        "ref_chars": int(refs),
        "false_accepts": int(negatives - correct_rejects),
    }


def _score(model, config, matrix):
    if config["objective"] == "classification":
        return _predict_help_probability(model, matrix)
    return model.predict(matrix)


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R40 paths must remain inside the current project")
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    manifest = load_r23_dev_manifest(args.dev_manifest)
    all_rows, lineage, _split, _roles, groups, records, cache_manifest = _common(args)
    core_parent_ids = sorted(
        sample_id
        for sample_id, item in lineage.items()
        if item.role == "train"
        and item.augmentation_id == "original"
        and manifest.roles_by_id.get(sample_id) == "train_core"
    )
    core_parent_labels = _load_labels(
        args.train_core_labels, core_parent_ids, "train_core"
    )
    core_lineage = {
        sample_id: (item.parent_id, item.augmentation_id, item.role)
        for sample_id, item in lineage.items()
        if item.role == "train" and manifest.roles_by_id.get(sample_id) == "train_core"
    }
    core_labels = expand_train_labels(core_parent_labels, core_lineage)
    all_labels = {row.id: None for row in all_rows}
    all_labels.update(core_labels)
    joined = _join(all_rows, groups, records, cache_manifest, all_labels)
    joined_by_id = {row.id: row for row in joined}
    dev_rows = [
        row
        for row in all_rows
        if manifest.roles_by_id.get(row.id) == "locked_dev"
        and lineage[row.id].augmentation_id == "original"
    ]
    dev_joined = [joined_by_id[row.id] for row in dev_rows]

    baseline_bundle = pickle.loads(args.baseline_bundle.read_bytes())
    ranker = pickle.loads(args.ranker_bundle.read_bytes())
    baseline_rows = _read_jsonl(args.baseline_predictions)
    baseline = {str(item["id"]): item for item in baseline_rows}
    if set(baseline) != {row.id for row in dev_rows}:
        raise ValueError("baseline predictions do not exactly cover locked dev")

    dev_text_scores = predict_text_presence(baseline_bundle["text"], dev_rows)
    dev_gate_scores = _selection_scores(
        baseline_bundle["gate"],
        baseline_bundle["selection"],
        dev_joined,
        dev_text_scores,
    )
    dev_base = np.asarray(
        dev_gate_scores >= float(baseline_bundle["gate_threshold"]), dtype=np.bool_
    )
    dev_incumbents = predict_router_actions(
        baseline_bundle["router"], dev_rows, dev_joined
    )
    dev_action_values = predict_action_values(
        baseline_bundle["action_value_router"],
        dev_rows,
        dev_joined,
        dev_incumbents,
    )
    dev_actions = apply_action_value_router(
        dev_incumbents,
        dev_action_values,
        margin=float(baseline_bundle["action_margin"]),
    )
    utility_matrix, utility_schema = build_utility_matrix(
        dev_rows,
        dev_joined,
        dev_gate_scores,
        dev_base,
        dev_incumbents,
        dev_actions,
        dev_action_values,
        gate_threshold=float(baseline_bundle["gate_threshold"]),
        action_margin=float(baseline_bundle["action_margin"]),
    )
    flip_scores = predict_flip_utility(
        baseline_bundle["utility_flip_policy"],
        utility_matrix,
        utility_schema,
        dev_base,
    )
    baseline_decisions = apply_utility_flips(
        dev_base,
        flip_scores,
        accepted_threshold=float(baseline_bundle["accepted_threshold"]),
        rejected_threshold=float(baseline_bundle["rejected_threshold"]),
    )
    for index, row in enumerate(dev_rows):
        frozen = baseline[row.id]
        if (
            bool(frozen["accepted"]) != bool(baseline_decisions[index])
            or str(frozen["router_action"]) != dev_actions[index]
        ):
            raise ValueError(f"baseline replay drift for {row.id}")

    qwen_rows = _read_jsonl(args.qwen_decode)
    qwen = {str(item["id"]): item for item in qwen_rows}
    if len(qwen) != len(qwen_rows) or set(qwen) != {row.id for row in dev_rows}:
        raise ValueError("Qwen decode does not exactly cover locked dev")
    hotwords = tuple(args.hotwords_file.read_text(encoding="utf-8-sig").split())
    prototypes = tuple(ranker["prototype_labels"])
    prototypes_by_id = {row.id: prototypes for row in dev_rows}
    hotwords_by_id = {row.id: hotwords for row in dev_rows}
    matrix, schema = _build_matrix(
        dev_rows,
        utility_matrix,
        utility_schema,
        qwen,
        hotwords_by_id,
        baseline_decisions,
        dev_actions,
        prototypes_by_id=prototypes_by_id,
    )
    if tuple(schema) != tuple(ranker["feature_schema"]):
        raise ValueError("R40 feature schema differs from the OOF-locked ranker")
    accepted_scores = _score(
        ranker["accepted_model"], ranker["accepted_config"], matrix
    )
    rejected_scores = _score(
        ranker["rejected_model"], ranker["rejected_config"], matrix
    )

    final_decisions = []
    final_texts = []
    predictions = []
    for index, row in enumerate(dev_rows):
        qtext = str(qwen[row.id].get("text", ""))
        qnorm = normalize_text(qtext)
        guard = bool(
            qnorm and len(qnorm) <= int(ranker["max_qwen_normalized_chars"])
        )
        if baseline_decisions[index]:
            use_qwen = bool(
                guard and accepted_scores[index] >= ranker["accepted_threshold"]
            )
            accepted = True
            text = qtext if use_qwen else row.texts[dev_actions[index]]
            route = "qwen" if use_qwen else dev_actions[index]
        else:
            use_qwen = bool(
                guard and rejected_scores[index] >= ranker["rejected_threshold"]
            )
            accepted = use_qwen
            text = qtext if use_qwen else ""
            route = "qwen" if use_qwen else dev_actions[index]
        final_decisions.append(bool(accepted))
        final_texts.append(text)
        predictions.append(
            {
                "id": row.id,
                "group": manifest.groups_by_id[row.id],
                "baseline_accepted": bool(baseline_decisions[index]),
                "accepted": bool(accepted),
                "baseline_action": dev_actions[index],
                "final_action": route,
                "recognition_text": text,
                "qwen_accepted_score": float(accepted_scores[index]),
                "qwen_rejected_score": float(rejected_scores[index]),
                "qwen_guard": guard,
            }
        )

    predictions_path = args.output_root / "locked_dev_predictions_frozen.jsonl"
    _write_new(
        predictions_path,
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in predictions
        ),
    )
    attestation = {
        "artifact_kind": "r40_locked_dev_prelabel_freeze",
        "schema_version": "v1",
        "locked_dev_row_count": len(dev_rows),
        "predictions_sha256": _sha(predictions_path),
        "baseline_bundle_sha256": _sha(args.baseline_bundle),
        "baseline_predictions_sha256": _sha(args.baseline_predictions),
        "ranker_bundle_sha256": _sha(args.ranker_bundle),
        "qwen_decode_sha256": _sha(args.qwen_decode),
        "hotwords_sha256": _sha(args.hotwords_file),
        "dev_manifest_sha256": _sha(args.dev_manifest),
        "train_core_labels_sha256": _sha(args.train_core_labels),
    }
    attestation_path = args.output_root / "prelabel_freeze.json"
    _write_new(
        attestation_path,
        json.dumps(attestation, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )

    # Locked labels are opened only after immutable predictions and provenance exist.
    labels = _load_labels(
        args.locked_dev_labels, [row.id for row in dev_rows], "locked_dev"
    )
    baseline_texts = [
        row.texts[dev_actions[index]] if baseline_decisions[index] else ""
        for index, row in enumerate(dev_rows)
    ]
    baseline_metrics = _metric(dev_rows, labels, baseline_decisions, baseline_texts)
    final_metrics = _metric(dev_rows, labels, final_decisions, final_texts)
    corrected_texts = []
    command_changed = 0
    for accepted, text in zip(final_decisions, final_texts):
        result = correct_command_text(text, COMMAND_CONFIG) if accepted else None
        corrected_texts.append(result.text if result is not None else "")
        command_changed += int(result is not None and result.changed)
    corrected_metrics = _metric(
        dev_rows, labels, final_decisions, corrected_texts
    )

    helpful = harmful = ties = 0
    for index, row in enumerate(dev_rows):
        label = labels[row.id]
        changed = (
            final_decisions[index] != baseline_decisions[index]
            or final_texts[index] != baseline_texts[index]
        )
        if label is None or not changed:
            continue
        before = cer_stats(str(label), baseline_texts[index]).errors
        after = cer_stats(str(label), final_texts[index]).errors
        helpful += int(after < before)
        harmful += int(after > before)
        ties += int(after == before)
    bootstrap_p05 = _bootstrap_overall_delta_p05(
        dev_rows,
        labels,
        [manifest.groups_by_id[row.id] for row in dev_rows],
        baseline_decisions,
        dev_actions,
        final_decisions,
        final_texts,
    )
    payload = {
        "artifact_kind": "r40_locked_dev_qwen_ranker",
        "schema_version": "v1",
        "decision": (
            "TARGET_MET"
            if final_metrics["overall"] >= 0.81 and final_metrics["rr"] >= 0.94
            else "CONTINUE_DEVELOPMENT"
        ),
        "target": {"overall": 0.81, "rr_floor": 0.94},
        "baseline_raw": baseline_metrics,
        "qwen_ranker_raw": final_metrics,
        "qwen_ranker_fixed_command_corrector": corrected_metrics,
        "command_changed_count": command_changed,
        "delta_overall": final_metrics["overall"] - baseline_metrics["overall"],
        "group_bootstrap_delta_overall_p05": bootstrap_p05,
        "accepted_qwen_switches": sum(
            item["final_action"] == "qwen" and item["baseline_accepted"]
            for item in predictions
        ),
        "rejected_qwen_rescues": sum(
            item["final_action"] == "qwen" and not item["baseline_accepted"]
            for item in predictions
        ),
        "helpful": helpful,
        "harmful": harmful,
        "ties": ties,
        "prelabel_freeze_sha256": _sha(attestation_path),
        "locked_dev_labels_sha256": _sha(args.locked_dev_labels),
    }
    result_path = args.output_root / "result.json"
    _write_new(
        result_path,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    print(
        json.dumps(
            {
                "decision": payload["decision"],
                "baseline": baseline_metrics,
                "final": final_metrics,
                "bootstrap_p05": bootstrap_p05,
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-core-labels", type=Path, required=True)
    parser.add_argument("--locked-dev-labels", type=Path, required=True)
    parser.add_argument("--baseline-bundle", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--ranker-bundle", type=Path, required=True)
    parser.add_argument("--qwen-decode", type=Path, required=True)
    parser.add_argument("--hotwords-file", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
