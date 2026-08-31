"""Frozen zero-download L0-B span/context confusion channel."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .metrics import cer_stats
from .r97_lightweight_channel import _alignment
from .text import normalize_text


@dataclass(frozen=True)
class L0BFreezeResult:
    root: Path
    model_path: Path
    report_path: Path
    seal_path: Path
    selected_min_support: int
    selected_context_min_support: int
    selected_max_edits: int


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _error_spans(ref: str, hyp: str) -> list[tuple[str, str, str, str]]:
    """Return (source, target, left, right) for contiguous non-match runs."""
    spans: list[tuple[str, str, str, str]] = []
    operations = _alignment(ref, hyp)
    hyp_cursor = 0
    run: list[tuple[str, str, str, int, int]] = []
    run_start = 0
    for item in operations + [("M", "", "", -1, -1)]:
        edit = item[0]
        if edit != "M":
            if not run:
                run_start = hyp_cursor
            run.append(item)
            if edit in {"S", "I"}:
                hyp_cursor += 1
            continue
        if run:
            source = "".join(op[2] for op in run if op[0] in {"S", "I"})
            target = "".join(op[1] for op in run if op[0] in {"S", "D"})
            left = "^" if run_start == 0 else hyp[run_start - 1]
            right = "$" if hyp_cursor == len(hyp) else hyp[hyp_cursor]
            if source != target and (source or target):
                spans.append((source, target, left, right))
            run = []
        if edit == "M" and item[3] >= 0:
            hyp_cursor += 1
    return spans


def train_span_channel(
    metadata: Mapping[str, Mapping[str, Any]],
    decodes: Mapping[str, Mapping[str, str]],
    *,
    training_splits: Sequence[str],
    max_span_chars: int = 2,
) -> dict[str, Any]:
    spans: dict[str, Counter[str]] = defaultdict(Counter)
    contexts: dict[str, Counter[str]] = defaultdict(Counter)
    selected_ids = [
        key for key, row in metadata.items() if str(row["split"]) in set(training_splits)
    ]
    for key in selected_ids:
        ref = normalize_text(metadata[key]["target"])
        for backend in sorted(decodes):
            hyp = normalize_text(decodes[backend][key])
            for source, target, left, right in _error_spans(ref, hyp):
                if len(source) > max_span_chars or len(target) > max_span_chars:
                    continue
                spans[source][target] += 1
                contexts[f"{left}\0{source}\0{right}"][target] += 1
    return {
        "schema_version": "r97_lightweight_l0b_span_channel_v1",
        "training_scope": list(training_splits),
        "training_rows": len(selected_ids),
        "backends": sorted(decodes),
        "max_span_chars": max_span_chars,
        "span_replacements": {
            source: dict(sorted(counts.items())) for source, counts in sorted(spans.items())
        },
        "context_replacements": {
            context: dict(sorted(counts.items())) for context, counts in sorted(contexts.items())
        },
    }


def _replace_at(text: str, index: int, source: str, target: str) -> str:
    return text[:index] + target + text[index + len(source) :]


def _one_edit_candidates(
    text: str,
    model: Mapping[str, Any],
    *,
    min_support: int,
    context_min_support: int,
) -> dict[str, tuple[int, int]]:
    """Map candidate to priority (contextual first, then greater support)."""
    result: dict[str, tuple[int, int]] = {}
    for source, replacements in model["span_replacements"].items():
        if not source:
            continue
        start = 0
        while True:
            index = text.find(source, start)
            if index < 0:
                break
            for target, count in replacements.items():
                if count >= min_support:
                    candidate = _replace_at(text, index, source, target)
                    if candidate:
                        result[candidate] = min(result.get(candidate, (9, 0)), (1, -int(count)))
            start = index + 1
    for encoded, replacements in model["context_replacements"].items():
        left, source, right = encoded.split("\0")
        source_len = len(source)
        for index in range(len(text) + 1):
            if text[index : index + source_len] != source:
                continue
            actual_left = "^" if index == 0 else text[index - 1]
            actual_right = "$" if index + source_len == len(text) else text[index + source_len]
            if actual_left != left or actual_right != right:
                continue
            for target, count in replacements.items():
                if count >= context_min_support:
                    candidate = _replace_at(text, index, source, target)
                    if candidate:
                        result[candidate] = min(result.get(candidate, (9, 0)), (0, -int(count)))
    result.pop(text, None)
    return result


def generate_l0b_candidates(
    raw_texts: Iterable[str],
    model: Mapping[str, Any],
    *,
    min_support: int,
    context_min_support: int,
    max_edits: int,
    candidate_cap: int = 512,
) -> tuple[str, ...]:
    retained = {normalize_text(text) for text in raw_texts if normalize_text(text)}
    frontier = set(retained)
    all_candidates = set(retained)
    for _ in range(max_edits):
        scored: dict[str, tuple[int, int]] = {}
        for text in sorted(frontier):
            for candidate, score in _one_edit_candidates(
                text,
                model,
                min_support=min_support,
                context_min_support=context_min_support,
            ).items():
                if candidate not in all_candidates:
                    scored[candidate] = min(scored.get(candidate, (9, 0)), score)
        ordered = sorted(scored, key=lambda item: (scored[item], len(item), item))[:candidate_cap]
        if not ordered:
            break
        frontier = set(ordered)
        all_candidates.update(ordered)
    return tuple(sorted(all_candidates, key=lambda text: (len(text), text)))


def evaluate_rows(
    row_ids: Sequence[str],
    metadata: Mapping[str, Mapping[str, Any]],
    decodes: Mapping[str, Mapping[str, str]],
    model: Mapping[str, Any],
    *,
    min_support: int,
    context_min_support: int,
    max_edits: int,
    candidate_cap: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    ref_chars = base_errors = expanded_errors = 0
    for key in row_ids:
        row = metadata[key]
        ref = normalize_text(row["target"])
        raw = {backend: normalize_text(values[key]) for backend, values in decodes.items()}
        retained = [text for text in raw.values() if text]
        base = min(cer_stats(ref, text).errors for text in retained)
        candidates = generate_l0b_candidates(
            retained,
            model,
            min_support=min_support,
            context_min_support=context_min_support,
            max_edits=max_edits,
            candidate_cap=candidate_cap,
        )
        expanded = min(cer_stats(ref, text).errors for text in candidates)
        ref_chars += len(ref)
        base_errors += base
        expanded_errors += expanded
        details.append({
            "key": key,
            "parent_id": row["parent_id"],
            "condition": row["augmentation_id"],
            "raw": raw,
            "candidate_count": len(candidates),
            "base_oracle_errors": base,
            "expanded_oracle_errors": expanded,
            "saved_chars": base - expanded,
        })
    saved = base_errors - expanded_errors
    return {
        "rows": len(details),
        "ref_chars": ref_chars,
        "base_oracle_errors": base_errors,
        "base_oracle_cer": base_errors / ref_chars,
        "expanded_oracle_errors": expanded_errors,
        "expanded_oracle_cer": expanded_errors / ref_chars,
        "saved_chars": saved,
        "relative_cer_reduction": saved / base_errors if base_errors else 0.0,
        "improved_rows": sum(row["saved_chars"] > 0 for row in details),
        "empty_candidate_rows": sum(row["candidate_count"] == 0 for row in details),
        "mean_candidate_count": float(np.mean([row["candidate_count"] for row in details])),
    }, details


def _aggregate_fold_metrics(folds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = sum(int(fold["rows"]) for fold in folds)
    ref_chars = sum(int(fold["ref_chars"]) for fold in folds)
    base_errors = sum(int(fold["base_oracle_errors"]) for fold in folds)
    expanded_errors = sum(int(fold["expanded_oracle_errors"]) for fold in folds)
    saved = base_errors - expanded_errors
    return {
        "rows": rows,
        "ref_chars": ref_chars,
        "base_oracle_errors": base_errors,
        "base_oracle_cer": base_errors / ref_chars,
        "expanded_oracle_errors": expanded_errors,
        "expanded_oracle_cer": expanded_errors / ref_chars,
        "saved_chars": saved,
        "relative_cer_reduction": saved / base_errors if base_errors else 0.0,
        "improved_rows": sum(int(fold["improved_rows"]) for fold in folds),
        "empty_candidate_rows": sum(int(fold["empty_candidate_rows"]) for fold in folds),
        "mean_candidate_count": sum(
            float(fold["mean_candidate_count"]) * int(fold["rows"]) for fold in folds
        ) / rows,
    }


def freeze_l0b(
    metadata_path: Path,
    decode_paths: Mapping[str, Path],
    config_path: Path,
    output_root: Path,
) -> L0BFreezeResult:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config.get("schema_version") != "r97_lightweight_l0b_v1":
        raise ValueError("unsupported L0-B config")
    policy = config.get("policy", {})
    if policy.get("network_downloads") != "forbidden" or policy.get("sealed_validation_usage") != "forbidden":
        raise ValueError("L0-B safety policy changed")
    metadata_rows = _read_jsonl(metadata_path)
    metadata = {row["key"]: row for row in metadata_rows}
    if len(metadata) != 200:
        raise ValueError("development metadata coverage mismatch")
    decodes: dict[str, dict[str, str]] = {}
    expected_backends = list(config["development"]["backends"])
    if sorted(decode_paths) != sorted(expected_backends):
        raise ValueError("L0-B requires exactly the frozen three local backends")
    for backend, path in decode_paths.items():
        rows = _read_jsonl(path)
        values = {row["key"]: str(row.get("text", "")) for row in rows}
        if set(values) != set(metadata):
            raise ValueError(f"{backend} decode coverage mismatch")
        decodes[backend] = values

    development = config["development"]
    ids_by_split = {
        split: [key for key, row in metadata.items() if row["split"] == split]
        for split in ("train", "valid", "test")
    }
    trials: list[dict[str, Any]] = []
    use_oof = development.get("selection_protocol") == "leave_one_original_split_out"
    selection_groups = tuple(development.get("selection_groups", ("valid",)))
    for min_support, context_support, max_edits in itertools.product(
        config["search"]["min_support"],
        config["search"]["context_min_support"],
        config["search"]["max_edits"],
    ):
        fold_metrics: list[dict[str, Any]] = []
        for holdout in selection_groups:
            training_splits = (
                tuple(split for split in selection_groups if split != holdout)
                if use_oof else ("train",)
            )
            selection_model = train_span_channel(
                metadata,
                decodes,
                training_splits=training_splits,
                max_span_chars=int(development["max_span_chars"]),
            )
            metrics, _ = evaluate_rows(
                ids_by_split[holdout], metadata, decodes, selection_model,
                min_support=int(min_support),
                context_min_support=int(context_support),
                max_edits=int(max_edits),
                candidate_cap=int(development["candidate_cap"]),
            )
            fold_metrics.append({"holdout": holdout, **metrics})
        metrics = _aggregate_fold_metrics(fold_metrics)
        trials.append({
            "min_support": int(min_support),
            "context_min_support": int(context_support),
            "max_edits": int(max_edits),
            "folds": fold_metrics,
            **metrics,
        })
    chosen = min(trials, key=lambda row: (
        row["expanded_oracle_errors"],
        -row["improved_rows"],
        row["mean_candidate_count"],
        -row["min_support"],
        -row["context_min_support"],
        row["max_edits"],
    ))
    selected = {
        "min_support": chosen["min_support"],
        "context_min_support": chosen["context_min_support"],
        "max_edits": chosen["max_edits"],
        "candidate_cap": int(development["candidate_cap"]),
    }
    diagnostics = {fold["holdout"]: fold for fold in chosen["folds"]}

    final_model = train_span_channel(
        metadata,
        decodes,
        training_splits=tuple(development["final_refit_splits"]),
        max_span_chars=int(development["max_span_chars"]),
    )
    final_model["selected_hyperparameters"] = selected
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    output_root.mkdir(parents=True)
    model_path = output_root / "model.json"
    model_path.write_text(
        json.dumps(final_model, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path = output_root / "development_report.json"
    report = {
        "schema_version": "r97_lightweight_l0b_development_report_v1",
        "selection_scope": (
            "old_pilot_leave_one_original_split_out"
            if use_oof else "old_pilot_valid_only"
        ),
        "old_test_status": "consumed_development",
        "sealed_validation_accessed": False,
        "selected_hyperparameters": selected,
        "selection_trials": trials,
        "diagnostics": diagnostics,
        "final_refit_scope": development["final_refit_splits"],
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    seal_path = output_root / "protocol_seal.json"
    seal = {
        "schema_version": "r97_lightweight_l0b_protocol_seal_v1",
        "status": "FROZEN_BEFORE_BLIND_GENERATION",
        "config_sha256": _sha_file(config_path),
        "metadata_sha256": _sha_file(metadata_path),
        "decode_sha256": {backend: _sha_file(path) for backend, path in sorted(decode_paths.items())},
        "model_sha256": _sha_file(model_path),
        "development_report_sha256": _sha_file(report_path),
        "selected_hyperparameters": selected,
        "blind_holdout_gates": config["blind_holdout"],
        "network_downloads": "forbidden",
        "sealed_validation_accessed": False,
    }
    seal_path.write_text(
        json.dumps(seal, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return L0BFreezeResult(
        root=output_root,
        model_path=model_path,
        report_path=report_path,
        seal_path=seal_path,
        selected_min_support=selected["min_support"],
        selected_context_min_support=selected["context_min_support"],
        selected_max_edits=selected["max_edits"],
    )
