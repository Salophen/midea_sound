"""Character confusion channel trained only on the R97 synthetic train split."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .metrics import cer_stats
from .text import normalize_text


@dataclass(frozen=True)
class ChannelResult:
    root: Path
    report_path: Path
    model_path: Path
    candidates_path: Path
    decision: str
    test_saved_chars: int
    test_relative_cer_reduction: float
    test_improved_rows: int


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _alignment(ref: str, hyp: str) -> list[tuple[str, str, str, int, int]]:
    """Return deterministic edit operations as (op, ref_char, hyp_char, i, j)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0], op[i][0] = i, "D"
    for j in range(1, m + 1):
        dp[0][j], op[0][j] = j, "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j], op[i][j] = dp[i - 1][j - 1], "M"
            else:
                dp[i][j], op[i][j] = min(
                    (dp[i - 1][j - 1] + 1, "S"),
                    (dp[i - 1][j] + 1, "D"),
                    (dp[i][j - 1] + 1, "I"),
                    key=lambda item: item[0],
                )
    result: list[tuple[str, str, str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        current = op[i][j]
        if current in {"M", "S"}:
            result.append((current, ref[i - 1], hyp[j - 1], i - 1, j - 1))
            i -= 1
            j -= 1
        elif current == "D":
            result.append((current, ref[i - 1], "", i - 1, j))
            i -= 1
        elif current == "I":
            result.append((current, "", hyp[j - 1], i, j - 1))
            j -= 1
        else:
            raise AssertionError("broken alignment backtrace")
    return list(reversed(result))


def train_confusion_channel(
    metadata: Mapping[str, Mapping[str, Any]],
    decodes: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    substitutions: dict[str, Counter[str]] = defaultdict(Counter)
    drops: Counter[str] = Counter()
    insertions: dict[str, Counter[str]] = defaultdict(Counter)
    train_ids = [key for key, row in metadata.items() if row["split"] == "train"]
    for key in train_ids:
        ref = normalize_text(metadata[key]["target"])
        for backend in sorted(decodes):
            hyp = normalize_text(decodes[backend][key])
            for edit, ref_char, hyp_char, _, hyp_index in _alignment(ref, hyp):
                if edit == "S":
                    substitutions[hyp_char][ref_char] += 1
                elif edit == "I":
                    drops[hyp_char] += 1
                elif edit == "D":
                    left = "^" if hyp_index == 0 else hyp[hyp_index - 1]
                    right = "$" if hyp_index == len(hyp) else hyp[hyp_index]
                    insertions[f"{left}\0{right}"][ref_char] += 1
    return {
        "schema_version": "r97_lightweight_confusion_channel_v1",
        "training_scope": "synthetic_train_only",
        "train_rows": len(train_ids),
        "backends": sorted(decodes),
        "substitutions": {source: dict(sorted(counts.items())) for source, counts in sorted(substitutions.items())},
        "drops": dict(sorted(drops.items())),
        "insertions": {context: dict(sorted(counts.items())) for context, counts in sorted(insertions.items())},
    }


def _one_edit_candidates(text: str, model: Mapping[str, Any], min_support: int) -> set[str]:
    candidates: set[str] = set()
    substitutions = model["substitutions"]
    drops = model["drops"]
    insertions = model["insertions"]
    for index, char in enumerate(text):
        for replacement, count in substitutions.get(char, {}).items():
            if count >= min_support and replacement != char:
                candidates.add(text[:index] + replacement + text[index + 1 :])
        if drops.get(char, 0) >= min_support and len(text) > 1:
            candidates.add(text[:index] + text[index + 1 :])
    for index in range(len(text) + 1):
        left = "^" if index == 0 else text[index - 1]
        right = "$" if index == len(text) else text[index]
        for inserted, count in insertions.get(f"{left}\0{right}", {}).items():
            if count >= min_support:
                candidates.add(text[:index] + inserted + text[index:])
    return {candidate for candidate in candidates if candidate}


def generate_candidates(
    raw_texts: Iterable[str], model: Mapping[str, Any], *, min_support: int, max_edits: int
) -> tuple[str, ...]:
    retained = {normalize_text(text) for text in raw_texts if normalize_text(text)}
    frontier = set(retained)
    all_candidates = set(retained)
    for _ in range(max_edits):
        next_frontier: set[str] = set()
        for text in sorted(frontier):
            next_frontier.update(_one_edit_candidates(text, model, min_support))
        next_frontier -= all_candidates
        if not next_frontier:
            break
        all_candidates.update(sorted(next_frontier)[:512])
        frontier = set(sorted(next_frontier)[:512])
    return tuple(sorted(all_candidates, key=lambda text: (len(text), text)))


def _split_result(
    split: str,
    metadata: Mapping[str, Mapping[str, Any]],
    decodes: Mapping[str, Mapping[str, str]],
    model: Mapping[str, Any],
    *,
    min_support: int,
    max_edits: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    base_errors = expanded_errors = ref_chars = 0
    for key, row in metadata.items():
        if row["split"] != split:
            continue
        ref = normalize_text(row["target"])
        raw = {backend: normalize_text(values[key]) for backend, values in decodes.items()}
        raw_candidates = tuple(text for text in raw.values() if text)
        base = min(cer_stats(ref, text).errors for text in raw_candidates)
        candidates = generate_candidates(raw_candidates, model, min_support=min_support, max_edits=max_edits)
        expanded = min(cer_stats(ref, text).errors for text in candidates)
        base_errors += base
        expanded_errors += expanded
        ref_chars += len(ref)
        details.append(
            {
                "key": key,
                "split": split,
                "parent_id": row["parent_id"],
                "condition": row["augmentation_id"],
                "raw": raw,
                "candidate_count": len(candidates),
                "candidates": list(candidates),
                "base_oracle_errors": base,
                "expanded_oracle_errors": expanded,
                "saved_chars": base - expanded,
            }
        )
    saved = base_errors - expanded_errors
    result = {
        "rows": len(details),
        "ref_chars": ref_chars,
        "base_oracle_errors": base_errors,
        "base_oracle_cer": base_errors / ref_chars,
        "expanded_oracle_errors": expanded_errors,
        "expanded_oracle_cer": expanded_errors / ref_chars,
        "saved_chars": saved,
        "relative_cer_reduction": saved / base_errors if base_errors else 0.0,
        "improved_rows": sum(item["saved_chars"] > 0 for item in details),
        "empty_candidate_rows": sum(item["candidate_count"] == 0 for item in details),
        "mean_candidate_count": float(np.mean([item["candidate_count"] for item in details])),
    }
    return result, details


def _bootstrap_p05(details: Sequence[Mapping[str, Any]], *, seed: int, replicates: int = 2000) -> float:
    groups: dict[str, int] = {}
    for row in details:
        groups[row["parent_id"]] = groups.get(row["parent_id"], 0) + int(row["saved_chars"])
    values = np.asarray([groups[key] for key in sorted(groups)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(replicates, len(values)), replace=True).sum(axis=1)
    return float(np.quantile(samples, 0.05))


def run_channel_pilot(
    metadata_path: Path,
    decode_paths: Mapping[str, Path],
    config_path: Path,
    output_root: Path,
) -> ChannelResult:
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config.get("policy", {}).get("sealed_validation_usage") != "forbidden":
        raise ValueError("sealed validation policy changed")
    metadata_rows = _read_jsonl(metadata_path)
    metadata = {row["key"]: row for row in metadata_rows}
    if len(metadata) != 200:
        raise ValueError("pilot metadata coverage mismatch")
    decodes: dict[str, dict[str, str]] = {}
    for backend, path in decode_paths.items():
        rows = _read_jsonl(path)
        values = {row["key"]: str(row.get("text", "")) for row in rows}
        if set(values) != set(metadata):
            raise ValueError(f"{backend} decode coverage mismatch")
        decodes[backend] = values
    model = train_confusion_channel(metadata, decodes)

    trials: list[dict[str, Any]] = []
    for min_support in (2, 3, 4):
        for max_edits in (1, 2):
            result, _ = _split_result(
                "valid", metadata, decodes, model,
                min_support=min_support, max_edits=max_edits,
            )
            trials.append({"min_support": min_support, "max_edits": max_edits, **result})
    chosen = min(
        trials,
        key=lambda row: (
            row["expanded_oracle_errors"],
            row["mean_candidate_count"],
            -row["min_support"],
            row["max_edits"],
        ),
    )
    train_result, train_details = _split_result(
        "train", metadata, decodes, model,
        min_support=chosen["min_support"], max_edits=chosen["max_edits"],
    )
    valid_result, valid_details = _split_result(
        "valid", metadata, decodes, model,
        min_support=chosen["min_support"], max_edits=chosen["max_edits"],
    )
    test_result, test_details = _split_result(
        "test", metadata, decodes, model,
        min_support=chosen["min_support"], max_edits=chosen["max_edits"],
    )
    bootstrap_p05 = _bootstrap_p05(test_details, seed=int(config["seed"]))
    gates = config["pilot_gates"]
    passed = (
        test_result["saved_chars"] >= gates["oracle_saved_chars_min"]
        and test_result["relative_cer_reduction"] >= gates["relative_cer_reduction_min"]
        and test_result["improved_rows"] >= gates["improved_rows_min"]
        and bootstrap_p05 > gates["bootstrap_p05_min_exclusive"]
        and test_result["empty_candidate_rows"] <= gates["empty_candidate_count_max"]
    )
    decision = "PROCEED_TO_SCALE" if passed else "REJECT"

    output_root.mkdir(parents=True, exist_ok=False)
    model_path = output_root / "model.json"
    model_payload = {
        **model,
        "selected_hyperparameters": {
            "min_support": chosen["min_support"], "max_edits": chosen["max_edits"]
        },
    }
    model_path.write_text(json.dumps(model_payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    candidates_path = output_root / "candidates.jsonl"
    all_details = train_details + valid_details + test_details
    candidates_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in all_details),
        encoding="utf-8", newline="\n",
    )
    report_path = output_root / "report.json"
    report = {
        "schema_version": "r97_lightweight_channel_report_v1",
        "decision": decision,
        "selection_scope": "synthetic_valid_only",
        "test_opened_after_selection": True,
        "sealed_validation_accessed": False,
        "metadata_sha256": _sha_file(metadata_path),
        "decode_sha256": {backend: _sha_file(path) for backend, path in sorted(decode_paths.items())},
        "model_sha256": _sha_file(model_path),
        "candidates_sha256": _sha_file(candidates_path),
        "validation_trials": trials,
        "selected_hyperparameters": model_payload["selected_hyperparameters"],
        "train": train_result,
        "valid": valid_result,
        "test": {**test_result, "group_bootstrap_saved_chars_p05": bootstrap_p05},
        "gates": gates,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return ChannelResult(
        root=output_root,
        report_path=report_path,
        model_path=model_path,
        candidates_path=candidates_path,
        decision=decision,
        test_saved_chars=test_result["saved_chars"],
        test_relative_cer_reduction=test_result["relative_cer_reduction"],
        test_improved_rows=test_result["improved_rows"],
    )
