"""Nested OOF safety selector for concrete frozen-channel edit rules."""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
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
from scripts.r50_eight_candidate_ranker_oof import _metrics, _sha
from scripts.r99_lightweight_channel_selector_oof import ORIGIN_SOURCES
from xh202615.metrics import cer_stats
from xh202615.r97_lightweight_l0b import _error_spans, _one_edit_candidates
from xh202615.text import normalize_text


def build_rule_candidates(
    retain: str,
    source_texts: Mapping[str, str],
    model: Mapping[str, Any],
    hyperparameters: Mapping[str, int],
) -> list[dict[str, Any]]:
    named = {"retain": normalize_text(retain)}
    named.update({source: normalize_text(source_texts.get(source, "")) for source in ORIGIN_SOURCES[1:]})
    existing = {text for text in named.values() if text}
    merged: dict[str, dict[str, Any]] = {}
    for source in ORIGIN_SOURCES:
        origin = named[source]
        if not origin:
            continue
        generated = _one_edit_candidates(
            origin, model,
            min_support=int(hyperparameters["min_support"]),
            context_min_support=int(hyperparameters["context_min_support"]),
        )
        for candidate, (priority, negative_support) in generated.items():
            if candidate in existing:
                continue
            spans = _error_spans(candidate, origin)
            if len(spans) != 1:
                continue
            source_span, target_span, _, _ = spans[0]
            generic = f"{source_span}\0{target_span}\0{int(priority)}"
            row = merged.setdefault(candidate, {
                "text": candidate, "generic_rules": set(), "source_specific_rules": set(),
                "max_support": 0,
            })
            row["generic_rules"].add(generic)
            row["source_specific_rules"].add(f"{source}\0{generic}")
            row["max_support"] = max(int(row["max_support"]), -int(negative_support))
    return [
        {
            **row,
            "generic_rules": tuple(sorted(row["generic_rules"])),
            "source_specific_rules": tuple(sorted(row["source_specific_rules"])),
        }
        for _, row in sorted(merged.items(), key=lambda item: (-item[1]["max_support"], item[0]))
    ]


def fit_safe_rules(
    indexes: Sequence[int],
    candidates: Sequence[Sequence[Mapping[str, Any]]],
    gains: Sequence[np.ndarray],
    *,
    scope: str,
    min_count: int,
    min_net_gain: int,
    min_purity: float,
    min_mean_gain: float,
) -> dict[str, float]:
    observations: dict[str, list[float]] = defaultdict(list)
    key = f"{scope}_rules"
    for index in indexes:
        per_rule_best: dict[str, float] = {}
        for offset, candidate in enumerate(candidates[index]):
            gain = float(gains[index][offset])
            for rule in candidate[key]:
                per_rule_best[rule] = max(per_rule_best.get(rule, -np.inf), gain)
        for rule, gain in per_rule_best.items():
            observations[rule].append(gain)
    safe: dict[str, float] = {}
    for rule, values in observations.items():
        count = len(values)
        net = float(sum(values))
        helpful = sum(value > 0 for value in values)
        harmful = sum(value < 0 for value in values)
        purity = helpful / max(1, helpful + harmful)
        mean = net / count
        if (
            count >= min_count and net >= min_net_gain and purity >= min_purity
            and mean > min_mean_gain
        ):
            safe[rule] = mean
    return safe


def apply_safe_rules(
    indexes: Sequence[int],
    retain_texts: Sequence[str],
    candidates: Sequence[Sequence[Mapping[str, Any]]],
    gains: Sequence[np.ndarray],
    safe_rules: Mapping[str, float],
    *,
    scope: str,
) -> tuple[list[str], np.ndarray, int]:
    texts: list[str] = []
    realized = np.zeros(len(indexes), dtype=np.float32)
    changed = 0
    key = f"{scope}_rules"
    for output_index, index in enumerate(indexes):
        choices: list[tuple[float, int, str, int]] = []
        for candidate_index, candidate in enumerate(candidates[index]):
            scores = [safe_rules[rule] for rule in candidate[key] if rule in safe_rules]
            if scores:
                choices.append((max(scores), int(candidate["max_support"]), str(candidate["text"]), candidate_index))
        if choices:
            _, _, text, candidate_index = max(choices, key=lambda item: (item[0], item[1], -len(item[2]), item[2]))
            texts.append(text)
            realized[output_index] = gains[index][candidate_index]
            changed += int(normalize_text(text) != normalize_text(retain_texts[index]))
        else:
            texts.append(retain_texts[index])
    return texts, realized, changed


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R101 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R101 artifacts are append-only")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != "r101_lightweight_rule_safety_v1":
        raise ValueError("unsupported R101 config")
    policy = config.get("policy", {})
    if policy.get("network_downloads") != "forbidden" or policy.get("sealed_validation_usage") != "forbidden":
        raise ValueError("R101 safety policy changed")
    blind = json.loads(args.blind_report.read_text(encoding="utf-8"))
    if blind.get("decision") != "PROCEED_TO_SELECTOR_INTEGRATION":
        raise ValueError("independent L0-B blind gate did not pass")
    protocol = json.loads(args.protocol_seal.read_text(encoding="utf-8"))
    if protocol.get("model_sha256") != _sha(args.model):
        raise ValueError("R101 model differs from frozen L0-B model")
    model = json.loads(args.model.read_text(encoding="utf-8"))
    hyperparameters = dict(protocol["selected_hyperparameters"])

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    current = {str(row["id"]): row for row in _read_jsonl(args.current_decisions)}
    bundle = {str(row["id"]): row for row in _read_jsonl(args.candidate_bundle)}
    ids = [str(row["id"]) for row in rows]
    expected = set(ids)
    if set(labels) != expected or set(current) != expected or set(bundle) != expected:
        raise ValueError("R101 inputs must exactly cover combined development IDs")
    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    groups = [str(row["group"]) for row in rows]
    accepted = np.asarray([bool(current[sample_id]["accepted"]) for sample_id in ids], dtype=np.bool_)
    retain_texts = [str(current[sample_id].get("recognition_text", "")) for sample_id in ids]
    candidate_rows: list[list[dict[str, Any]]] = []
    gains: list[np.ndarray] = []
    for index, sample_id in enumerate(ids):
        built = build_rule_candidates(
            retain_texts[index], bundle[sample_id]["texts"], model, hyperparameters
        )
        candidate_rows.append(built)
        reference = labels[sample_id]
        if accepted[index] and reference is not None:
            baseline_error = cer_stats(str(reference), retain_texts[index]).errors
            gains.append(np.asarray([
                np.clip(baseline_error - cer_stats(str(reference), str(candidate["text"])).errors, -30, 30)
                for candidate in built
            ], dtype=np.float32))
        else:
            gains.append(np.zeros(len(built), dtype=np.float32))

    search = config["nested_search"]
    recipes = [
        {"scope": scope, "min_count": int(min_count), "min_net_gain": int(min_net),
         "min_purity": float(purity), "min_mean_gain": float(mean)}
        for scope, min_count, min_net, purity, mean in itertools.product(
            search["rule_scopes"], search["min_counts"], search["min_net_gains"],
            search["min_purities"], search["min_mean_gains"],
        )
    ]

    def report(indexes: Sequence[int], realized: np.ndarray, changed: int) -> dict[str, Any]:
        return {
            "net_character_gain": float(realized.sum()),
            "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(
                realized, [groups[index] for index in indexes]
            )),
            "changes": int(changed),
            "helpful": int((realized > 0).sum()),
            "harmful": int((realized < 0).sum()),
        }

    final_texts = list(retain_texts)
    final_gains = np.zeros(len(rows), dtype=np.float32)
    fold_reports: list[dict[str, Any]] = []
    unique_folds = sorted(set(int(value) for value in folds))
    for outer_fold in unique_folds:
        outer_train = [index for index in range(len(rows)) if folds[index] != outer_fold and accepted[index]]
        outer_held = [index for index in range(len(rows)) if folds[index] == outer_fold]
        inner_results: list[dict[str, Any]] = []
        for recipe in recipes:
            inner_texts: dict[int, str] = {}
            inner_gains: dict[int, float] = {}
            for inner_fold in (fold for fold in unique_folds if fold != outer_fold):
                train = [index for index in outer_train if folds[index] != inner_fold]
                held = [index for index in outer_train if folds[index] == inner_fold]
                safe = fit_safe_rules(train, candidate_rows, gains, **recipe)
                texts, realized, _ = apply_safe_rules(
                    held, retain_texts, candidate_rows, gains, safe, scope=recipe["scope"]
                )
                inner_texts.update(zip(held, texts))
                inner_gains.update(zip(held, realized.tolist()))
            realized = np.asarray([inner_gains[index] for index in outer_train], dtype=np.float32)
            changed = sum(
                normalize_text(inner_texts[index]) != normalize_text(retain_texts[index])
                for index in outer_train
            )
            inner_results.append({**recipe, **report(outer_train, realized, changed)})
        viable = [item for item in inner_results if item["group_bootstrap_net_gain_p05"] > 0]
        if viable:
            chosen = max(viable, key=lambda item: (
                item["group_bootstrap_net_gain_p05"], item["net_character_gain"],
                -item["harmful"], item["min_count"], item["min_purity"],
            ))
            recipe = {key: chosen[key] for key in (
                "scope", "min_count", "min_net_gain", "min_purity", "min_mean_gain"
            )}
            safe = fit_safe_rules(outer_train, candidate_rows, gains, **recipe)
            selected, realized, changed = apply_safe_rules(
                outer_held, retain_texts, candidate_rows, gains, safe, scope=recipe["scope"]
            )
        else:
            chosen = None
            safe = {}
            selected = [retain_texts[index] for index in outer_held]
            realized = np.zeros(len(outer_held), dtype=np.float32)
            changed = 0
        for offset, index in enumerate(outer_held):
            final_texts[index] = selected[offset]
            final_gains[index] = realized[offset]
        fold_reports.append({
            "outer_fold": outer_fold,
            "inner_selected": chosen,
            "fitted_safe_rule_count": len(safe),
            "outer_realized": report(outer_held, realized, changed),
        })

    baseline_output = [retain_texts[index] if accepted[index] else "" for index in range(len(rows))]
    final_output = [final_texts[index] if accepted[index] else "" for index in range(len(rows))]
    baseline = _metrics(rows, labels, accepted.tolist(), baseline_output)
    final = _metrics(rows, labels, accepted.tolist(), final_output)
    final_report = {
        **final,
        "net_character_gain": float(final_gains.sum()),
        "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(final_gains, groups)),
        "changes": int(sum(
            normalize_text(left) != normalize_text(right) for left, right in zip(baseline_output, final_output)
        )),
        "helpful": int((final_gains > 0).sum()),
        "harmful": int((final_gains < 0).sum()),
    }
    passed = (
        final_report["overall"] > baseline["overall"]
        and final_report["rr"] >= float(config["adoption_gates"]["rr_min"])
        and final_report["group_bootstrap_net_gain_p05"]
        > float(config["adoption_gates"]["group_bootstrap_net_gain_p05_min_exclusive"])
    )
    payload = {
        "artifact_kind": "r101_lightweight_rule_safety_oof",
        "schema_version": "v1",
        "decision": "PROCEED_TO_NEW_BLIND" if passed else "STOP_LIGHTWEIGHT_SELECTOR_ROUTE",
        "protocol": "nested five outer folds; concrete rule safety fitted only outside each held fold",
        "acceptance_policy": "identical_to_r93a",
        "baseline": baseline,
        "report": final_report,
        "fold_reports": fold_reports,
        "sealed_validation_accessed": False,
        "provenance": {
            "config_sha256": _sha(args.config), "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "current_decisions_sha256": _sha(args.current_decisions),
            "candidate_bundle_sha256": _sha(args.candidate_bundle),
            "model_sha256": _sha(args.model), "protocol_seal_sha256": _sha(args.protocol_seal),
            "blind_report_sha256": _sha(args.blind_report),
        },
    }
    decisions = [
        {
            "id": sample_id, "fold": int(folds[index]), "group": groups[index],
            "accepted": bool(accepted[index]), "baseline_text": baseline_output[index],
            "recognition_text": final_output[index],
            "switched": normalize_text(baseline_output[index]) != normalize_text(final_output[index]),
            "character_gain": float(final_gains[index]),
        }
        for index, sample_id in enumerate(ids)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    args.decisions_output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions),
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "report": final_report}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--current-decisions", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--protocol-seal", type=Path, required=True)
    parser.add_argument("--blind-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
