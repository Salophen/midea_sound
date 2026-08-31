"""Nested OOF evaluation of decorrelated character-level ROVER consensus."""

from __future__ import annotations

import argparse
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
from xh202615.metrics import cer_stats
from xh202615.r102_rover import family_representatives, normalized_edit_ratio, rover_consensus
from xh202615.text import normalize_text


def fit_family_weights(
    indexes: Sequence[int],
    representatives: Sequence[Mapping[str, str]],
    labels: Mapping[str, str | None],
    ids: Sequence[str],
    accepted: np.ndarray,
    families: Sequence[str],
    mode: str,
) -> dict[str, float]:
    if mode == "equal":
        return {family: 1.0 for family in families}
    if mode != "inverse_cer":
        raise ValueError(f"unsupported family weight mode: {mode}")
    raw: dict[str, float] = {}
    for family in families:
        errors = ref_chars = 0
        for index in indexes:
            reference = labels[ids[index]]
            text = representatives[index].get(family, "")
            if accepted[index] and reference is not None and normalize_text(text):
                stats = cer_stats(str(reference), text)
                errors += stats.errors
                ref_chars += stats.ref_chars
        cer = errors / ref_chars if ref_chars else 1.0
        raw[family] = 1.0 / max(cer, 0.05)
    mean = float(np.mean(list(raw.values())))
    return {family: float(np.clip(value / mean, 0.5, 2.0)) for family, value in raw.items()}


def apply_rover(
    indexes: Sequence[int],
    representatives: Sequence[Mapping[str, str]],
    retain_texts: Sequence[str],
    labels: Mapping[str, str | None],
    ids: Sequence[str],
    accepted: np.ndarray,
    family_weights: Mapping[str, float],
    config: Mapping[str, Any],
) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    outputs: list[str] = []
    gains = np.zeros(len(indexes), dtype=np.float32)
    diagnostics: list[dict[str, Any]] = []
    for offset, index in enumerate(indexes):
        retain = retain_texts[index]
        active = {family: text for family, text in representatives[index].items() if normalize_text(text)}
        output = retain
        reason = "retained_not_accepted"
        vote_margin = 0.0
        edit_ratio = 0.0
        if accepted[index]:
            reason = "insufficient_families"
            if len(active) >= int(config["min_independent_families"]):
                consensus, vote_margin = rover_consensus(
                    retain, active, family_weights,
                    anchor_weight=float(config["anchor_weight"]),
                    min_vote_margin=float(config["min_vote_margin"]),
                )
                edit_ratio = normalized_edit_ratio(retain, consensus)
                reason = "retained_empty_or_far"
                if normalize_text(consensus) and edit_ratio <= float(config["max_edit_ratio"]):
                    output = consensus
                    reason = "consensus"
        outputs.append(output)
        reference = labels[ids[index]]
        if accepted[index] and reference is not None:
            gains[offset] = (
                cer_stats(str(reference), retain).errors - cer_stats(str(reference), output).errors
            )
        diagnostics.append({
            "id": ids[index], "reason": reason, "active_family_count": len(active),
            "vote_margin_min": vote_margin, "edit_ratio": edit_ratio,
            "changed": normalize_text(output) != normalize_text(retain),
        })
    return outputs, gains, diagnostics


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R102 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R102 artifacts are append-only")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != "r102_decorrelated_rover_v1":
        raise ValueError("unsupported R102 config")
    policy = config.get("policy", {})
    if policy.get("network_downloads") != "forbidden" or policy.get("sealed_validation_usage") != "forbidden":
        raise ValueError("R102 safety policy changed")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    current = {str(row["id"]): row for row in _read_jsonl(args.current_decisions)}
    bundle = {str(row["id"]): row for row in _read_jsonl(args.candidate_bundle)}
    ids = [str(row["id"]) for row in rows]
    expected = set(ids)
    if set(labels) != expected or set(current) != expected or set(bundle) != expected:
        raise ValueError("R102 inputs must exactly cover combined development IDs")
    families = {name: tuple(sources) for name, sources in config["families"].items()}
    representatives = [family_representatives(bundle[sample_id]["texts"], families) for sample_id in ids]
    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    groups = [str(row["group"]) for row in rows]
    accepted = np.asarray([bool(current[sample_id]["accepted"]) for sample_id in ids], dtype=np.bool_)
    retain_texts = [str(current[sample_id].get("recognition_text", "")) for sample_id in ids]
    search = config["search"]
    recipes = [
        {
            "weight_mode": mode, "anchor_weight": float(anchor),
            "min_vote_margin": float(margin), "max_edit_ratio": float(ratio),
            "min_independent_families": int(search["min_independent_families"]),
        }
        for mode, anchor, margin, ratio in itertools.product(
            search["weight_modes"], search["anchor_weights"],
            search["min_vote_margins"], search["max_edit_ratios"],
        )
    ]

    def gain_report(indexes: Sequence[int], gains: np.ndarray, diagnostics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        changed = np.asarray([bool(row["changed"]) for row in diagnostics], dtype=np.bool_)
        changed_gains = gains[changed]
        return {
            "net_character_gain": float(gains.sum()),
            "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(
                gains, [groups[index] for index in indexes]
            )),
            "changes": int(changed.sum()),
            "helpful": int((changed_gains > 0).sum()),
            "harmful": int((changed_gains < 0).sum()),
            "ties": int((changed_gains == 0).sum()),
        }

    unique_folds = sorted(set(int(value) for value in folds))
    final_texts = list(retain_texts)
    final_gains = np.zeros(len(rows), dtype=np.float32)
    final_diagnostics: list[dict[str, Any]] = [{"changed": False} for _ in rows]
    fold_reports: list[dict[str, Any]] = []
    for outer_fold in unique_folds:
        outer_train = [index for index in range(len(rows)) if folds[index] != outer_fold]
        outer_held = [index for index in range(len(rows)) if folds[index] == outer_fold]
        trials: list[dict[str, Any]] = []
        for recipe in recipes:
            inner_gains: dict[int, float] = {}
            inner_diagnostics: dict[int, dict[str, Any]] = {}
            for inner_fold in (fold for fold in unique_folds if fold != outer_fold):
                train = [index for index in outer_train if folds[index] != inner_fold]
                held = [index for index in outer_train if folds[index] == inner_fold]
                weights = fit_family_weights(
                    train, representatives, labels, ids, accepted,
                    tuple(families), str(recipe["weight_mode"]),
                )
                _, gains, diagnostics = apply_rover(
                    held, representatives, retain_texts, labels, ids, accepted, weights, recipe
                )
                inner_gains.update(zip(held, gains.tolist()))
                inner_diagnostics.update(zip(held, diagnostics))
            ordered_gains = np.asarray([inner_gains[index] for index in outer_train], dtype=np.float32)
            ordered_diagnostics = [inner_diagnostics[index] for index in outer_train]
            trials.append({**recipe, **gain_report(outer_train, ordered_gains, ordered_diagnostics)})
        viable = [
            trial for trial in trials
            if trial["group_bootstrap_net_gain_p05"] > 0
            and trial["harmful"] <= trial["helpful"]
        ]
        if viable:
            chosen = max(viable, key=lambda trial: (
                trial["group_bootstrap_net_gain_p05"], trial["net_character_gain"],
                -trial["harmful"], trial["anchor_weight"], -trial["max_edit_ratio"],
            ))
            recipe = {key: chosen[key] for key in (
                "weight_mode", "anchor_weight", "min_vote_margin", "max_edit_ratio",
                "min_independent_families",
            )}
            weights = fit_family_weights(
                outer_train, representatives, labels, ids, accepted,
                tuple(families), str(recipe["weight_mode"]),
            )
            outputs, gains, diagnostics = apply_rover(
                outer_held, representatives, retain_texts, labels, ids, accepted, weights, recipe
            )
        else:
            chosen = None
            weights = {}
            outputs = [retain_texts[index] for index in outer_held]
            gains = np.zeros(len(outer_held), dtype=np.float32)
            diagnostics = [{"id": ids[index], "changed": False, "reason": "no_viable_inner_recipe"} for index in outer_held]
        for offset, index in enumerate(outer_held):
            final_texts[index] = outputs[offset]
            final_gains[index] = gains[offset]
            final_diagnostics[index] = diagnostics[offset]
        fold_reports.append({
            "outer_fold": outer_fold,
            "inner_selected": chosen,
            "fitted_family_weights": weights,
            "outer_realized": gain_report(outer_held, gains, diagnostics),
        })

    baseline_output = [retain_texts[index] if accepted[index] else "" for index in range(len(rows))]
    final_output = [final_texts[index] if accepted[index] else "" for index in range(len(rows))]
    baseline = _metrics(rows, labels, accepted.tolist(), baseline_output)
    final = _metrics(rows, labels, accepted.tolist(), final_output)
    report = {
        **final,
        **gain_report(list(range(len(rows))), final_gains, final_diagnostics),
        "nonnegative_outer_folds": sum(
            fold["outer_realized"]["net_character_gain"] >= 0 for fold in fold_reports
        ),
    }
    gates = config["adoption_gates"]
    passed = (
        report["overall"] > baseline["overall"]
        and report["rr"] >= float(gates["rr_min"])
        and report["group_bootstrap_net_gain_p05"]
        > float(gates["group_bootstrap_net_gain_p05_min_exclusive"])
        and report["nonnegative_outer_folds"] >= int(gates["nonnegative_outer_folds_min"])
        and report["harmful"] <= report["helpful"]
    )
    payload = {
        "artifact_kind": "r102_decorrelated_rover_oof", "schema_version": "v1",
        "decision": "PROCEED_TO_FREEZE_AND_NEW_BLIND" if passed else "REJECT_ROVER",
        "protocol": "five outer folds; four inner folds select family weighting and abstention",
        "baseline": baseline, "report": report, "fold_reports": fold_reports,
        "families": families, "recipes": recipes,
        "sealed_validation_accessed": False,
        "provenance": {
            "config_sha256": _sha(args.config), "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "current_decisions_sha256": _sha(args.current_decisions),
            "candidate_bundle_sha256": _sha(args.candidate_bundle),
        },
    }
    decisions = [
        {
            "id": sample_id, "fold": int(folds[index]), "group": groups[index],
            "accepted": bool(accepted[index]), "baseline_text": baseline_output[index],
            "recognition_text": final_output[index], "character_gain": float(final_gains[index]),
            **final_diagnostics[index],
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
    print(json.dumps({"decision": payload["decision"], "baseline": baseline, "report": report}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--current-decisions", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
