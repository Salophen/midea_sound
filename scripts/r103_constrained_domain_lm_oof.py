"""Nested OOF constrained domain-language-model candidate policy."""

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
from xh202615.r103_domain_lm import CharNGramLM, DomainCandidate, build_domain_candidates, consensus_text
from xh202615.text import normalize_text


def _load_synthetic_targets(old_metadata: Path, consumed_blind_labels: Path) -> list[str]:
    old_rows = _read_jsonl(old_metadata)
    blind_rows = _read_jsonl(consumed_blind_labels)
    targets = [normalize_text(str(row["target"])) for row in (*old_rows, *blind_rows)]
    if len(targets) != 280 or any(not target for target in targets):
        raise ValueError("R103 requires exactly 280 consumed synthetic targets")
    return targets


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not value.resolve().is_relative_to(root) for value in paths):
        raise ValueError("all R103 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists():
        raise FileExistsError("R103 artifacts are append-only")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != "r103_constrained_domain_lm_v1":
        raise ValueError("unsupported R103 config")
    policy = config.get("policy", {})
    if policy.get("network_downloads") != "forbidden" or policy.get("sealed_validation_usage") != "forbidden":
        raise ValueError("R103 safety policy changed")
    protocol = json.loads(args.channel_protocol.read_text(encoding="utf-8"))
    if protocol.get("model_sha256") != _sha(args.channel_model):
        raise ValueError("R103 channel model differs from frozen L0-B model")
    channel_model = json.loads(args.channel_model.read_text(encoding="utf-8"))
    channel_hyperparameters = dict(protocol["selected_hyperparameters"])
    synthetic_targets = _load_synthetic_targets(args.old_synthetic_metadata, args.consumed_blind_labels)

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.atlas_rows), key=lambda row: (len(str(row["id"])), str(row["id"])))
    current = {str(row["id"]): row for row in _read_jsonl(args.current_decisions)}
    bundle = {str(row["id"]): row for row in _read_jsonl(args.candidate_bundle)}
    ids = [str(row["id"]) for row in rows]
    expected = set(ids)
    if set(labels) != expected or set(current) != expected or set(bundle) != expected:
        raise ValueError("R103 inputs must exactly cover combined development IDs")
    families = {name: tuple(sources) for name, sources in config["families"].items()}
    accepted = np.asarray([bool(current[sample_id]["accepted"]) for sample_id in ids], dtype=np.bool_)
    retain_texts = [str(current[sample_id].get("recognition_text", "")) for sample_id in ids]
    candidate_rows: list[list[DomainCandidate]] = []
    representatives: list[dict[str, str]] = []
    target_gains: list[np.ndarray] = []
    for index, sample_id in enumerate(ids):
        candidates, family_texts = build_domain_candidates(
            retain_texts[index], bundle[sample_id]["texts"], families,
            channel_model, channel_hyperparameters,
            candidate_cap=int(config["candidate_cap"]),
        )
        candidate_rows.append(candidates)
        representatives.append(family_texts)
        reference = labels[sample_id]
        if accepted[index] and reference is not None:
            retain_error = cer_stats(str(reference), retain_texts[index]).errors
            target_gains.append(np.asarray([
                np.clip(retain_error - cer_stats(str(reference), candidate.text).errors, -30, 30)
                for candidate in candidates
            ], dtype=np.float32))
        else:
            target_gains.append(np.zeros(len(candidates), dtype=np.float32))

    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int8)
    groups = [str(row["group"]) for row in rows]
    search = config["search"]
    recipes = [
        {
            "ngram_order": int(order), "synthetic_weight": int(weight),
            "agreement_bonus": float(agreement), "distance_penalty": float(distance),
            "score_margin": float(margin), "max_edit_ratio": float(ratio),
        }
        for order, weight, agreement, distance, margin, ratio in itertools.product(
            search["ngram_orders"], search["synthetic_weights"],
            search["agreement_bonuses"], search["distance_penalties"],
            search["score_margins"], search["max_edit_ratios"],
        )
    ]
    lm_cache: dict[tuple[tuple[int, ...], int, int], CharNGramLM] = {}
    score_cache: dict[tuple[tuple[int, ...], int, int, int], np.ndarray] = {}

    def fit_lm(train_indexes: Sequence[int], order: int, synthetic_weight: int) -> CharNGramLM:
        key = (tuple(sorted(train_indexes)), order, synthetic_weight)
        if key not in lm_cache:
            consensus = [
                consensus_text(
                    representatives[index],
                    minimum_families=int(config["unlabeled_consensus_families_min"]),
                )
                for index in train_indexes
            ]
            weighted = [(text, synthetic_weight) for text in synthetic_targets]
            weighted.extend((text, 1) for text in consensus if text)
            lm_cache[key] = CharNGramLM(order).fit(weighted)
        return lm_cache[key]

    def lm_scores(train_indexes: Sequence[int], index: int, order: int, synthetic_weight: int) -> np.ndarray:
        key = (tuple(sorted(train_indexes)), order, synthetic_weight, index)
        if key not in score_cache:
            lm = fit_lm(train_indexes, order, synthetic_weight)
            score_cache[key] = np.asarray([lm.score(candidate.text) for candidate in candidate_rows[index]])
        return score_cache[key]

    def apply_policy(
        train_indexes: Sequence[int], predict_indexes: Sequence[int], recipe: Mapping[str, Any]
    ) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
        outputs: list[str] = []
        realized = np.zeros(len(predict_indexes), dtype=np.float32)
        diagnostics: list[dict[str, Any]] = []
        for offset, index in enumerate(predict_indexes):
            retain = normalize_text(retain_texts[index])
            output = retain_texts[index]
            changed = False
            best_score = retain_score = -1e9
            if accepted[index] and candidate_rows[index]:
                raw_scores = lm_scores(
                    train_indexes, index, int(recipe["ngram_order"]), int(recipe["synthetic_weight"])
                )
                scores = np.asarray([
                    raw_scores[candidate_index]
                    + float(recipe["agreement_bonus"]) * candidate.family_agreement / max(1, len(families))
                    - float(recipe["distance_penalty"]) * candidate.edit_ratio
                    for candidate_index, candidate in enumerate(candidate_rows[index])
                ])
                retain_indexes = [i for i, candidate in enumerate(candidate_rows[index]) if candidate.is_retain]
                retain_index = retain_indexes[0] if retain_indexes else 0
                retain_score = float(scores[retain_index])
                order = sorted(
                    range(len(candidate_rows[index])),
                    key=lambda i: (-float(scores[i]), not candidate_rows[index][i].is_retain,
                                   candidate_rows[index][i].edit_ratio, candidate_rows[index][i].text),
                )
                best_index = order[0]
                best = candidate_rows[index][best_index]
                best_score = float(scores[best_index])
                if (
                    not best.is_retain
                    and best.edit_ratio <= float(recipe["max_edit_ratio"])
                    and best_score - retain_score > float(recipe["score_margin"])
                ):
                    output = best.text
                    changed = normalize_text(output) != retain
                    realized[offset] = target_gains[index][best_index]
            outputs.append(output)
            diagnostics.append({
                "id": ids[index], "changed": changed,
                "lm_score_margin": best_score - retain_score,
            })
        return outputs, realized, diagnostics

    def gain_report(indexes: Sequence[int], gains: np.ndarray, diagnostics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        changed = np.asarray([bool(row["changed"]) for row in diagnostics], dtype=np.bool_)
        selected = gains[changed]
        return {
            "net_character_gain": float(gains.sum()),
            "group_bootstrap_net_gain_p05": float(_bootstrap_gain_p05(
                gains, [groups[index] for index in indexes]
            )),
            "changes": int(changed.sum()), "helpful": int((selected > 0).sum()),
            "harmful": int((selected < 0).sum()), "ties": int((selected == 0).sum()),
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
                _, gains, diagnostics = apply_policy(train, held, recipe)
                inner_gains.update(zip(held, gains.tolist()))
                inner_diagnostics.update(zip(held, diagnostics))
            gains = np.asarray([inner_gains[index] for index in outer_train], dtype=np.float32)
            diagnostics = [inner_diagnostics[index] for index in outer_train]
            trials.append({**recipe, **gain_report(outer_train, gains, diagnostics)})
        viable = [
            trial for trial in trials
            if trial["group_bootstrap_net_gain_p05"] > 0 and trial["harmful"] <= trial["helpful"]
        ]
        if viable:
            chosen = max(viable, key=lambda trial: (
                trial["group_bootstrap_net_gain_p05"], trial["net_character_gain"],
                -trial["harmful"], trial["score_margin"], -trial["max_edit_ratio"],
            ))
            recipe = {key: chosen[key] for key in (
                "ngram_order", "synthetic_weight", "agreement_bonus", "distance_penalty",
                "score_margin", "max_edit_ratio",
            )}
            outputs, gains, diagnostics = apply_policy(outer_train, outer_held, recipe)
        else:
            chosen = None
            outputs = [retain_texts[index] for index in outer_held]
            gains = np.zeros(len(outer_held), dtype=np.float32)
            diagnostics = [{"id": ids[index], "changed": False, "reason": "no_viable_inner_recipe"} for index in outer_held]
        for offset, index in enumerate(outer_held):
            final_texts[index] = outputs[offset]
            final_gains[index] = gains[offset]
            final_diagnostics[index] = diagnostics[offset]
        fold_reports.append({
            "outer_fold": outer_fold, "inner_selected": chosen,
            "outer_realized": gain_report(outer_held, gains, diagnostics),
        })

    baseline_output = [retain_texts[index] if accepted[index] else "" for index in range(len(rows))]
    final_output = [final_texts[index] if accepted[index] else "" for index in range(len(rows))]
    baseline = _metrics(rows, labels, accepted.tolist(), baseline_output)
    final = _metrics(rows, labels, accepted.tolist(), final_output)
    report = {
        **final, **gain_report(list(range(len(rows))), final_gains, final_diagnostics),
        "nonnegative_outer_folds": sum(
            fold["outer_realized"]["net_character_gain"] >= 0 for fold in fold_reports
        ),
        "synthetic_training_rows": len(synthetic_targets),
    }
    gates = config["adoption_gates"]
    passed = (
        report["overall"] > baseline["overall"] and report["rr"] >= float(gates["rr_min"])
        and report["group_bootstrap_net_gain_p05"]
        > float(gates["group_bootstrap_net_gain_p05_min_exclusive"])
        and report["nonnegative_outer_folds"] >= int(gates["nonnegative_outer_folds_min"])
        and report["harmful"] <= report["helpful"]
    )
    payload = {
        "artifact_kind": "r103_constrained_domain_lm_oof", "schema_version": "v1",
        "decision": "PROCEED_TO_FREEZE_AND_NEW_BLIND" if passed else "REJECT_DOMAIN_LM",
        "protocol": "synthetic-supervised char LM plus train-fold unlabeled consensus; nested OOF policy",
        "baseline": baseline, "report": report, "fold_reports": fold_reports,
        "sealed_validation_accessed": False,
        "provenance": {
            "config_sha256": _sha(args.config), "labels_sha256": _sha(args.labels),
            "atlas_rows_sha256": _sha(args.atlas_rows),
            "current_decisions_sha256": _sha(args.current_decisions),
            "candidate_bundle_sha256": _sha(args.candidate_bundle),
            "channel_model_sha256": _sha(args.channel_model),
            "channel_protocol_sha256": _sha(args.channel_protocol),
            "old_synthetic_metadata_sha256": _sha(args.old_synthetic_metadata),
            "consumed_blind_labels_sha256": _sha(args.consumed_blind_labels),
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
    parser.add_argument("--channel-model", type=Path, required=True)
    parser.add_argument("--channel-protocol", type=Path, required=True)
    parser.add_argument("--old-synthetic-metadata", type=Path, required=True)
    parser.add_argument("--consumed-blind-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions-output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
