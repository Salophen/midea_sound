"""R15-B: train-OOF and validation evaluation for a selective Whisper override.

The incumbent is always a frozen-semantics R14 five-way router.  The override
predicts character gain and may replace only that router's chosen text with
Whisper; gate decisions are loaded from the frozen R14 validation predictions
and never changed.  Consequently RR is invariant by construction.

Protocol:

* ``oof`` reads train labels only, uses group-disjoint outer folds, and freezes
  one margin from a small predeclared grid;
* ``validate`` requires an OOF PROCEED artifact, fits on train, verifies exact
  R14 baseline replay, then reads validation labels once for final selection;
* neither command opens internal-test labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import (
    _common,
    _join,
    _load_labels,
    _load_selection,
    expand_train_labels,
)
from xh202615.metrics import cer_stats
from xh202615.r12_candidate_router import (
    R14_ROUTER_ACTIONS,
    fit_train_candidate_router,
    predict_router_actions,
)
from xh202615.r15_whisper_override import (
    WHISPER_ACTION,
    apply_whisper_override,
    character_gain,
    fit_train_whisper_override,
    predict_whisper_gain,
)


SEED = 20260812
N_SPLITS = 3
MARGINS = (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
BOOTSTRAP_COUNT = 2000
CHAMPION_OVERALL = 0.778879753340185
_OOF_KIND = "r15b_whisper_override_oof"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _positive_train_data(args):
    rows, lineage, split, roles, groups, records, cache_manifest = _common(args)
    train_parents = [sid for sid, role in split.roles_by_id.items() if role == "train"]
    train_labels = expand_train_labels(
        _load_labels(args.train_labels, train_parents, "train"),
        {
            sid: (item.parent_id, item.augmentation_id, item.role)
            for sid, item in lineage.items()
        },
    )
    all_labels = {row.id: None for row in rows}
    all_labels.update(train_labels)
    joined = _join(rows, groups, records, cache_manifest, all_labels)
    joined_by_id = {row.id: row for row in joined}
    positive_rows = sorted(
        [row for row in rows if roles[row.id] == "train" and train_labels[row.id] is not None],
        key=lambda row: (groups[row.id], row.id),
    )
    positive_joined = [joined_by_id[row.id] for row in positive_rows]
    positive_labels = {row.id: train_labels[row.id] for row in positive_rows}
    return (
        rows,
        lineage,
        split,
        roles,
        groups,
        records,
        cache_manifest,
        positive_rows,
        positive_joined,
        positive_labels,
    )


def _fold_indices(groups: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    values = np.asarray(groups)
    if len(set(groups)) < N_SPLITS:
        raise ValueError("Whisper override OOF requires at least three train groups")
    return [
        (np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64))
        for train, test in GroupKFold(n_splits=N_SPLITS).split(
            np.zeros(len(groups)), groups=values
        )
    ]


def _error(label: str, text: str) -> int:
    return cer_stats(label, text).errors


def _margin_stats(
    margin: float,
    scores: np.ndarray,
    gains: np.ndarray,
    ref_chars: np.ndarray,
    baseline_errors: np.ndarray,
    eligible: np.ndarray,
) -> dict[str, object]:
    selected = (scores > margin) & eligible
    selected_gains = gains[selected]
    net_gain = int(selected_gains.sum())
    final_errors = int(baseline_errors.sum()) - net_gain
    return {
        "margin": float(margin),
        "override_count": int(selected.sum()),
        "helpful_overrides": int((selected_gains > 0).sum()),
        "harmful_overrides": int((selected_gains < 0).sum()),
        "tie_overrides": int((selected_gains == 0).sum()),
        "net_character_gain": net_gain,
        "baseline_micro_cer": float(baseline_errors.sum() / ref_chars.sum()),
        "override_micro_cer": float(final_errors / ref_chars.sum()),
    }


def _group_bootstrap_gain_p05(
    selected_gains: np.ndarray, groups: Sequence[str], *, seed: int
) -> float:
    names = sorted(set(groups))
    gain_by_group = {
        name: float(
            selected_gains[np.asarray([group == name for group in groups], dtype=np.bool_)].sum()
        )
        for name in names
    }
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_COUNT, dtype=np.float64)
    for index in range(BOOTSTRAP_COUNT):
        sampled = rng.choice(names, size=len(names), replace=True)
        draws[index] = sum(gain_by_group[str(name)] for name in sampled)
    return float(np.quantile(draws, 0.05))


def run_oof(args) -> int:
    (
        _rows,
        _lineage,
        _split,
        _roles,
        groups,
        _records,
        _cache_manifest,
        positive_rows,
        positive_joined,
        positive_labels,
    ) = _positive_train_data(args)
    group_values = [groups[row.id] for row in positive_rows]
    folds = _fold_indices(group_values)
    oof_scores = np.full(len(positive_rows), np.nan, dtype=np.float64)
    oof_actions: list[str | None] = [None] * len(positive_rows)

    for fold, (train_index, test_index) in enumerate(folds):
        fold_train_rows = [positive_rows[index] for index in train_index]
        fold_train_joined = [positive_joined[index] for index in train_index]
        fold_train_labels = {
            row.id: positive_labels[row.id] for row in fold_train_rows
        }
        base_router = fit_train_candidate_router(
            fold_train_rows,
            fold_train_joined,
            fold_train_labels,
            seed=SEED,
            action_order=R14_ROUTER_ACTIONS,
        )
        train_actions = predict_router_actions(
            base_router, fold_train_rows, fold_train_joined
        )
        override = fit_train_whisper_override(
            fold_train_rows,
            fold_train_joined,
            fold_train_labels,
            train_actions,
            seed=SEED + fold,
        )
        fold_test_rows = [positive_rows[index] for index in test_index]
        fold_test_joined = [positive_joined[index] for index in test_index]
        test_actions = predict_router_actions(
            base_router, fold_test_rows, fold_test_joined
        )
        test_scores = predict_whisper_gain(
            override, fold_test_rows, fold_test_joined, test_actions
        )
        oof_scores[test_index] = test_scores
        for index, action in zip(test_index, test_actions):
            oof_actions[int(index)] = action

    if not np.isfinite(oof_scores).all() or any(action is None for action in oof_actions):
        raise ValueError("Whisper override OOF predictions are incomplete")
    incumbent_actions = tuple(str(action) for action in oof_actions)
    ref_chars = np.asarray(
        [cer_stats(str(positive_labels[row.id]), "").ref_chars for row in positive_rows],
        dtype=np.int64,
    )
    baseline_errors = np.asarray(
        [
            _error(str(positive_labels[row.id]), row.texts[action])
            for row, action in zip(positive_rows, incumbent_actions)
        ],
        dtype=np.int64,
    )
    gains = np.asarray(
        [
            character_gain(
                str(positive_labels[row.id]), row.texts[action], row.whisper_text
            )
            for row, action in zip(positive_rows, incumbent_actions)
        ],
        dtype=np.int64,
    )
    eligible = np.asarray(
        [bool(row.whisper_text.strip()) for row in positive_rows], dtype=np.bool_
    )
    candidates = [
        _margin_stats(
            margin, oof_scores, gains, ref_chars, baseline_errors, eligible
        )
        for margin in MARGINS
    ]
    # Maximize the actual competition numerator gain; on ties prefer fewer
    # interventions, then the larger safety margin.
    selected = max(
        candidates,
        key=lambda item: (
            int(item["net_character_gain"]),
            -int(item["override_count"]),
            float(item["margin"]),
        ),
    )
    mask = (oof_scores > float(selected["margin"])) & eligible
    gain_p05 = _group_bootstrap_gain_p05(
        np.where(mask, gains, 0), group_values, seed=SEED
    )
    proceed = (
        int(selected["net_character_gain"]) > 0
        and float(selected["override_micro_cer"]) < float(selected["baseline_micro_cer"])
        and gain_p05 >= 0.0
        and int(selected["helpful_overrides"]) > int(selected["harmful_overrides"])
    )
    payload = {
        "artifact_kind": _OOF_KIND,
        "schema_version": "v1",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "row_count": len(positive_rows),
        "group_count": len(set(group_values)),
        "base_action_order": list(R14_ROUTER_ACTIONS),
        "override_action": WHISPER_ACTION,
        "margin_grid": list(MARGINS),
        "margin_candidates": candidates,
        "selected": {**selected, "group_bootstrap_net_gain_p05": gain_p05},
        "decision": "PROCEED_TO_VALIDATION" if proceed else "REJECT",
        "criterion": (
            "net_character_gain > 0 AND override_micro_cer < baseline_micro_cer "
            "AND grouped-bootstrap gain p05 >= 0 AND helpful > harmful"
        ),
        "provenance": {
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "lineage_sha256": _sha(args.lineage),
            "split_sha256": _sha(args.split_manifest),
            "train_labels_sha256": _sha(args.train_labels),
        },
    }
    _write_new(
        args.output,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    if args.predictions_output is not None:
        lines = [
            json.dumps(
                {
                    "id": row.id,
                    "group": groups[row.id],
                    "incumbent_action": action,
                    "predicted_character_gain": float(score),
                    "override": bool(
                        row.whisper_text.strip()
                        and score > float(selected["margin"])
                    ),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for row, action, score in zip(positive_rows, incumbent_actions, oof_scores)
        ]
        _write_new(args.predictions_output, "".join(lines))
    print(json.dumps({"decision": payload["decision"], "selected": payload["selected"]}, ensure_ascii=False))
    return 0


def _load_baseline_predictions(path: Path) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        sample_id = str(record["id"])
        if sample_id in result:
            raise ValueError("baseline validation predictions contain duplicate IDs")
        result[sample_id] = record
    return result


def _validation_metrics(
    rows,
    labels: Mapping[str, str | None],
    accepted: Sequence[bool],
    actions: Sequence[str],
) -> dict[str, float]:
    errors = ref_chars = negatives = rejected_negatives = 0
    for row, decision, action in zip(rows, accepted, actions):
        label = labels[row.id]
        if label is None:
            negatives += 1
            rejected_negatives += int(not decision)
            continue
        stat = cer_stats(str(label), row.texts[action] if decision else "")
        errors += stat.errors
        ref_chars += stat.ref_chars
    cer = errors / ref_chars
    rr = rejected_negatives / negatives
    return {"cer": cer, "rr": rr, "overall": ((1.0 - cer) + rr) / 2.0}


def run_validate(args) -> int:
    oof = json.loads(args.oof_input.read_text(encoding="utf-8"))
    if oof.get("artifact_kind") != _OOF_KIND or oof.get("schema_version") != "v1":
        raise ValueError("Whisper override OOF artifact kind/schema is invalid")
    if oof.get("decision") != "PROCEED_TO_VALIDATION":
        raise ValueError("Whisper override OOF did not authorize validation")
    for key, path in (
        ("canonical_sha256", args.canonical_input_jsonl),
        ("lineage_sha256", args.lineage),
        ("split_sha256", args.split_manifest),
        ("train_labels_sha256", args.train_labels),
    ):
        if oof.get("provenance", {}).get(key) != _sha(path):
            raise ValueError(f"Whisper override OOF provenance mismatch for {key}")
    margin = float(oof["selected"]["margin"])
    (
        rows,
        lineage,
        split,
        roles,
        groups,
        records,
        cache_manifest,
        _positive_rows,
        _positive_joined,
        positive_labels,
    ) = _positive_train_data(args)
    # Final fitting must preserve canonical row order exactly.  Sorting is
    # useful for deterministic OOF fold assembly, but reusing that order here
    # changes HistGradientBoosting tie/numeric paths and no longer reproduces
    # the frozen R14 router byte-for-byte.
    train_rows = [row for row in rows if roles[row.id] == "train"]
    train_labels = {
        row.id: positive_labels.get(row.id) for row in train_rows
    }
    all_train_labels = {row.id: None for row in rows}
    all_train_labels.update(train_labels)
    train_joined_all = _join(rows, groups, records, cache_manifest, all_train_labels)
    train_joined_by_id = {row.id: row for row in train_joined_all}
    train_joined = [train_joined_by_id[row.id] for row in train_rows]
    base_router = fit_train_candidate_router(
        train_rows,
        train_joined,
        train_labels,
        seed=SEED,
        action_order=R14_ROUTER_ACTIONS,
    )
    train_actions = predict_router_actions(base_router, train_rows, train_joined)
    override = fit_train_whisper_override(
        train_rows, train_joined, train_labels, train_actions, seed=SEED
    )

    validation_rows = [row for row in rows if roles[row.id] == "validation"]
    validation_labels = _load_labels(
        args.validation_labels,
        [row.id for row in validation_rows],
        "validation",
    )
    all_labels = {row.id: None for row in rows}
    all_labels.update(train_labels)
    all_labels.update(validation_labels)
    joined = _join(rows, groups, records, cache_manifest, all_labels)
    joined_by_id = {row.id: row for row in joined}
    validation_joined = [joined_by_id[row.id] for row in validation_rows]
    incumbent_actions = predict_router_actions(
        base_router, validation_rows, validation_joined
    )
    baseline = _load_baseline_predictions(args.baseline_predictions)
    if set(baseline) != {row.id for row in validation_rows}:
        raise ValueError("baseline predictions do not exactly cover validation")
    mismatched_actions = [
        row.id
        for row, action in zip(validation_rows, incumbent_actions)
        if baseline[row.id].get("router_action") != action
    ]
    if mismatched_actions:
        raise ValueError(
            f"five-way baseline replay drifted on {len(mismatched_actions)} rows: "
            f"{mismatched_actions[:5]}"
        )
    accepted = [bool(baseline[row.id].get("accepted")) for row in validation_rows]
    baseline_metrics = _validation_metrics(
        validation_rows, validation_labels, accepted, incumbent_actions
    )
    champion = _load_selection(args.selection_input)["selection"]
    expected_metrics = champion["validation_raw_metrics"]
    for key in ("cer", "rr", "overall"):
        if abs(float(baseline_metrics[key]) - float(expected_metrics[key])) > 1e-12:
            raise ValueError(f"R14 baseline replay metric drift for {key}")

    scores = predict_whisper_gain(
        override, validation_rows, validation_joined, incumbent_actions
    )
    final_actions = apply_whisper_override(
        incumbent_actions, scores, validation_rows, margin=margin
    )
    final_metrics = _validation_metrics(
        validation_rows, validation_labels, accepted, final_actions
    )
    selected_indices = [
        index
        for index, (before, after) in enumerate(zip(incumbent_actions, final_actions))
        if before != after
    ]
    gains = []
    helpful = harmful = ties = 0
    for index in selected_indices:
        row = validation_rows[index]
        label = validation_labels[row.id]
        if label is None or not accepted[index]:
            continue
        gain = character_gain(
            str(label), row.texts[incumbent_actions[index]], row.whisper_text
        )
        gains.append(gain)
        helpful += int(gain > 0)
        harmful += int(gain < 0)
        ties += int(gain == 0)
    rr_p05 = float(champion["validation_bootstrapped_metrics"]["rr_p05"])
    adopt = (
        final_metrics["overall"] > CHAMPION_OVERALL
        and final_metrics["rr"] >= 0.95
        and rr_p05 >= 0.93
        and abs(final_metrics["rr"] - baseline_metrics["rr"]) <= 1e-12
    )
    payload = {
        "artifact_kind": "r15b_whisper_override_validation",
        "schema_version": "v1",
        "decision": "ADOPT" if adopt else "REJECT",
        "champion_overall": CHAMPION_OVERALL,
        "margin": margin,
        "baseline_metrics": baseline_metrics,
        "override_metrics": final_metrics,
        "delta": {
            key: float(final_metrics[key] - baseline_metrics[key])
            for key in ("cer", "rr", "overall")
        },
        "rr_p05": rr_p05,
        "override_diagnostics": {
            "override_count_all": len(selected_indices),
            "override_count_accepted_positive": len(gains),
            "override_count_accepted_negative": sum(
                validation_labels[validation_rows[index].id] is None and accepted[index]
                for index in selected_indices
            ),
            "helpful_accepted_positive": helpful,
            "harmful_accepted_positive": harmful,
            "tie_accepted_positive": ties,
            "net_character_gain_accepted_positive": int(sum(gains)),
        },
        "override_model": override.to_public_dict(),
        "provenance": {
            "oof_sha256": _sha(args.oof_input),
            "selection_sha256": _sha(args.selection_input),
            "baseline_predictions_sha256": _sha(args.baseline_predictions),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
        },
    }
    _write_new(
        args.output,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    if args.predictions_output is not None:
        lines = [
            json.dumps(
                {
                    "id": row.id,
                    "group": groups[row.id],
                    "accepted": accepted[index],
                    "incumbent_action": incumbent_actions[index],
                    "router_action": final_actions[index],
                    "predicted_character_gain": float(scores[index]),
                    "overridden": incumbent_actions[index] != final_actions[index],
                    "recognition_text": row.texts[final_actions[index]]
                    if accepted[index]
                    else "",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for index, row in enumerate(validation_rows)
        ]
        _write_new(args.predictions_output, "".join(lines))
    print(json.dumps({"decision": payload["decision"], "override_metrics": final_metrics, "diagnostics": payload["override_diagnostics"]}, ensure_ascii=False))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("oof", "validate"):
        item = sub.add_parser(command)
        item.add_argument("--canonical-input-jsonl", type=Path, required=True)
        item.add_argument("--lineage", type=Path, required=True)
        item.add_argument("--split-manifest", type=Path, required=True)
        item.add_argument("--cache-root", type=Path, required=True)
        item.add_argument("--train-labels", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--predictions-output", type=Path, default=None)
    validate = sub.choices["validate"]
    validate.add_argument("--validation-labels", type=Path, required=True)
    validate.add_argument("--oof-input", type=Path, required=True)
    validate.add_argument("--selection-input", type=Path, required=True)
    validate.add_argument("--baseline-predictions", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_oof(args) if args.command == "oof" else run_validate(args)


if __name__ == "__main__":
    raise SystemExit(main())
