"""R14-A: same-basis router comparison between the frozen four-way and five-way routers.

Refits the five-way router (same seed/protocol as ``r12_dataa_internal_eval
select``), loads the per-row four-way router actions recorded by the R14-0
baseline replay, and computes clipped-CER statistics on validation positives
under an identical basis for both routers:

* ``selected_mean_cer``: mean CER of the action each router picked;
* ``oracle_mean_cer``: mean per-row best action CER within that router's own
  action order (this is the regret denominator and widens with five-way);
* ``regret``: their difference — comparable *within* a router only;
* paired per-row deltas of the five-way choice against the four-way choice.

Also detects "fake sensevoice selections" (rows routed to sensevoice while its
text slot is empty, which would indicate a schema/default artefact rather than
a genuine routing decision).

Publishes ``selected_cer_comparison.json`` next to the R14-A selection
artifact. Reference labels are read from the validation label file and never
written into the output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import _common, _fit, _join, _load_labels, expand_train_labels
from xh202615.metrics import cer_stats
from xh202615.r12_candidate_router import (
    R14_ROUTER_ACTIONS,
    fit_train_candidate_router,
    predict_router_actions,
)
from scripts.r12_dataa_internal_eval import _fit


def _clipped_cer(label: str, text: str) -> float:
    return min(1.0, cer_stats(label, text).cer)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--predictions-output", type=Path, default=None,
        help="Optional JSONL sink for the five-way per-row routing decisions (label-free)",
    )
    args = parser.parse_args(argv)

    rows, lineage, split, roles, groups, records, cache_manifest = _common(args)
    train_parents = [sid for sid in split.roles_by_id if split.roles_by_id[sid] == "train"]
    train_labels = expand_train_labels(
        _load_labels(args.train_labels, train_parents, "train"),
        {sid: (item.parent_id, item.augmentation_id, item.role) for sid, item in lineage.items()},
    )
    validation_rows = [row for row in rows if roles[row.id] == "validation"]
    validation_labels = _load_labels(
        args.validation_labels, [row.id for row in validation_rows], "validation"
    )
    all_labels = {row.id: None for row in rows}
    all_labels.update(train_labels)
    all_labels.update(validation_labels)
    joined = _join(rows, groups, records, cache_manifest, all_labels)
    joined_by_id = {item.id: item for item in joined}
    validation_joined = [joined_by_id[row.id] for row in validation_rows]

    _, router, _, _, _ = _fit(
        rows,
        joined,
        all_labels,
        roles,
        include_validation=False,
        router_action_order=R14_ROUTER_ACTIONS,
    )
    actions_five = predict_router_actions(router, validation_rows, validation_joined)

    baseline = {
        record["id"]: record
        for record in (
            json.loads(line)
            for line in args.baseline_predictions.read_text(encoding="utf-8").splitlines()
            if line
        )
    }
    missing = [row.id for row in validation_rows if row.id not in baseline]
    if missing:
        raise ValueError(f"baseline predictions missing validation IDs: {missing[:5]}")
    actions_four = [str(baseline[row.id]["router_action"]) for row in validation_rows]

    positives = [
        (index, row)
        for index, row in enumerate(validation_rows)
        if validation_labels[row.id] is not None
    ]

    def _stats(actions: Sequence[str], action_space: Sequence[str]) -> dict[str, float]:
        selected: list[float] = []
        oracle: list[float] = []
        for index, row in positives:
            label = str(validation_labels[row.id])
            errors = {action: _clipped_cer(label, row.texts[action]) for action in action_space}
            selected.append(errors[actions[index]])
            oracle.append(min(errors.values()))
        return {
            "selected_mean_cer": sum(selected) / len(selected),
            "oracle_mean_cer": sum(oracle) / len(oracle),
            "regret": sum(s - o for s, o in zip(selected, oracle)) / len(selected),
        }

    four_way_actions = [action for action in R14_ROUTER_ACTIONS if action != "sensevoice"]
    stats_four = _stats(actions_four, four_way_actions)
    stats_five = _stats(actions_five, R14_ROUTER_ACTIONS)

    improved = degraded = identical = 0
    for index, row in positives:
        label = str(validation_labels[row.id])
        left = _clipped_cer(label, row.texts[actions_four[index]])
        right = _clipped_cer(label, row.texts[actions_five[index]])
        if right < left:
            improved += 1
        elif right > left:
            degraded += 1
        else:
            identical += 1

    fake_sensevoice = [
        row.id
        for index, row in positives
        if actions_five[index] == "sensevoice" and not row.texts["sensevoice"].strip()
    ]

    # Gate accept/reject decisions do not depend on the router, so the frozen
    # baseline's accepted set is exactly the five-way accepted set.  This yields
    # the accepted-positive CER for both routers on the identical sample subset.
    ref_by_accepted: dict[str, int] = {}
    errors_by_accepted: dict[str, int] = {}
    for index, row in positives:
        if not bool(baseline[row.id].get("accepted")):
            continue
        label = str(validation_labels[row.id])
        stat = cer_stats(label, row.texts[actions_five[index]])
        ref_by_accepted[row.id] = stat.ref_chars
        errors_by_accepted[row.id] = stat.substitutions + stat.insertions + stat.deletions
    accepted_ref = sum(ref_by_accepted.values())
    accepted_errors_five = sum(errors_by_accepted.values())
    accepted_errors_four = 0
    for index, row in positives:
        if row.id not in ref_by_accepted:
            continue
        label = str(validation_labels[row.id])
        stat = cer_stats(label, row.texts[actions_four[index]])
        accepted_errors_four += stat.substitutions + stat.insertions + stat.deletions

    payload = {
        "artifact_kind": "r14a_router_selected_cer_comparison",
        "schema_version": "v1",
        "positive_count": len(positives),
        "four_way_router": {**stats_four, "action_order": list(four_way_actions)},
        "five_way_router": {**stats_five, "action_order": list(R14_ROUTER_ACTIONS)},
        "paired_rows_cer_improved": improved,
        "paired_rows_cer_degraded": degraded,
        "paired_rows_cer_identical": identical,
        "fake_sensevoice_selections": fake_sensevoice,
        "accepted_positive_count": len(ref_by_accepted),
        "accepted_positive_ref_chars": accepted_ref,
        "accepted_positive_cer_four_way": (
            accepted_errors_four / accepted_ref if accepted_ref else 0.0
        ),
        "accepted_positive_cer_five_way": (
            accepted_errors_five / accepted_ref if accepted_ref else 0.0
        ),
        "note": (
            "regret uses each router's own action-order oracle as denominator and is "
            "only comparable within a router; selected_mean_cer is the cross-router basis"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"comparison output already exists: {args.output}")
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if args.predictions_output is not None:
        if args.predictions_output.exists():
            raise FileExistsError(f"predictions output already exists: {args.predictions_output}")
        lines = [
            json.dumps(
                {
                    "id": row.id,
                    "group": groups[row.id],
                    "accepted": bool(baseline[row.id].get("accepted")),
                    "router_action": actions_five[index],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for index, row in enumerate(validation_rows)
        ]
        args.predictions_output.write_text("".join(lines), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
