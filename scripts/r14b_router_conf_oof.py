"""R14-B: group-disjoint train-OOF comparison of router confidence features.

Fits the five-way candidate router twice per fold — without (R14-A baseline)
and with (R14-B) the candidate-specific decoder-confidence block — on
group-disjoint train folds, then scores both variants on the held-out fold:

* ``mae``               — mean |predicted CER − true CER| over (row, action) pairs;
* ``oracle_hit_rate``   — argmin-predicted action attains the row's best true CER;
* ``mean_regret``       — mean(true[selected] − min(true)) over positives;
* ``selected_mean_cer`` — mean true CER of the action each variant picked.

ADOPT-to-validation criterion (fixed in advance, per the R14 brief §4.4/§12):
the confidence variant must strictly lower OOF mean regret without raising
MAE or lowering the oracle hit rate.  Any other outcome is REJECT and the
direction stops — no validation pass, no feature-subset shopping.

RR note: the router only re-routes *accepted* positives; RR itself is decided
by the untouched gate.  The gate's RR floors (raw ≥ 0.95 / bootstrap p05 ≥
0.93) remain enforced by ``select_on_validation`` and are re-checked in the
validation step that may follow this gate.

Reference labels are read from the train label file only and never written to
the output; the per-row action dump carries actions only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import _common, _join, _load_labels, expand_train_labels
from xh202615.metrics import cer_stats
from xh202615.r12_candidate_router import (
    R14_ROUTER_ACTIONS,
    fit_train_candidate_router,
)


SEED = 20260812
N_SPLITS = 3


def _true_cer(label: str, text: str) -> float:
    return min(1.0, cer_stats(label, text).cer)


def _oof_scores(
    rows, joined_by_id, labels: Mapping[str, str | None], *, conf_features: bool
) -> tuple[np.ndarray, np.ndarray]:
    """OOF (predicted, true) matrices over train positives, group-disjoint folds."""

    positive_indices = [index for index, row in enumerate(rows) if labels[row.id] is not None]
    positive_rows = [rows[index] for index in positive_indices]
    positive_joined = [joined_by_id[row.id] for row in positive_rows]
    positive_labels = {row.id: labels[row.id] for row in positive_rows}

    group_names = sorted({item.group for item in positive_joined})
    if len(group_names) < N_SPLITS:
        raise ValueError("OOF requires at least three train groups")
    order = sorted(range(len(positive_rows)), key=lambda i: (positive_joined[i].group, positive_rows[i].id))
    sorted_rows = [positive_rows[i] for i in order]
    sorted_joined = [positive_joined[i] for i in order]
    group_of_row = [item.group for item in sorted_joined]

    n_actions = len(R14_ROUTER_ACTIONS)
    predicted = np.full((len(sorted_rows), n_actions), np.nan, dtype=np.float64)
    true = np.zeros((len(sorted_rows), n_actions), dtype=np.float64)
    for row_index, row in enumerate(sorted_rows):
        label = str(positive_labels[row.id])
        for action_index, action in enumerate(R14_ROUTER_ACTIONS):
            true[row_index, action_index] = _true_cer(label, row.texts[action])

    fold_of_group = {
        group: fold
        for fold, (train_groups, test_groups) in enumerate(
            GroupKFold(n_splits=N_SPLITS).split(np.zeros(len(sorted_rows)), groups=np.asarray(group_of_row))
        )
        for group in np.unique(np.asarray(group_of_row)[test_groups])
    }
    group_indices: dict[int, np.ndarray] = {
        fold: np.asarray([i for i, group in enumerate(group_of_row) if fold_of_group[group] == fold], dtype=np.int64)
        for fold in range(N_SPLITS)
    }
    for fold in range(N_SPLITS):
        test_index = group_indices[fold]
        train_index = np.asarray(
            [i for i in range(len(sorted_rows)) if fold_of_group[group_of_row[i]] != fold],
            dtype=np.int64,
        )
        fold_train_labels = {
            sorted_rows[i].id: positive_labels[sorted_rows[i].id] for i in train_index
        }
        router = fit_train_candidate_router(
            [sorted_rows[i] for i in train_index],
            [sorted_joined[i] for i in train_index],
            fold_train_labels,
            seed=SEED,
            conf_features=conf_features,
            action_order=R14_ROUTER_ACTIONS,
        )
        from xh202615.r12_candidate_router import (
            _ROUTER_CONF_FEATURES,
            build_router_matrix,
        )

        matrix, keys, schema = build_router_matrix(
            [sorted_rows[i] for i in test_index],
            [sorted_joined[i] for i in test_index],
            conf_features=conf_features,
            action_order=R14_ROUTER_ACTIONS,
        )
        if schema != router.feature_schema:
            raise ValueError("OOF router feature schema drift")
        if conf_features:
            # Guard against the void all-zero comparison: without a mounted
            # extra cache every confidence column is 0 and both variants are
            # identical by construction.
            flag_column = matrix[:, schema.index(_ROUTER_CONF_FEATURES[0])]
            if not (flag_column > 0.0).any():
                raise ValueError(
                    "candidate_has_confidence is all-zero — extra cache not attached; "
                    "OOF comparison would be void"
                )
        values = np.asarray(router.model.predict(matrix), dtype=np.float64)
        predicted[test_index, :] = values.reshape(len(test_index), n_actions)

    if not np.isfinite(predicted).all():
        raise ValueError("OOF predictions must be finite and complete")
    return predicted, true


def _summarize(predicted: np.ndarray, true: np.ndarray) -> dict[str, object]:
    selected = np.argmin(predicted, axis=1)
    selected_true = true[np.arange(len(true)), selected]
    oracle_true = true.min(axis=1)
    action_counts = {action: 0 for action in R14_ROUTER_ACTIONS}
    for index in selected:
        action_counts[R14_ROUTER_ACTIONS[index]] = action_counts.get(R14_ROUTER_ACTIONS[index], 0) + 1
    return {
        "mae": float(np.abs(predicted - true).mean()),
        "oracle_hit_rate": float(np.mean(selected_true <= oracle_true + 1e-12)),
        "mean_regret": float(np.mean(selected_true - oracle_true)),
        "selected_mean_cer": float(np.mean(selected_true)),
        "action_counts": action_counts,
        "row_count": int(len(true)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument(
        "--extra-cache-root", type=Path, required=True,
        help="R13 extra-feature cache; without it the confidence block is all-zero and the comparison is void",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--actions-output", type=Path, default=None,
        help="Optional per-row OOF action dump for both variants (label-free)",
    )
    args = parser.parse_args(argv)

    rows, lineage, split, roles, groups, records, cache_manifest = _common(args)
    train_parents = [sid for sid in split.roles_by_id if split.roles_by_id[sid] == "train"]
    train_labels = expand_train_labels(
        _load_labels(args.train_labels, train_parents, "train"),
        {sid: (item.parent_id, item.augmentation_id, item.role) for sid, item in lineage.items()},
    )
    train_rows = [row for row in rows if roles[row.id] == "train"]
    all_labels = {row.id: None for row in rows}
    all_labels.update(train_labels)
    joined = _join(rows, groups, records, cache_manifest, all_labels)
    from xh202615.r13_extra_features import attach_extra_rows, load_extra_cache

    extra_records, _extra_manifest = load_extra_cache(args.extra_cache_root)
    joined = attach_extra_rows(joined, extra_records)
    joined_by_id = {item.id: item for item in joined}

    base_pred, true = _oof_scores(
        train_rows, joined_by_id, train_labels, conf_features=False
    )
    conf_pred, _ = _oof_scores(
        train_rows, joined_by_id, train_labels, conf_features=True
    )
    base_stats = _summarize(base_pred, true)
    conf_stats = _summarize(conf_pred, true)

    proceed = (
        conf_stats["mean_regret"] < base_stats["mean_regret"]
        and conf_stats["mae"] <= base_stats["mae"]
        and conf_stats["oracle_hit_rate"] >= base_stats["oracle_hit_rate"]
    )
    payload = {
        "artifact_kind": "r14b_router_conf_oof_comparison",
        "schema_version": "v1",
        "n_splits": N_SPLITS,
        "seed": SEED,
        "baseline_router_r14a": base_stats,
        "confidence_router_r14b": conf_stats,
        "decision": "PROCEED_TO_VALIDATION" if proceed else "REJECT",
        "criterion": (
            "conf mean_regret < baseline AND conf mae <= baseline AND conf oracle_hit_rate >= baseline"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"OOF comparison output already exists: {args.output}")
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if args.actions_output is not None:
        if args.actions_output.exists():
            raise FileExistsError(f"actions output already exists: {args.actions_output}")
        positive_ids = [row.id for row in train_rows if train_labels[row.id] is not None]
        order = sorted(positive_ids)
        id_to_row = {row.id: row for row in train_rows}
        lines = [
            json.dumps(
                {
                    "id": sample_id,
                    "baseline_action": R14_ROUTER_ACTIONS[int(np.argmin(base_pred[index]))],
                    "confidence_action": R14_ROUTER_ACTIONS[int(np.argmin(conf_pred[index]))],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for index, sample_id in enumerate(order)
        ]
        args.actions_output.write_text("".join(lines), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("decision", "baseline_router_r14a", "confidence_router_r14b")}, ensure_ascii=False)[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
