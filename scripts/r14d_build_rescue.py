"""R14-D: build the gray-zone rescue on OOF features and select delta on validation.

Pipeline (R14 brief §6, all selection on validation only):

1. Refit the champion stack train-only (gate / text-presence / router) and
   verify the router's public identity matches the frozen r14a selection
   artifact byte-for-byte; the champion's validation metrics are recomputed and
   cross-checked against the artifact (fail-closed).
2. Build leak-free training features via group-disjoint 3-fold OOF refits on
   the training rows only: calibrated gate score, text-presence score, and the
   router's per-row best action plus predicted best error (brief §6.5).
3. Fit the utility regressor on all training rows (target = marginal Overall
   utility of a rescue, never ``target_present``).
4. On validation, sweep ``delta`` over a fixed grid; for each delta only the
   gray-zone rejects may flip to accept.  A delta is feasible iff raw RR >=
   0.95 and bootstrap RR p05 >= 0.93; the winner is the feasible delta with
   the best validation Overall, and it must beat the champion, otherwise the
   experiment is REJECTed and nothing is published except the verdict.

Outputs (fail-closed on an existing root): the fitted rescue pickle, the
selection artifact, per-delta metrics, the §6.7 rescue diagnostics, and a
short report.  Reference labels never enter any published file.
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

from scripts.r12_dataa_internal_eval import _common, _fit, _join, _load_labels, _sha, expand_train_labels
from scripts.r14_baseline_replay import _contributions, _frozen_selection, _selection_scores
from xh202615.metrics import cer_stats
from xh202615.r12_calibrated_gate import (
    BASE_MODELS,
    _validation_calibrated_scores,
)
from xh202615.r12_candidate_router import (
    ROUTER_ACTIONS,
    fit_train_candidate_router,
    predict_router_actions,
)
from xh202615.r12_text_presence import fit_train_text_presence, predict_text_presence
from xh202615.r14_grayzone_rescue import (
    apply_rescue_decisions,
    fit_train_grayzone_rescue,
    predict_rescue_scores,
    save_grayzone_rescue,
)


SEED = 20260812
N_SPLITS = 3
RAW_RR_FLOOR = 0.95
BOOTSTRAP_RR_FLOOR = 0.93
METRIC_TOLERANCE = 1e-9


def _sorted_train_order(train_rows, joined_by_id):
    return sorted(range(len(train_rows)), key=lambda i: (joined_by_id[train_rows[i].id].group, train_rows[i].id))


def _group_folds(group_names: Sequence[str], n_splits: int = N_SPLITS) -> dict[str, int]:
    array = np.asarray(group_names)
    fold_of_group: dict[str, int] = {}
    for fold, (_, test_index) in enumerate(
        GroupKFold(n_splits=n_splits).split(np.zeros(len(array)), groups=array)
    ):
        for group in np.unique(array[test_index]):
            fold_of_group[str(group)] = fold
    return fold_of_group


def _oof_text_presence(train_rows, joined_by_id, train_labels):
    order = _sorted_train_order(train_rows, joined_by_id)
    ordered_rows = [train_rows[i] for i in order]
    groups = [joined_by_id[row.id].group for row in ordered_rows]
    fold_of_group = _group_folds(groups)
    oof = np.full(len(ordered_rows), np.nan, dtype=np.float64)
    for fold in sorted(set(fold_of_group.values())):
        test_index = [i for i, group in enumerate(groups) if fold_of_group[group] == fold]
        train_index = [i for i, group in enumerate(groups) if fold_of_group[group] != fold]
        model = fit_train_text_presence(
            [ordered_rows[i] for i in train_index],
            {ordered_rows[i].id: train_labels[ordered_rows[i].id] for i in train_index},
            seed=SEED,
        )
        oof[test_index] = predict_text_presence(model, [ordered_rows[i] for i in test_index])
    if not np.isfinite(oof).all():
        raise ValueError("OOF text-presence scores must be finite and complete")
    return ordered_rows, oof


def _oof_router(train_rows, joined_by_id, train_labels):
    """OOF router outputs for ALL train rows; each fold fits its positives only.

    The router trains on positives, but the rescue feature ``router_pred_min_cer``
    must exist for negatives too (their utility target is a fixed constant, yet
    the feature vector still needs the router's prediction), so each fold scores
    every held-out row.
    """

    order = _sorted_train_order(train_rows, joined_by_id)
    ordered_rows = [train_rows[i] for i in order]
    groups = [joined_by_id[row.id].group for row in ordered_rows]
    fold_of_group = _group_folds(groups)
    n_actions = len(ROUTER_ACTIONS)
    predicted = np.full((len(ordered_rows), n_actions), np.nan, dtype=np.float64)
    from xh202615.r12_candidate_router import build_router_matrix

    for fold in sorted(set(fold_of_group.values())):
        test_index = [i for i, group in enumerate(groups) if fold_of_group[group] == fold]
        train_index = [i for i, group in enumerate(groups) if fold_of_group[group] != fold]
        fold_train_rows = [ordered_rows[i] for i in train_index]
        positive_train = [row for row in fold_train_rows if train_labels[row.id] is not None]
        router = fit_train_candidate_router(
            positive_train,
            [joined_by_id[row.id] for row in positive_train],
            {row.id: train_labels[row.id] for row in positive_train},
            seed=SEED,
        )
        matrix, keys, schema = build_router_matrix(
            [ordered_rows[i] for i in test_index],
            [joined_by_id[ordered_rows[i].id] for i in test_index],
        )
        if schema != router.feature_schema:
            raise ValueError("OOF router feature schema drift")
        values = np.asarray(router.model.predict(matrix), dtype=np.float64)
        predicted[test_index, :] = values.reshape(len(test_index), n_actions)
    if not np.isfinite(predicted).all():
        raise ValueError("OOF router predictions must be finite and complete")
    argmin = np.argmin(predicted, axis=1)
    return ordered_rows, [ROUTER_ACTIONS[int(index)] for index in argmin], predicted.min(axis=1)


def _selection_scores_from_calibrated(
    frozen, calibrated: Mapping[str, np.ndarray], text_scores: np.ndarray
) -> np.ndarray:
    """Champion score dispatch when calibrated marginals are already available."""

    from xh202615.r12_calibrated_gate import (
        _BLEND_MODEL_NAME,
        _REJECT_ALL_MODEL_NAME,
        _TEXT_FUSION_MODEL_NAME,
    )

    if frozen.selected_model_name == _REJECT_ALL_MODEL_NAME:
        return np.full(len(text_scores), -1.0, dtype=np.float64)
    if frozen.selected_model_name == _TEXT_FUSION_MODEL_NAME:
        weight = frozen.selected_blend_weight
        return (1.0 - weight) * calibrated[BASE_MODELS[1]] + weight * text_scores
    if frozen.selected_model_name == _BLEND_MODEL_NAME:
        weight = frozen.selected_blend_weight
        return (
            (1.0 - weight) * calibrated[BASE_MODELS[0]]
            + weight * calibrated[BASE_MODELS[1]]
        )
    if frozen.selected_model_name in frozen.base_model_names:
        return np.asarray(calibrated[frozen.selected_model_name], dtype=np.float64)
    raise ValueError(f"unknown selected model name: {frozen.selected_model_name}")


def _decision_metrics(decisions: np.ndarray, contributions, negative_count: int) -> dict[str, float]:
    positive = np.asarray(contributions.is_positive, dtype=np.bool_)
    ref_chars = np.asarray(contributions.ref_chars, dtype=np.int64)
    accepted = np.asarray(decisions, dtype=np.bool_)
    errors = np.zeros(len(ref_chars), dtype=np.int64)
    accepted_positive = accepted & positive
    errors[accepted_positive] = (
        contributions.substitutions[accepted_positive]
        + contributions.insertions[accepted_positive]
        + contributions.deletions[accepted_positive]
    )
    rejected_positive = (~accepted) & positive
    errors[rejected_positive] = ref_chars[rejected_positive]
    total_ref = int(ref_chars.sum())
    cer = errors.sum() / total_ref if total_ref else 0.0
    correct_reject = int(((~accepted) & (~positive)).sum())
    rr = correct_reject / negative_count if negative_count else 0.0
    return {"cer": float(cer), "rr": float(rr), "overall": float(((1.0 - cer) + rr) / 2.0)}


def _bootstrap_rr_p05(
    decisions: np.ndarray, contributions, groups: Sequence[str], n_boot: int, seed: int
) -> float:
    positive = np.asarray(contributions.is_positive, dtype=np.bool_)
    negative = ~positive
    correct_reject = ((~np.asarray(decisions, dtype=np.bool_)) & negative).astype(np.int64)
    group_array = np.asarray(groups)
    group_names, codes = np.unique(group_array, return_inverse=True)
    n_groups = len(group_names)
    group_correct = np.bincount(codes, weights=correct_reject, minlength=n_groups)
    group_negative = np.bincount(codes, weights=negative.astype(np.int64), minlength=n_groups)
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    attempted = 0
    while len(samples) < n_boot:
        attempted += 1
        multiplicities = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups).astype(np.int64)
        negatives = int(group_negative @ multiplicities)
        if negatives == 0 or int(group_negative @ multiplicities) == 0:
            continue
        samples.append(int(group_correct @ multiplicities) / negatives)
    return float(np.quantile(np.asarray(samples, dtype=np.float64), 0.05))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--extra-cache-root", type=Path, required=True)
    parser.add_argument("--selection-artifact", type=Path, required=True,
                        help="frozen r14a champion selection artifact")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bootstrap-count", type=int, default=2000)
    args = parser.parse_args(argv)

    artifact = json.loads(args.selection_artifact.read_text(encoding="utf-8-sig"))
    selection = artifact["selection"]
    frozen = _frozen_selection(selection)
    if isinstance(frozen.threshold, str):
        raise ValueError("grayzone rescue requires a finite frozen champion threshold")
    threshold = float(frozen.threshold)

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
    from xh202615.r13_extra_features import attach_extra_rows, load_extra_cache

    extra_records, _extra_manifest = load_extra_cache(args.extra_cache_root)
    joined = attach_extra_rows(joined, extra_records)
    joined_by_id = {item.id: item for item in joined}

    gate, router, text, _fit_rows, _ = _fit(
        rows, joined, all_labels, roles, include_validation=False
    )
    if gate.feature_schema_digest != str(selection["feature_schema_digest"]):
        raise ValueError("refit gate schema digest differs from the frozen selection")
    if router.to_public_dict() != selection["router"]:
        raise ValueError("refit router identity differs from the frozen selection artifact")

    # --- leak-free OOF features on training rows --------------------------
    oof_rows, oof_text_raw = _oof_text_presence(_fit_rows, joined_by_id, train_labels)
    oof_text_by_id = {row.id: float(value) for row, value in zip(oof_rows, oof_text_raw)}
    oof_text = [oof_text_by_id[row.id] for row in _fit_rows]
    oof_router_rows, oof_router_actions, oof_router_min = _oof_router(
        _fit_rows, joined_by_id, train_labels
    )
    oof_calibrated = _validation_calibrated_scores(gate, dict(gate.oof_scores))
    oof_scores = _selection_scores_from_calibrated(
        frozen, oof_calibrated, np.asarray(oof_text, dtype=np.float64)
    )
    oof_router_action_by_id = {
        row.id: action for row, action in zip(oof_router_rows, oof_router_actions)
    }
    oof_router_min_by_id = {
        row.id: float(value) for row, value in zip(oof_router_rows, oof_router_min)
    }
    oof_router_min_all = [oof_router_min_by_id[row.id] for row in _fit_rows]

    rescue = fit_train_grayzone_rescue(
        _fit_rows,
        [joined_by_id[row.id] for row in _fit_rows],
        train_labels,
        oof_scores,
        oof_text,
        oof_router_min_all,
        oof_router_action_by_id,
        threshold=threshold,
        seed=SEED,
    )

    # --- validation scores under the frozen champion ----------------------
    validation_joined = [joined_by_id[row.id] for row in validation_rows]
    validation_text = predict_text_presence(text, validation_rows)
    validation_scores = _selection_scores(gate, frozen, validation_joined, validation_text)
    validation_actions = predict_router_actions(router, validation_rows, validation_joined)
    from xh202615.r12_candidate_router import build_router_matrix

    matrix, _keys, _schema = build_router_matrix(validation_rows, validation_joined)
    per_action_pred = np.asarray(router.model.predict(matrix), dtype=np.float64).reshape(
        len(validation_rows), len(ROUTER_ACTIONS)
    )
    validation_router_min = per_action_pred.min(axis=1)

    contributions = _contributions(validation_rows, validation_labels, validation_actions)
    champion_decisions = np.asarray(validation_scores) >= threshold
    champion_metrics = _decision_metrics(
        champion_decisions, contributions, int(sum(1 for value in validation_labels.values() if value is None))
    )
    for key in ("cer", "rr", "overall"):
        if abs(champion_metrics[key] - float(frozen.validation_raw_metrics[key])) > METRIC_TOLERANCE:
            raise ValueError(
                f"recomputed champion {key} {champion_metrics[key]!r} disagrees with the "
                f"frozen validation_raw_metrics {frozen.validation_raw_metrics[key]!r}"
            )

    validation_rescue_scores = predict_rescue_scores(
        rescue, validation_rows, validation_joined,
        list(np.asarray(validation_scores, dtype=np.float64)),
        list(np.asarray(validation_text, dtype=np.float64)),
        list(np.asarray(validation_router_min, dtype=np.float64)),
    )
    validation_groups = [joined_by_id[row.id].group for row in validation_rows]

    delta_reports = []
    for delta in rescue.delta_grid:
        decisions = apply_rescue_decisions(
            validation_scores, validation_rescue_scores, threshold, float(delta)
        )
        metrics = _decision_metrics(decisions, contributions, int(sum(1 for value in validation_labels.values() if value is None)))
        rr_p05 = _bootstrap_rr_p05(decisions, contributions, validation_groups, args.bootstrap_count, SEED)
        feasible = metrics["rr"] >= RAW_RR_FLOOR and rr_p05 >= BOOTSTRAP_RR_FLOOR
        delta_reports.append({
            "delta": float(delta),
            "cer": metrics["cer"],
            "rr": metrics["rr"],
            "overall": metrics["overall"],
            "rr_p05": rr_p05,
            "feasible": bool(feasible),
            "beats_champion": bool(metrics["overall"] > champion_metrics["overall"]),
            "false_reject_count": int(((~decisions) & np.asarray(contributions.is_positive, dtype=np.bool_)).sum()),
            "false_accept_count": int((decisions & (~np.asarray(contributions.is_positive, dtype=np.bool_))).sum()),
        })

    feasible_reports = [item for item in delta_reports if item["feasible"] and item["beats_champion"]]
    decision = "ADOPT" if feasible_reports else "REJECT"
    best = max(feasible_reports, key=lambda item: item["overall"]) if feasible_reports else None

    diagnostics = None
    if best is not None:
        delta_value = float(best["delta"])
        best_decisions = apply_rescue_decisions(
            validation_scores, validation_rescue_scores, threshold, delta_value
        )
        positive = np.asarray(contributions.is_positive, dtype=np.bool_)
        negative = ~positive
        grayzone = (np.asarray(validation_scores, dtype=np.float64) >= threshold - delta_value) & (
            np.asarray(validation_scores, dtype=np.float64) < threshold
        )
        flipped = best_decisions & (~champion_decisions)
        assert bool((flipped & ~grayzone).sum() == 0)
        rescued_positive = flipped & positive
        new_false_accept = flipped & negative
        ref_chars = np.asarray(contributions.ref_chars, dtype=np.int64)
        per_row_errors = np.where(
            best_decisions & positive,
            contributions.substitutions + contributions.insertions + contributions.deletions,
            ref_chars,
        )
        champion_row_errors = np.where(
            champion_decisions & positive,
            contributions.substitutions + contributions.insertions + contributions.deletions,
            ref_chars,
        )
        diagnostics = {
            "delta": delta_value,
            "grayzone_total": int(grayzone.sum()),
            "grayzone_positive": int((grayzone & positive).sum()),
            "grayzone_negative": int((grayzone & negative).sum()),
            "rescued_false_rejects": int(rescued_positive.sum()),
            "new_false_accepts": int(new_false_accept.sum()),
            "fa_per_rescued_fr": (
                float(new_false_accept.sum() / rescued_positive.sum()) if rescued_positive.sum() else 0.0
            ),
            "rescued_avg_ref_chars": (
                float(ref_chars[rescued_positive].mean()) if rescued_positive.sum() else 0.0
            ),
            "rescued_cer": (
                float(
                    per_row_errors[rescued_positive].sum() / ref_chars[rescued_positive].sum()
                )
                if rescued_positive.sum() and ref_chars[rescued_positive].sum() else 0.0
            ),
            "net_cer_chars_saved": int((champion_row_errors - per_row_errors).sum()),
            "rr_drop": float(champion_metrics["rr"] - best["rr"]),
            "overall_gain": float(best["overall"] - champion_metrics["overall"]),
        }

    payload = {
        "artifact_kind": "r14_grayzone_rescue_selection",
        "schema_version": "v1",
        "champion_artifact": str(args.selection_artifact),
        "champion_artifact_sha256": _sha(args.selection_artifact),
        "champion_threshold": threshold,
        "champion_validation_metrics": champion_metrics,
        "rescue": rescue.to_public_dict(),
        "rescue_model_digest": hashlib.sha256(
            json.dumps(rescue.to_public_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "delta_reports": delta_reports,
        "decision": decision,
        "selected_delta": (float(best["delta"]) if best is not None else None),
        "selection_metrics": (
            {"cer": best["cer"], "rr": best["rr"], "overall": best["overall"], "rr_p05": best["rr_p05"]}
            if best is not None else None
        ),
        "rescue_diagnostics": diagnostics,
        "floors": {"raw_rr": RAW_RR_FLOOR, "bootstrap_rr_p05": BOOTSTRAP_RR_FLOOR},
        "seed": SEED,
    }
    output_root = args.output_root
    if output_root.exists():
        raise FileExistsError(f"rescue output already exists: {output_root}")
    output_root.mkdir(parents=True)
    (output_root / "rescue_selection.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    save_grayzone_rescue(output_root / "rescue_model.pkl", rescue)

    lines = [
        "# Experiment: r14_grayzone_rescue(R14-D)",
        "",
        f"- champion: Overall {champion_metrics['overall']:.4f} / CER {champion_metrics['cer']:.4f} / RR {champion_metrics['rr']:.4f}",
        f"- rescue fit: {rescue.fit_row_count} rows(OOF gate/text/router 特征,utility 目标)",
        "",
        "| delta | CER | RR | Overall | RR p05 | 地板 | 胜过 champion |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for item in delta_reports:
        lines.append(
            f"| {item['delta']:.2f} | {item['cer']:.4f} | {item['rr']:.4f} | {item['overall']:.4f} | "
            f"{item['rr_p05']:.4f} | {'PASS' if item['feasible'] else 'FAIL'} | "
            f"{'yes' if item['beats_champion'] else 'no'} |"
        )
    lines += ["", f"## 决策:**{decision}**" + (f"(delta={best['delta']:.2f})" if best is not None else "")]
    if diagnostics is not None:
        lines += [
            "",
            f"- 灰区 {diagnostics['grayzone_total']} 行(正 {diagnostics['grayzone_positive']} / 负 {diagnostics['grayzone_negative']})",
            f"- 救回误拒 {diagnostics['rescued_false_rejects']},新增误接受 {diagnostics['new_false_accepts']}"
            f"(每救回 1 个 FR 付出 {diagnostics['fa_per_rescued_fr']:.2f} 个 FA)",
            f"- 救回样本平均参考长度 {diagnostics['rescued_avg_ref_chars']:.1f} 字,救回样本 CER {diagnostics['rescued_cer']:.4f}",
            f"- 净 CER 字符减少 {diagnostics['net_cer_chars_saved']},RR 下降 {diagnostics['rr_drop']:.4f},Overall {diagnostics['overall_gain']:+.4f}",
        ]
    (output_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "deltas": delta_reports}, ensure_ascii=False)[:700])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
