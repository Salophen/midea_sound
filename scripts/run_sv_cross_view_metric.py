#!/usr/bin/env python3
"""Train and evaluate one preregistered cross-view low-rank SV metric."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sv_expanded_public_dev import (
    _himia_pool,
    _load_embeddings,
    _magicdata_pool,
    _metric_summary,
    _trial_pool,
)
from xh202615.experiment_freeze import sha256_file
from xh202615.sv_cross_view_metric import (
    apply_bounded_low_rank_projection,
    apply_low_rank_projection,
)
from xh202615.sv_grouped_development import fit_threshold_policy, thresholds_for_row


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _project_torch(
    values: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    parameters: dict[str, object],
) -> torch.Tensor:
    if "bounded_residual_scale" not in parameters:
        return functional.normalize(values + (values @ right) @ left.T, dim=-1)
    base = functional.normalize(values, dim=-1)
    residual = (base @ right) @ left.T
    direction = functional.normalize(residual, dim=-1)
    return functional.normalize(
        base + float(parameters["bounded_residual_scale"]) * direction, dim=-1
    )


def _train_fold(
    *,
    fold: int,
    held: set[str],
    trials: list[dict[str, object]],
    cross_views: list[dict[str, str]],
    matrices: dict[str, np.ndarray],
    embeddings: dict[str, np.ndarray],
    parameters: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    fit = [
        row for row in trials
        if row["owner_speaker_id"] not in held and row["test_speaker_id"] not in held
    ]
    train_views = [row for row in cross_views if row["speaker_id"] not in held]
    owners = sorted({str(row["owner_speaker_id"]) for row in fit})
    owner_index = {owner: index for index, owner in enumerate(owners)}
    owner_enrollment = torch.as_tensor(
        np.stack([matrices[owner] for owner in owners]), dtype=torch.float32
    )
    view_paths = sorted({str(row["path"]) for row in fit})
    view_index = {path: index for index, path in enumerate(view_paths)}
    view_embeddings = torch.as_tensor(np.stack([
        embeddings[str((REPO_ROOT / path).resolve(strict=True))] for path in view_paths
    ]), dtype=torch.float32)
    row_owner = torch.as_tensor([owner_index[str(row["owner_speaker_id"])] for row in fit])
    row_view = torch.as_tensor([view_index[str(row["path"])] for row in fit])

    by_view: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(fit):
        by_view[str(row["view_id"])].append(index)
    target_indices = []
    negative_indices = []
    pair_weights = []
    for values in by_view.values():
        targets = [index for index in values if str(fit[index]["label"]) == "target"]
        negatives = [index for index in values if str(fit[index]["label"]) == "nontarget"]
        if len(targets) != 1 or not negatives:
            raise ValueError("training trial group lacks target or hard negative")
        group_mass = 2.0 * float(fit[targets[0]]["sample_weight"])
        for negative in negatives:
            target_indices.append(targets[0])
            negative_indices.append(negative)
            pair_weights.append(group_mass / len(negatives))
    target_indices_t = torch.as_tensor(target_indices)
    negative_indices_t = torch.as_tensor(negative_indices)
    pair_weights_t = torch.as_tensor(pair_weights, dtype=torch.float32)

    cross_paths = [str(row["path"]) for row in train_views]
    cross_embeddings = torch.as_tensor(np.stack([
        embeddings[str((REPO_ROOT / path).resolve(strict=True))] for path in cross_paths
    ]), dtype=torch.float32)
    by_group: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(train_views):
        by_group[row["source_group_id"]].append(index)
    first_indices = []
    other_indices = []
    consistency_weights = []
    for values in by_group.values():
        if len(values) < 2:
            raise ValueError("cross-view group must contain at least two views")
        group_mass = sum(float(train_views[index]["sample_weight"]) for index in values)
        for other in values[1:]:
            first_indices.append(values[0])
            other_indices.append(other)
            consistency_weights.append(group_mass / (len(values) - 1))
    first_indices_t = torch.as_tensor(first_indices)
    other_indices_t = torch.as_tensor(other_indices)
    consistency_weights_t = torch.as_tensor(consistency_weights, dtype=torch.float32)

    dimension = int(owner_enrollment.shape[-1])
    rank = int(parameters["rank"])
    generator = torch.Generator().manual_seed(int(parameters["random_seed"]) + fold)
    if "bounded_residual_scale" in parameters:
        left = torch.nn.Parameter(
            torch.randn((dimension, rank), generator=generator, dtype=torch.float32) * 0.01
        )
        right = torch.nn.Parameter(
            torch.randn((dimension, rank), generator=generator, dtype=torch.float32) * 0.01
        )
    else:
        left = torch.nn.Parameter(torch.zeros((dimension, rank), dtype=torch.float32))
        right = torch.nn.Parameter(
            torch.randn((dimension, rank), generator=generator, dtype=torch.float32) * 0.01
        )
    optimizer = torch.optim.Adam(
        (left, right), lr=float(parameters["learning_rate"])
    )
    losses = []
    for _ in range(int(parameters["epochs"])):
        optimizer.zero_grad(set_to_none=True)
        projected_enrollment = _project_torch(
            owner_enrollment.reshape(-1, dimension), left, right, parameters
        ).reshape(len(owners), owner_enrollment.shape[1], dimension)
        centroids = functional.normalize(projected_enrollment.mean(dim=1), dim=1)
        projected_views = _project_torch(view_embeddings, left, right, parameters)
        centroid_scores = (centroids[row_owner] * projected_views[row_view]).sum(dim=1)
        individual_scores = (
            projected_enrollment[row_owner] * projected_views[row_view, None, :]
        ).sum(dim=2)
        trial_scores = 0.5 * (
            centroid_scores + individual_scores.median(dim=1).values
        )
        separation = functional.softplus(
            float(parameters["score_scale"]) * (
                trial_scores[negative_indices_t]
                - trial_scores[target_indices_t]
                + float(parameters["triplet_margin"])
            )
        )
        separation_loss = (separation * pair_weights_t).sum() / pair_weights_t.sum()
        projected_cross = _project_torch(cross_embeddings, left, right, parameters)
        consistency = 1.0 - (
            projected_cross[first_indices_t] * projected_cross[other_indices_t]
        ).sum(dim=1)
        consistency_loss = (
            consistency * consistency_weights_t
        ).sum() / consistency_weights_t.sum()
        regularization = left.square().mean() + right.square().mean()
        loss = (
            separation_loss
            + float(parameters["consistency_weight"]) * consistency_loss
            + float(parameters["identity_regularization"]) * regularization
        )
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite metric loss in fold {fold}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return (
        left.detach().cpu().numpy(),
        right.detach().cpu().numpy(),
        {
            "fold": fold,
            "fit_trial_rows": len(fit),
            "fit_trial_groups": len(by_view),
            "cross_view_rows": len(train_views),
            "cross_view_groups": len(by_group),
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "loss_reduction": losses[0] - losses[-1],
        },
    )


def _score_trials(
    rows: list[dict[str, object]],
    matrices: dict[str, np.ndarray],
    embeddings: dict[str, np.ndarray],
    left: np.ndarray,
    right: np.ndarray,
    parameters: dict[str, object],
) -> list[dict[str, object]]:
    def project(values: np.ndarray) -> np.ndarray:
        if "bounded_residual_scale" in parameters:
            return apply_bounded_low_rank_projection(
                values,
                left,
                right,
                residual_scale=float(parameters["bounded_residual_scale"]),
            )
        return apply_low_rank_projection(values, left, right)

    projected_enrollment = {
        owner: project(matrix)
        for owner, matrix in matrices.items()
    }
    projected_centroids = {}
    for owner, matrix in projected_enrollment.items():
        centroid = matrix.mean(axis=0)
        projected_centroids[owner] = centroid / max(float(np.linalg.norm(centroid)), 1e-8)
    projected_test = {}
    scored = []
    for row in rows:
        path = str((REPO_ROOT / str(row["path"])).resolve(strict=True))
        if path not in projected_test:
            projected_test[path] = project(embeddings[path])[0]
        vector = projected_test[path]
        owner = str(row["owner_speaker_id"])
        individual = projected_enrollment[owner] @ vector
        centroid = float(projected_centroids[owner] @ vector)
        median = float(np.median(individual))
        scored.append({
            **row,
            "projected_centroid": centroid,
            "projected_individual_median": median,
            "score": 0.5 * (centroid + median),
        })
    return scored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=REPO_ROOT / "configs/sv_cross_view_metric_v1.json",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["schema_version"] not in {
        "sv_cross_view_metric_v1", "sv_cross_view_bounded_metric_v2"
    }:
        raise ValueError("unexpected cross-view metric schema")
    if config["policy"].get("single_preregistered_candidate") is not True:
        raise ValueError("cross-view metric must remain a single preregistered candidate")
    source_config_path = REPO_ROOT / config["source_config"]
    source = json.loads(source_config_path.read_text(encoding="utf-8"))
    source_summary_path = REPO_ROOT / source["output_dir"] / "summary.json"
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    output_dir = REPO_ROOT / config["output_dir"]
    cross_report_path = REPO_ROOT / config.get(
        "cross_view_manifest_report",
        str(Path(config["output_dir"]) / "cross_view_manifest_report.json"),
    )
    cross_validation_path = REPO_ROOT / config.get(
        "cross_view_manifest_validation",
        str(Path(config["output_dir"]) / "cross_view_manifest_validation.json"),
    )
    cross_validation = json.loads(cross_validation_path.read_text(encoding="utf-8"))
    if cross_validation["artifact_validation"] != "PASS":
        raise ValueError("cross-view manifest has not passed validation")
    balanced_report_path = REPO_ROOT / source["output_dir"] / "training_manifest_report.json"
    balanced_validation_path = REPO_ROOT / source["output_dir"] / "training_manifest_validation.json"
    balanced_validation = json.loads(balanced_validation_path.read_text(encoding="utf-8"))
    if balanced_validation["artifact_validation"] != "PASS":
        raise ValueError("balanced trial manifest has not passed validation")

    himia_views, himia_matrices, himia_centroids = _himia_pool(source)
    magic_views, magic_matrices, magic_centroids = _magicdata_pool(source)
    embeddings = _load_embeddings(
        source["himia"]["embedding_shards"] + source["magicdata"]["embedding_shards"]
    )
    matrices = {**himia_matrices, **magic_matrices}
    trials = _trial_pool(
        himia_views + magic_views,
        matrices,
        {**himia_centroids, **magic_centroids},
        embeddings,
        hard_negative_count=int(source["hard_negatives_per_source"]),
    )
    balanced_rows = _rows(REPO_ROOT / config["balanced_trial_manifest"])
    if len(trials) != len(balanced_rows):
        raise ValueError("balanced trial reconstruction count mismatch")
    identity_fields = (
        "dataset", "source_group_id", "view_id", "owner_speaker_id",
        "test_speaker_id", "label", "condition", "path",
    )
    for index, (trial, balanced) in enumerate(zip(trials, balanced_rows, strict=True)):
        if any(str(trial[field]) != balanced[field] for field in identity_fields):
            raise ValueError(f"balanced trial reconstruction mismatch at row {index}")
        trial["sample_weight"] = float(balanced["sample_weight"])
    cross_views = _rows(REPO_ROOT / config["cross_view_manifest"])
    fold_map = {key: int(value) for key, value in source_summary["fold_map"].items()}

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fold_models = []
    oof = []
    for fold in range(int(source["fold_count"])):
        held = {speaker for speaker, value in fold_map.items() if value == fold}
        left, right, training = _train_fold(
            fold=fold,
            held=held,
            trials=trials,
            cross_views=cross_views,
            matrices=matrices,
            embeddings=embeddings,
            parameters=config["projection"],
        )
        fit_rows = [
            row for row in trials
            if row["owner_speaker_id"] not in held and row["test_speaker_id"] not in held
        ]
        evaluation_rows = [
            row for row in trials
            if row["owner_speaker_id"] in held and row["test_speaker_id"] in held
        ]
        fit_scored = _score_trials(
            fit_rows, matrices, embeddings, left, right, config["projection"]
        )
        threshold_model = fit_threshold_policy(
            fit_scored,
            score_field="score",
            policy=config["threshold_policy"],
            max_confident_error=float(config["max_confident_error"]),
            confidence=float(config["confidence"]),
        )
        for row in _score_trials(
            evaluation_rows, matrices, embeddings, left, right, config["projection"]
        ):
            low, high = thresholds_for_row(threshold_model, row)
            score = float(row["score"])
            oof.append({
                **row,
                "fold": fold,
                "low_threshold": low,
                "high_threshold": high,
                "decision": "accept" if score >= high else "reject" if score <= low else "route",
            })
        fold_models.append({
            **training,
            "held_speakers": sorted(held),
            "left": left.tolist(),
            "right": right.tolist(),
            "threshold_model": threshold_model,
        })
        print(json.dumps({"fold": fold, **training}, ensure_ascii=False), flush=True)

    result = _metric_summary(
        oof,
        tuple(source_summary["conditions"]),
        error_max=float(config["max_confident_error"]),
        coverage_min=float(config["minimum_decided_coverage"]),
    )
    eligible = bool(result["all_condition_gates_pass"])
    scores_path = output_dir / "oof_scores.csv"
    models_path = output_dir / "fold_models.json"
    score_fields = (
        "dataset", "source_group_id", "view_id", "owner_speaker_id", "test_speaker_id",
        "label", "label_value", "condition", "speech_duration", "snr_proxy_db",
        "hard_negative_rank", "projected_centroid", "projected_individual_median",
        "score", "fold", "low_threshold", "high_threshold", "decision",
    )
    _write_csv(scores_path, [{field: row[field] for field in score_fields} for row in oof])
    _write_json(models_path, {
        "schema_version": "sv_cross_view_low_rank_fold_models_v1",
        "projection": config["projection"],
        "score": config["score"],
        "threshold_policy": config["threshold_policy"],
        "fold_models": fold_models,
        "development_only": True,
        "fresh_holdout_validated": False,
    })
    baseline = source_summary["selected_result"]
    bounded = "bounded_residual_scale" in config["projection"]
    status_prefix = "CROSS_VIEW_BOUNDED_METRIC" if bounded else "CROSS_VIEW_METRIC"
    summary = {
        "schema_version": config["schema_version"],
        "status": (
            f"{status_prefix}_CANDIDATE_READY_FOR_NEW_FRESH_HOLDOUT"
            if eligible else f"{status_prefix}_NO_ROBUST_CANDIDATE"
        ),
        "candidate": config.get("candidate_name", "low_rank8_cross_view_metric_v1"),
        "candidate_eligible_for_new_fresh_holdout": eligible,
        "result": result,
        "baseline_candidate": source_summary["selected_candidate"],
        "baseline_result": baseline,
        "combined_delta": {
            key: float(result["combined"][key]) - float(baseline["combined"][key])
            for key in (
                "decided_coverage", "confident_false_accept_rate",
                "confident_false_reject_rate", "decided_accuracy",
            )
        },
        "counts": {
            "trial_rows": len(trials),
            "oof_rows": len(oof),
            "cross_view_rows": len(cross_views),
            "speakers": len(fold_map),
        },
        "policy": config["policy"],
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
        "fresh_holdout_validated": False,
        "inference_cost": {
            "new_encoder_forwards": 0,
            "added_parameters": 2 * 256 * int(config["projection"]["rank"]),
            "description": "one rank-8 residual projection for enrollment and test embeddings",
        },
        "artifacts": {
            "config": {"sha256": sha256_file(args.config)},
            "source_config": {"sha256": sha256_file(source_config_path)},
            "source_summary": {"sha256": sha256_file(source_summary_path)},
            "balanced_trial_manifest": {
                "sha256": sha256_file(REPO_ROOT / config["balanced_trial_manifest"])
            },
            "balanced_manifest_report": {"sha256": sha256_file(balanced_report_path)},
            "balanced_manifest_validation": {"sha256": sha256_file(balanced_validation_path)},
            "cross_view_manifest": {
                "sha256": sha256_file(REPO_ROOT / config["cross_view_manifest"])
            },
            "cross_view_manifest_report": {"sha256": sha256_file(cross_report_path)},
            "cross_view_manifest_validation": {"sha256": sha256_file(cross_validation_path)},
            "oof_scores.csv": {"sha256": sha256_file(scores_path)},
            "fold_models.json": {"sha256": sha256_file(models_path)},
        },
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "eligible_for_new_fresh_holdout": eligible,
        "combined": result["combined"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
