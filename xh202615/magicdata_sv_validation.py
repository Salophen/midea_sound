"""Independent checks for the MAGICDATA speaker-gate development artifacts."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from .experiment_freeze import sha256_file
from .himia_sv import conditioned_dual_threshold_metrics
from .himia_sv_full import gate_decision, shard_inventory


EXPECTED_SPLIT_SPEAKERS = {
    "public_train": 14,
    "public_validation": 3,
    "public_test": 3,
}
EXPECTED_CONDITIONS = {
    "clean",
    "real_rir",
    "simulated_rir",
    "noise_10db",
    "noise_5db",
    "real_rir_noise_5db",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _assert_close(actual: float, expected: float, *, name: str) -> None:
    if math.isnan(actual) and math.isnan(expected):
        return
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"metric mismatch for {name}: {actual} != {expected}")


def metrics_from_score_rows(rows: Sequence[Mapping[str, str]]) -> Mapping[str, float]:
    if not rows:
        raise ValueError("score rows are required")
    return conditioned_dual_threshold_metrics(
        [float(row["raw"]) for row in rows],
        [1 if row["label"] == "target" else 0 for row in rows],
        [float(row["low"]) for row in rows],
        [float(row["high"]) for row in rows],
    )


def external_metrics_from_score_rows(rows: Sequence[Mapping[str, str]]) -> Mapping[str, float]:
    if not rows:
        raise ValueError("external score rows are required")
    return conditioned_dual_threshold_metrics(
        [float(row["score"]) for row in rows],
        [1 if row["label"] == "target" else 0 for row in rows],
        [float(row["low"]) for row in rows],
        [float(row["high"]) for row in rows],
    )


def validate_external_evaluation_artifacts(repo_root: Path, config_path: Path) -> dict[str, object]:
    """Independently replay the locked external evaluation's artifact checks."""
    root = Path(repo_root).resolve(strict=True)
    config = json.loads(Path(config_path).resolve(strict=True).read_text(encoding="utf-8"))
    if config.get("schema_version") != "magicdata_sv_external_eval_v1":
        raise ValueError("unexpected external-evaluation config schema")
    output_dir = (root / config["output_dir"]).resolve(strict=True)
    manifest_path = (root / config["conditions_manifest"]).resolve(strict=True)
    gate_path = (root / config["locked_gate"]).resolve(strict=True)
    scores_path = output_dir / "scores.csv"
    routes_path = output_dir / "gray_zone_routes.csv"
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))

    files = {
        "conditions_manifest": manifest_path,
        "locked_gate.json": gate_path,
        "scores.csv": scores_path,
        "gray_zone_routes.csv": routes_path,
    }
    for name, path in files.items():
        if sha256_file(path) != summary["artifacts"][name]["sha256"]:
            raise ValueError(f"external artifact hash mismatch: {name}")
    if shard_inventory(output_dir / "embedding_shards") != summary["artifacts"]["embedding_shards"]:
        raise ValueError("external embedding shard inventory mismatch")
    expected_policy = {
        "single_locked_evaluation": True,
        "gate_retrained_or_adjusted": False,
        "uses_mic_or_distance_metadata": False,
        "competition_data_used": False,
    }
    if summary.get("policy") != expected_policy:
        raise ValueError("external evaluation policy boundary mismatch")

    manifest_rows = _read_csv(manifest_path)
    scores = _read_csv(scores_path)
    routes = _read_csv(routes_path)
    if len(manifest_rows) != 4800 or len(scores) != 4800:
        raise ValueError("external manifest and scores must each contain 4800 rows")
    manifest_ids = {row["condition_id"] for row in manifest_rows}
    score_ids = {row["condition_id"] for row in scores}
    if len(manifest_ids) != 4800 or score_ids != manifest_ids:
        raise ValueError("external score IDs do not exactly match the locked manifest")
    by_pair: dict[str, set[str]] = defaultdict(set)
    for row in scores:
        if row["condition"] not in EXPECTED_CONDITIONS:
            raise ValueError(f"invalid external condition: {row['condition_id']}")
        if row["label"] == "target" and row["owner_speaker_id"] != row["test_speaker_id"]:
            raise ValueError(f"invalid external target pair: {row['condition_id']}")
        if row["label"] == "nontarget" and row["owner_speaker_id"] == row["test_speaker_id"]:
            raise ValueError(f"invalid external nontarget pair: {row['condition_id']}")
        expected = gate_decision(float(row["score"]), low=float(row["low"]), high=float(row["high"]))
        if row["decision"] != expected:
            raise ValueError(f"external decision mismatch: {row['condition_id']}")
        by_pair[row["pair_id"]].add(row["condition"])
    if len(by_pair) != 800 or any(value != EXPECTED_CONDITIONS for value in by_pair.values()):
        raise ValueError("external pairs do not each have the complete six-condition set")
    route_ids = {row["condition_id"] for row in routes}
    expected_route_ids = {row["condition_id"] for row in scores if row["decision"] == "route"}
    if len(route_ids) != len(routes) or route_ids != expected_route_ids:
        raise ValueError("gray-zone routes are not the exact score subset")

    combined = external_metrics_from_score_rows(scores)
    for name, expected in summary["metrics"]["combined"].items():
        _assert_close(float(combined[name]), float(expected), name=f"external/combined/{name}")
    condition_pass = {}
    for condition in sorted(EXPECTED_CONDITIONS):
        metrics = external_metrics_from_score_rows(
            [row for row in scores if row["condition"] == condition]
        )
        for name, expected in summary["metrics"]["by_condition"][condition].items():
            _assert_close(float(metrics[name]), float(expected), name=f"external/{condition}/{name}")
        condition_pass[condition] = (
            metrics["confident_false_accept_rate"] <= config["acceptance"]["confident_far_max"]
            and metrics["confident_false_reject_rate"] <= config["acceptance"]["confident_frr_max"]
            and metrics["decided_coverage"] >= config["acceptance"]["decided_coverage_min"]
        )
    if condition_pass != summary["condition_pass"]:
        raise ValueError("external condition pass flags mismatch")
    expected_status = "PASS" if all(condition_pass.values()) else "FAIL"
    if summary["status"] != expected_status:
        raise ValueError("external status mismatch")
    return {
        "schema_version": "magicdata_sv_external_validation_v1",
        "artifact_validation": "PASS",
        "evaluation_status": expected_status,
        "counts": {"rows": len(scores), "routes": len(routes), "pairs": len(by_pair)},
        "condition_pass": condition_pass,
        "combined": combined,
        "validated_artifact_hashes": {name: sha256_file(path) for name, path in files.items()},
        "embedding_shards": shard_inventory(output_dir / "embedding_shards"),
    }


def validate_domain_adaptation_artifacts(repo_root: Path, config_path: Path) -> dict[str, object]:
    """Validate hashes, split isolation, pair semantics, decisions and metrics.

    A PASS here means the development artifacts are internally reproducible. It
    deliberately never grants promotion: the prior MAGICDATA global holdout was
    observed before this domain-adaptation experiment.
    """
    root = Path(repo_root).resolve(strict=True)
    config_file = Path(config_path).resolve(strict=True)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if config.get("schema_version") != "magicdata_sv_domain_adapt_v1":
        raise ValueError("unexpected domain-adaptation config schema")

    output_dir = (root / config["output_dir"]).resolve(strict=True)
    summary_path = output_dir / "summary.json"
    gate_path = output_dir / "locked_gate.json"
    cohort_path = output_dir / "cohort_centroids.npz"
    scores_path = output_dir / "audit_scores.csv"
    manifest_path = (root / config["domain_conditions_manifest"]).resolve(strict=True)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    gate = json.loads(gate_path.read_text(encoding="utf-8"))

    expected_artifacts = {
        "domain_manifest": manifest_path,
        "locked_gate.json": gate_path,
        "cohort_centroids.npz": cohort_path,
        "audit_scores.csv": scores_path,
    }
    for name, path in expected_artifacts.items():
        recorded = summary["artifacts"][name]["sha256"]
        actual = sha256_file(path)
        if actual != recorded:
            raise ValueError(f"artifact hash mismatch: {name}")

    if gate.get("uses_mic_or_distance_metadata") is not False:
        raise ValueError("locked gate must not use mic or distance metadata")
    if gate.get("score_type") != "raw":
        raise ValueError("this validator expects the locked raw-score gate")
    if summary["policy"].get("datasetA_used") is not False:
        raise ValueError("DatasetA boundary was not preserved")
    if summary["policy"].get("this_is_development_not_fresh_promotion_evidence") is not True:
        raise ValueError("development-only evidence policy is missing")
    if summary["policy"].get("magicdata_prior_global_holdout_was_already_observed") is not True:
        raise ValueError("consumed-holdout policy is missing")

    magic_rows = _read_csv(root / config["magicdata_manifest"])
    speaker_split = {row["speaker_id"]: row["experiment_split"] for row in magic_rows}
    manifest_rows = _read_csv(manifest_path)
    if len(manifest_rows) != 4800:
        raise ValueError(f"expected 4800 domain rows, found {len(manifest_rows)}")
    if len({row["row_id"] for row in manifest_rows}) != len(manifest_rows):
        raise ValueError("domain row IDs are not unique")

    split_speakers: dict[str, set[str]] = defaultdict(set)
    split_condition_counts: Counter[tuple[str, str]] = Counter()
    trial_conditions: dict[str, set[str]] = defaultdict(set)
    for row in manifest_rows:
        split = row["split"]
        owner = row["owner_speaker_id"]
        test = row["test_speaker_id"]
        label = row["label"]
        condition = row["condition"]
        if speaker_split.get(owner) != split or speaker_split.get(test) != split:
            raise ValueError(f"cross-split speaker pair: {row['row_id']}")
        if label == "target" and owner != test:
            raise ValueError(f"invalid target pair: {row['row_id']}")
        if label == "nontarget" and owner == test:
            raise ValueError(f"invalid nontarget pair: {row['row_id']}")
        if label not in {"target", "nontarget"}:
            raise ValueError(f"invalid label: {row['row_id']}")
        if condition not in EXPECTED_CONDITIONS:
            raise ValueError(f"invalid condition: {row['row_id']}")
        if not (root / row["conditioned_test_path"]).is_file():
            raise FileNotFoundError(f"missing conditioned audio: {row['conditioned_test_path']}")
        split_speakers[split].update((owner, test))
        split_condition_counts[(split, condition)] += 1
        trial_conditions[row["row_id"].rsplit(":", 1)[0]].add(condition)

    for split, expected_speakers in EXPECTED_SPLIT_SPEAKERS.items():
        actual_speakers = len(split_speakers[split])
        if actual_speakers != expected_speakers:
            raise ValueError(f"speaker count mismatch for {split}: {actual_speakers}")
        expected_per_condition = expected_speakers * 40
        for condition in EXPECTED_CONDITIONS:
            actual = split_condition_counts[(split, condition)]
            if actual != expected_per_condition:
                raise ValueError(f"condition count mismatch for {split}/{condition}: {actual}")
    if any(conditions != EXPECTED_CONDITIONS for conditions in trial_conditions.values()):
        raise ValueError("a base trial does not have the complete six-condition set")

    expected_counts = {"train_rows": 3360, "validation_rows": 720, "audit_rows": 720}
    if summary["counts"] != expected_counts:
        raise ValueError(f"summary row counts mismatch: {summary['counts']}")

    score_rows = _read_csv(scores_path)
    if len(score_rows) != 720 or len({row["row_id"] for row in score_rows}) != 720:
        raise ValueError("audit score rows must contain 720 unique rows")
    manifest_audit_ids = {row["row_id"] for row in manifest_rows if row["split"] == config["audit_split"]}
    if {row["row_id"] for row in score_rows} != manifest_audit_ids:
        raise ValueError("audit score IDs do not exactly match the audit manifest")
    for row in score_rows:
        expected = gate_decision(float(row["raw"]), low=float(row["low"]), high=float(row["high"]))
        if row["decision"] != expected:
            raise ValueError(f"decision mismatch: {row['row_id']}")

    combined = metrics_from_score_rows(score_rows)
    for name, expected in summary["audit"]["combined"].items():
        _assert_close(float(combined[name]), float(expected), name=f"combined/{name}")
    for condition in sorted(EXPECTED_CONDITIONS):
        subset = [row for row in score_rows if row["condition"] == condition]
        metrics = metrics_from_score_rows(subset)
        for name, expected in summary["audit"]["by_condition"][condition].items():
            _assert_close(float(metrics[name]), float(expected), name=f"{condition}/{name}")

    max_error = float(config["max_confident_error"])
    failing_conditions = sorted(
        condition
        for condition, metrics in summary["audit"]["by_condition"].items()
        if metrics["confident_false_accept_rate"] > max_error
        or metrics["confident_false_reject_rate"] > max_error
        or metrics["decided_coverage"] < float(config["minimum_decided_coverage"])
    )
    return {
        "schema_version": "magicdata_sv_domain_validation_v1",
        "artifact_validation": "PASS",
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "reason": "MAGICDATA labels were already observed; this run is development evidence only",
        "counts": expected_counts,
        "speaker_counts": EXPECTED_SPLIT_SPEAKERS,
        "conditions": sorted(EXPECTED_CONDITIONS),
        "failing_audit_conditions": failing_conditions,
        "combined_audit": combined,
        "validated_artifact_hashes": {
            name: sha256_file(path) for name, path in expected_artifacts.items()
        },
    }
