#!/usr/bin/env python3
"""Independently validate the PHASE A-I data-only SV development artifacts.

This validator deliberately never traverses either AliMeeting path.  It checks
the producer's hashes, the available-data manifests, speaker-disjoint folds and
the frozen existing-population OOF baseline.  Missing AISHELL-5 remains a hard
block rather than being converted into a synthetic PASS.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xh202615.sv_grouped_development import dual_metrics
from xh202615.sv_new_dev import (
    validate_conflict_aware_oof,
    validate_registry_fold_isolation,
)


OUT = ROOT / "output/sv_new_dev_v1"
DATA = ROOT / "data/manifests/sv_new_dev_v1"
REPORT = OUT / "audit/independent_validation.json"
EXPECTED_CW_ROOT = Path("data/raw_public/hi_mia_cw/16k_wav_file")
EXPECTED_AISHELL_ROOT = Path("data/fresh_holdout_raw/aishell_5/Dev")
BLOCKED_TOKENS = ("alimeeting", "dataseta")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def close(a: object, b: object, tolerance: float = 1e-12) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[key], b[key], tolerance) for key in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=tolerance)
    return a == b


def main() -> int:
    checks: dict[str, dict[str, object]] = {}

    def record(name: str, passed: bool, **details: object) -> None:
        checks[name] = {"pass": bool(passed), **details}

    summary = load_json(OUT / "summary.json")
    bad_hashes = []
    for relative, expected in summary["artifacts"].items():
        path = ROOT / relative
        if not path.is_file():
            bad_hashes.append({"path": relative, "reason": "missing"})
            continue
        actual = sha256(path)
        if actual != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            bad_hashes.append({"path": relative, "reason": "hash_or_size_mismatch"})
    record("producer_artifact_hashes", not bad_hashes, failures=bad_hashes)

    expected_false = {
        "resolver_trained", "embedding_modified", "speaker_encoder_modified",
        "main_inference_modified", "datasetA_used", "alimeeting_performance_accessed",
        "secondary_resolver_unlock_allowed",
    }
    policy = summary["policy"]
    record(
        "no_training_or_unlock_policy",
        expected_false.issubset(policy) and all(policy[key] is False for key in expected_false),
        policy=policy,
    )

    freeze = load_json(OUT / "provenance/official_system_freeze_reference.json")
    freeze_mismatches = []
    for relative, expected in freeze["reference_artifacts_only_not_claimed_as_complete_deployment_bundle"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            freeze_mismatches.append(relative)
    record(
        "official_system_freeze_references",
        freeze.get("declared_current_overall") == 0.81
        and freeze.get("mutation_allowed") is False
        and not freeze_mismatches,
        deployment_identity=freeze.get("deployment_artifact_identity"),
        mismatches=freeze_mismatches,
    )

    cw_rows = load_csv(OUT / "manifests/hi_mia_cw_manifest.csv")
    sample_ids = [row["sample_id"] for row in cw_rows]
    speaker_ids = {row["speaker_id"] for row in cw_rows}
    audio_hashes = []
    path_errors = []
    format_errors = []
    for row in cw_rows:
        relative = Path(row["path"])
        lowered = relative.as_posix().lower()
        if EXPECTED_CW_ROOT not in relative.parents or any(token in lowered for token in BLOCKED_TOKENS):
            path_errors.append(row["path"])
            continue
        path = ROOT / relative
        if not path.is_file():
            path_errors.append(row["path"])
            continue
        actual_hash = sha256(path)
        audio_hashes.append(actual_hash)
        if actual_hash != row["audio_sha256"]:
            format_errors.append({"path": row["path"], "reason": "audio_hash_mismatch"})
        if row["dataset"] != "hi_mia_cw" or row["sample_rate"] != "16000":
            format_errors.append({"path": row["path"], "reason": "dataset_or_rate"})
    record(
        "hi_mia_cw_manifest_and_audio",
        len(cw_rows) == 16343
        and len(set(sample_ids)) == 16343
        and len(speaker_ids) == 35
        and len(audio_hashes) == 16343
        and len(set(audio_hashes)) == 16343
        and not path_errors
        and not format_errors,
        rows=len(cw_rows), speakers=len(speaker_ids), unique_audio_hashes=len(set(audio_hashes)),
        path_errors=path_errors[:10], format_errors=format_errors[:10],
    )

    mirrored_cw = DATA / "hi_mia_cw_manifest.csv"
    record(
        "manifest_mirror_identity",
        sha256(mirrored_cw) == sha256(OUT / "manifests/hi_mia_cw_manifest.csv"),
    )

    aishell_rows = load_csv(OUT / "manifests/aishell5_dev_manifest.csv")
    aishell_inventory = load_json(OUT / "manifests/aishell5_dev_inventory.json")
    aishell_failures = []
    aishell_paths: dict[str, str] = {}
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for index, row in enumerate(aishell_rows):
        relative = Path(row["path"])
        annotation = Path(row["annotation_path"])
        lowered = f"{relative.as_posix()} {annotation.as_posix()}".lower()
        if (
            EXPECTED_AISHELL_ROOT not in relative.parents
            or EXPECTED_AISHELL_ROOT not in annotation.parents
            or any(token in lowered for token in BLOCKED_TOKENS)
        ):
            aishell_failures.append({"row": index, "reason": "path_boundary"})
            continue
        path = ROOT / relative
        annotation_path = ROOT / annotation
        if not path.is_file() or not annotation_path.is_file():
            aishell_failures.append({"row": index, "reason": "source_missing"})
            continue
        start = float(row["segment_start"])
        end = float(row["segment_end"])
        if (
            row["dataset"] != "aishell5_dev"
            or row["sample_rate"] != "16000"
            or end <= start
            or not math.isclose(end - start, float(row["duration"]), abs_tol=1e-9)
            or row["distance"] not in {"near_field", "far_field"}
            or row["acoustic_domain"] != row["distance"]
        ):
            aishell_failures.append({"row": index, "reason": "segment_fields"})
        aishell_paths[row["path"]] = row["audio_sha256"]
        groups[row["view_group_id"]].append(row)
    audio_hash_failures = []
    for relative, expected in aishell_paths.items():
        if sha256(ROOT / relative) != expected:
            audio_hash_failures.append(relative)
    group_failures = []
    for group_id, values in groups.items():
        signatures = {
            (row["speaker_id"], row["session_id"], row["utterance_id"],
             row["segment_start"], row["segment_end"], row["text"])
            for row in values
        }
        recordings = [row["recording_id"] for row in values]
        far_count = sum(row["acoustic_domain"] == "far_field" for row in values)
        if len(signatures) != 1 or len(recordings) != len(set(recordings)) or far_count not in {0, 4, 6}:
            group_failures.append(group_id)
    aishell_ids = [row["sample_id"] for row in aishell_rows]
    aishell_speakers = {row["speaker_id"] for row in aishell_rows}
    record(
        "aishell5_segment_manifest_and_sources",
        len(aishell_rows) == 23616
        and len(set(aishell_ids)) == len(aishell_rows)
        and len(aishell_speakers) == 6
        and len(aishell_paths) == 120
        and not aishell_failures and not audio_hash_failures and not group_failures
        and str(aishell_inventory.get("status", "")).startswith("INVENTORY_COMPLETE")
        and aishell_inventory.get("session_count") == 18
        and aishell_inventory.get("unique_far_field_annotated_segments") == 4155
        and aishell_inventory.get("issues") == [],
        rows=len(aishell_rows), speakers=len(aishell_speakers), recordings=len(aishell_paths),
        view_groups=len(groups), manifest_failures=aishell_failures[:10],
        audio_hash_failures=audio_hash_failures[:10], group_failures=group_failures[:10],
        documented_annotation_variances=aishell_inventory.get("far_field_annotation_variances"),
    )

    registry = load_csv(OUT / "manifests/speaker_registry.csv")
    assignments = load_csv(OUT / "folds/fold_assignments.csv")
    counts = Counter(row["dataset"] for row in registry)
    isolation = validate_registry_fold_isolation(registry, assignments)
    by_dataset_fold: dict[str, Counter[int]] = defaultdict(Counter)
    for row in assignments:
        by_dataset_fold[row["dataset"]][int(row["fold"])] += 1
    balanced = all(max(values.values()) - min(values.values()) <= 1 for values in by_dataset_fold.values())
    record(
        "speaker_registry_and_provisional_folds",
        len(registry) == 97
        and counts == Counter({
            "himia": 42, "magicdata": 14, "hi_mia_cw": 35, "aishell5_dev": 6
        })
        and isolation["pass"] and balanced,
        dataset_speaker_counts=dict(counts), isolation=isolation,
        by_dataset_fold={key: dict(value) for key, value in by_dataset_fold.items()},
    )

    fold_validation = load_json(OUT / "folds/fold_validation.json")
    record(
        "provisional_folds_not_promoted",
        fold_validation.get("official_candidate_use_allowed") is False
        and fold_validation.get("four_dataset_completeness") == "PASS"
        and fold_validation.get("human_identity_isolation") == "UNRESOLVED_HIMIA_CW_MAPPING",
    )

    oof_units = load_csv(OUT / "folds/conflict_aware_oof_units.csv")
    oof_membership = load_csv(OUT / "folds/conflict_aware_oof_membership.csv")
    recomputed_oof = validate_conflict_aware_oof(
        registry,
        oof_units,
        oof_membership,
        conflict_pairs=[("himia", "hi_mia_cw")],
    )
    stored_oof = load_json(OUT / "folds/conflict_aware_oof_validation.json")
    record(
        "conflict_aware_oof_protocol",
        recomputed_oof["pass"]
        and recomputed_oof["unit_count"] == 18
        and stored_oof.get("status") == "READY_FOR_FEATURE_EXTRACTION"
        and stored_oof.get("human_identity_overlap_claimed_resolved") is False
        and stored_oof.get("candidate_training_executed") is False,
        recomputed=recomputed_oof,
    )

    score_rows = load_csv(OUT / "features/score_space_features.csv")
    finite_fields = (
        "speech_duration", "snr_proxy_db", "sample_weight", "centroid_similarity",
        "mean_similarity", "max_similarity", "min_similarity", "median_similarity",
        "top2_mean", "top3_mean", "similarity_std", "similarity_range",
        "pairwise_enroll_mean", "pairwise_enroll_min", "pairwise_enroll_std",
    )
    nonfinite = []
    for index, row in enumerate(score_rows):
        if row["label"] not in {"target", "nontarget"} or row["label_value"] not in {"0", "1"}:
            nonfinite.append({"row": index, "reason": "label"})
        elif not all(math.isfinite(float(row[field])) for field in finite_fields):
            nonfinite.append({"row": index, "reason": "nonfinite"})
    record(
        "descriptive_score_feature_table",
        len(score_rows) == 4258 and not nonfinite,
        rows=len(score_rows), failures=nonfinite[:10],
    )

    source_config = load_json(ROOT / "configs/sv_expanded_public_dev_v1.json")
    source_summary = load_json(ROOT / source_config["output_dir"] / "summary.json")
    selected = source_summary["selected_candidate"]
    source_oof = [
        row for row in load_csv(ROOT / source_config["output_dir"] / "oof_scores.csv")
        if row["candidate"] == selected
    ]
    for row in source_oof:
        for field in ("score", "low_threshold", "high_threshold"):
            row[field] = float(row[field])
        row["label_value"] = int(row["label_value"])
    recomputed = dual_metrics(source_oof)
    baseline = load_json(OUT / "baseline_oof/summary.json")
    record(
        "frozen_existing_population_oof_recomputed",
        selected == baseline.get("candidate")
        and close(recomputed, baseline.get("combined"))
        and baseline.get("threshold_recalibrated") is False
        and baseline.get("promotion_evidence") is False,
        candidate=selected, recomputed=recomputed,
    )

    protocol_dir = OUT / "protocol"
    protocol_freeze = load_json(protocol_dir / "protocol_freeze.json")
    protocol_validation = load_json(protocol_dir / "protocol_validation.json")
    protocol_hash_failures = []
    for relative, expected in protocol_freeze.get("protocol_manifests", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            protocol_hash_failures.append(relative)
    himia_protocol = load_csv(DATA / "himia_cw_protocol.csv")
    aishell_protocol = load_csv(DATA / "aishell5_dev_protocol.csv")
    session_leakage = []
    for speaker in sorted({row["speaker_id"] for row in aishell_protocol}):
        rows = [row for row in aishell_protocol if row["speaker_id"] == speaker]
        enrollment_sessions = {row["session_id"] for row in rows if row["role"] == "enrollment"}
        test_sessions = {row["session_id"] for row in rows if row["role"] == "test"}
        if enrollment_sessions & test_sessions:
            session_leakage.append(speaker)
    record(
        "new_media_protocol_freeze",
        protocol_freeze.get("status") == "FROZEN"
        and protocol_freeze.get("selection_uses_performance") is False
        and protocol_validation.get("pass") is True
        and len(himia_protocol) == 1050 and len(aishell_protocol) == 968
        and not protocol_hash_failures and not session_leakage,
        himia_rows=len(himia_protocol), aishell_rows=len(aishell_protocol),
        hash_failures=protocol_hash_failures, session_leakage=session_leakage,
    )

    feature_dir = OUT / "features/new_frozen_embeddings_v1"
    feature_summary = load_json(feature_dir / "summary.json")
    shard_failures = []
    feature_ids = []
    for name, expected in feature_summary.get("shards", {}).items():
        path = feature_dir / "shards" / name
        if not path.is_file() or sha256(path) != expected["sha256"]:
            shard_failures.append({"shard": name, "reason": "hash"})
            continue
        payload = np.load(path, allow_pickle=False)
        matrix = payload["embeddings"].astype(np.float64)
        ids = payload["sample_ids"].astype(str).tolist()
        feature_ids.extend(ids)
        if (
            matrix.shape != (len(ids), 256)
            or not np.all(np.isfinite(matrix))
            or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)
        ):
            shard_failures.append({"shard": name, "reason": "matrix"})
    protocol_ids = {
        row["protocol_sample_id"] for row in himia_protocol + aishell_protocol
    }
    record(
        "new_frozen_embedding_shards",
        feature_summary.get("status") == "FROZEN_FEATURE_EXTRACTION_COMPLETE"
        and feature_summary.get("sample_count") == 2018
        and feature_summary.get("speaker_count") == 41
        and len(feature_summary.get("shards", {})) == 8
        and len(feature_ids) == len(set(feature_ids)) == 2018
        and set(feature_ids) == protocol_ids and not shard_failures
        and feature_summary.get("candidate_trained") is False
        and feature_summary.get("alimeeting_accessed") is False,
        shard_failures=shard_failures, samples=len(feature_ids),
    )

    new_score_summary = load_json(OUT / "baseline_new_score_space_v1/summary.json")
    score_guard = new_score_summary.get("interpretation_guard", {})
    channel05 = new_score_summary.get("raw_score_metrics", {}).get(
        "dataset=aishell5_dev|channel=05", {}
    )
    channel06 = new_score_summary.get("raw_score_metrics", {}).get(
        "dataset=aishell5_dev|channel=06", {}
    )
    record(
        "new_raw_score_space_audit_no_fit",
        new_score_summary.get("status")
        == "RAW_SCORE_SPACE_AUDIT_COMPLETE_NO_FIT_NO_THRESHOLD_TUNING"
        and new_score_summary.get("raw_trial_count") == 34776
        and score_guard.get("candidate_selected") is False
        and score_guard.get("threshold_tuned") is False
        and score_guard.get("resolver_trained") is False
        and score_guard.get("alimeeting_accessed") is False
        and float(channel05.get("roc_auc", 1.0)) < 0.5
        and float(channel06.get("roc_auc", 1.0)) < 0.5,
        raw_trials=new_score_summary.get("raw_trial_count"),
        aishell_channel05_auc=channel05.get("roc_auc"),
        aishell_channel06_auc=channel06.get("roc_auc"),
    )

    far_protocol_freeze = load_json(
        OUT / "protocol/aishell5_far_enrollment_ablation_freeze.json"
    )
    far_protocol_path = DATA / "aishell5_far_enrollment_ablation.csv"
    far_feature_dir = OUT / "features/aishell_far_enrollment_ablation_v1"
    far_feature_summary = load_json(far_feature_dir / "summary.json")
    far_payload = np.load(far_feature_dir / "embeddings.npz", allow_pickle=False)
    far_matrix = far_payload["embeddings"].astype(np.float64)
    record(
        "aishell_far_enrollment_ablation_freeze_and_features",
        far_protocol_freeze.get("status") == "FROZEN_FOR_DESCRIPTIVE_ABLATION"
        and far_protocol_freeze.get("derived_manifest_sha256") == sha256(far_protocol_path)
        and far_protocol_freeze.get("row_count") == 276
        and far_protocol_freeze.get("mapped_near_group_count") == 69
        and far_protocol_freeze.get("unmapped_near_group_count") == 3
        and far_protocol_freeze.get("selection_uses_scores") is False
        and far_feature_summary.get("status")
        == "FROZEN_ABLATION_FEATURE_EXTRACTION_COMPLETE"
        and far_feature_summary.get("embedding_sha256")
        == sha256(far_feature_dir / "embeddings.npz")
        and far_matrix.shape == (276, 256)
        and np.all(np.isfinite(far_matrix))
        and np.allclose(np.linalg.norm(far_matrix, axis=1), 1.0, atol=1e-5)
        and far_feature_summary.get("candidate_trained") is False
        and far_feature_summary.get("alimeeting_accessed") is False,
        matrix_shape=list(far_matrix.shape),
    )

    domain_ablation = load_json(OUT / "aishell_enrollment_domain_ablation_v1/summary.json")
    ablation_guard = domain_ablation.get("interpretation_guard", {})
    variants = domain_ablation.get("score_metrics", {})
    record(
        "aishell_enrollment_domain_ablation_no_fit",
        domain_ablation.get("status")
        == "DESCRIPTIVE_ABLATION_COMPLETE_NO_FIT_NO_THRESHOLD_TUNING"
        and set(variants) == {
            "near_session_balanced", "far_mic01_04_session_balanced",
            "near_far_equal_fusion",
        }
        and ablation_guard.get("candidate_selected") is False
        and ablation_guard.get("threshold_tuned") is False
        and ablation_guard.get("resolver_trained") is False
        and ablation_guard.get("alimeeting_accessed") is False,
        variants=sorted(variants),
    )

    boundary = load_json(OUT / "audit/holdout_boundary.json")
    blocked_paths = boundary.get("blocked_paths", [])
    record(
        "alimeeting_access_boundary",
        set(blocked_paths) == {
            "data/fresh_holdout_raw/alimeeting_v1", "data/raw_public/alimeeting_v1"
        }
        and boundary.get("paths_touched_by_this_builder") == []
        and boundary.get("performance_files_opened_by_this_builder") == []
        and str(boundary.get("future_access", "")).startswith("DENIED_"),
        blocked_paths=blocked_paths, future_access=boundary.get("future_access"),
        untouched_certification=boundary.get("historical_evidence_without_metric_access", {}).get("conclusion"),
    )

    passed = all(value["pass"] for value in checks.values())
    result = {
        "schema_version": "sv_new_dev_independent_validation_v1",
        "validation_status": "PASS_FROZEN_FEATURE_AND_SCORE_AUDIT" if passed else "FAIL",
        "four_dataset_status": "READY_CONFLICT_AWARE_OOF_PROTOCOL",
        "candidate_training_allowed": False,
        "frozen_feature_extraction_allowed": passed,
        "frozen_feature_extraction_complete": passed,
        "raw_score_space_audit_complete": passed,
        "secondary_resolver_unlock_allowed": False,
        "alimeeting_performance_accessed": False,
        "alimeeting_eligible_as_truly_untouched_external_check": False,
        "reason": "prior project/session locked-evaluation evidence creates an integrity conflict",
        "checks": checks,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(REPORT)
    print(json.dumps({
        "validation_status": result["validation_status"],
        "four_dataset_status": result["four_dataset_status"],
        "checks": {key: value["pass"] for key, value in checks.items()},
    }, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
