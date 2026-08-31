#!/usr/bin/env python3
"""Select a metadata-free HI-MIA gate with speaker-disjoint inner CV only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.himia_metadata_free import (
    adaptive_snorm_scores,
    apply_metadata_free_gate,
    audio_quality_features,
    fit_metadata_free_gate,
)
from xh202615.himia_sv import conditioned_dual_threshold_metrics
from xh202615.himia_sv_full import extract_embeddings_sharded, load_embedding_shards, sha256_file
from xh202615.public_data_inventory import parse_himia_filename

SCHEMA_VERSION = "himia_metadata_free_cv_v1"
CANDIDATES = (
    ("raw_global", "raw", False),
    ("raw_quality", "raw", True),
    ("snorm_global", "snorm", False),
    ("snorm_quality", "snorm", True),
)


def _stable(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _select_audio(
    root: Path,
    *,
    speakers: tuple[str, ...],
    mics: tuple[str, ...],
    points: tuple[str, ...],
    enroll_count: int,
    tests_per_group: int,
    salt: str,
):
    enrollments = {}
    tests = []
    for speaker in speakers:
        parsed = []
        for path in (root / speaker).glob("*.wav"):
            meta = parse_himia_filename(path.name)
            if meta is not None:
                parsed.append((path, meta))
        enroll_candidates = [
            path for path, meta in parsed
            if meta["point"] == "7" and meta["mic"] == "01" and meta["speed"] == "N"
        ]
        enroll_candidates.sort(key=lambda path: (_stable(f"{salt}:enroll:{path.name}"), path.name))
        if len(enroll_candidates) < enroll_count:
            raise ValueError(f"not enough enrollment audio for {speaker}")
        enrollments[speaker] = tuple(enroll_candidates[:enroll_count])
        enroll_utterances = {
            parse_himia_filename(path.name)["utterance"] for path in enrollments[speaker]
        }
        for mic in mics:
            for point in points:
                candidates = [
                    path for path, meta in parsed
                    if meta["point"] == point
                    and meta["mic"] == mic
                    and meta["utterance"] not in enroll_utterances
                ]
                # Reuse the already-frozen robust-v2 test subset so this stage
                # needs only the extra multi-enrollment embeddings.
                candidates.sort(
                    key=lambda path: (_stable(f"himia_sv_pilot_v1:{path.name}"), path.name)
                )
                if len(candidates) < tests_per_group:
                    raise ValueError(f"not enough tests for {speaker}/{mic}/{point}")
                tests.extend(
                    {"speaker": speaker, "mic": mic, "point": point, "path": path}
                    for path in candidates[:tests_per_group]
                )
    return enrollments, tuple(tests)


def _folds(speakers: tuple[str, ...], *, count: int, salt: str) -> tuple[tuple[str, ...], ...]:
    ordered = sorted(speakers, key=lambda value: (_stable(f"{salt}:fold:{value}"), value))
    return tuple(tuple(ordered[index::count]) for index in range(count))


def _trial_arrays(
    subset: tuple[str, ...],
    tests: tuple[dict[str, object], ...],
    speaker_index: dict[str, int],
    test_embeddings: np.ndarray,
    test_to_all_centroids: np.ndarray,
    centroid_to_all_centroids: np.ndarray,
    cohort_speakers: tuple[str, ...],
    quality: tuple[dict[str, float], ...],
    *,
    top_k: int,
):
    subset_set = set(subset)
    cohort_columns = np.asarray([speaker_index[speaker] for speaker in cohort_speakers], dtype=np.int64)
    if len(cohort_columns) < top_k + 2:
        raise ValueError("cohort is too small for requested top-k")
    ordered_subset = tuple(sorted(subset))
    negative_owner = {
        speaker: ordered_subset[(index + 1) % len(ordered_subset)]
        for index, speaker in enumerate(ordered_subset)
    }
    raw, labels, feature_rows, owner_columns, test_rows, test_speakers = [], [], [], [], [], []
    for test_index, test in enumerate(tests):
        speaker = str(test["speaker"])
        if speaker not in subset_set:
            continue
        for label, owner in ((1, speaker), (0, negative_owner[speaker])):
            owner_col = speaker_index[owner]
            raw.append(float(test_to_all_centroids[test_index, owner_col]))
            labels.append(label)
            feature_rows.append(quality[test_index])
            owner_columns.append(owner_col)
            test_rows.append(test_index)
            test_speakers.append(speaker)
    raw_array = np.asarray(raw, dtype=np.float64)
    owner_columns_array = np.asarray(owner_columns, dtype=np.int64)
    test_rows_array = np.asarray(test_rows, dtype=np.int64)
    enroll_cohort = centroid_to_all_centroids[owner_columns_array][:, cohort_columns].copy()
    test_cohort = test_to_all_centroids[test_rows_array][:, cohort_columns].copy()
    cohort_position = {speaker: index for index, speaker in enumerate(cohort_speakers)}
    for row_index, (owner_col, test_speaker) in enumerate(zip(owner_columns, test_speakers, strict=True)):
        owner = speakers_by_index[owner_col]
        if owner in cohort_position:
            enroll_cohort[row_index, cohort_position[owner]] = -np.inf
        if test_speaker in cohort_position:
            test_cohort[row_index, cohort_position[test_speaker]] = -np.inf
    snorm = adaptive_snorm_scores(raw_array, enroll_cohort, test_cohort, top_k=top_k)
    return {
        "raw": raw_array,
        "snorm": snorm,
        "labels": np.asarray(labels, dtype=np.int64),
        "features": tuple(feature_rows),
    }


speakers_by_index: tuple[str, ...] = ()


def main(argv: list[str] | None = None) -> int:
    global speakers_by_index
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/himia_metadata_free_cv_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected metadata-free CV schema")
    audio_root = (REPO_ROOT / config["hi_mia_dev_audio"]).resolve(strict=True)
    source_shards = (REPO_ROOT / config["source_embedding_shards"]).resolve(strict=True)
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    speakers = tuple(sorted(path.name for path in audio_root.iterdir() if path.is_dir()))
    speakers_by_index = speakers
    speaker_index = {speaker: index for index, speaker in enumerate(speakers)}
    enrollments, tests = _select_audio(
        audio_root,
        speakers=speakers,
        mics=tuple(config["mics"]),
        points=tuple(config["points"]),
        enroll_count=int(config["enroll_per_speaker"]),
        tests_per_group=int(config["tests_per_speaker_mic_point"]),
        salt=config["selection_salt"],
    )
    embeddings = dict(load_embedding_shards(source_shards))
    enrollment_paths = tuple(path for paths in enrollments.values() for path in paths)
    missing = tuple(path for path in enrollment_paths if str(path.resolve()) not in embeddings)
    if missing:
        embeddings.update(
            extract_embeddings_sharded(
                missing,
                model_name=config["model_name"],
                shard_dir=output_dir / "extra_enrollment_shards",
                shard_size=512,
                workers=8,
                device=config["device"],
            )
        )
    centroids = []
    for speaker in speakers:
        matrix = np.stack([embeddings[str(path.resolve())] for path in enrollments[speaker]])
        centroid = matrix.mean(axis=0)
        centroids.append(centroid / np.linalg.norm(centroid))
    centroid_matrix = np.asarray(centroids, dtype=np.float32)
    test_matrix = np.stack([embeddings[str(Path(test["path"]).resolve())] for test in tests]).astype(np.float32)
    test_to_all = np.asarray(test_matrix @ centroid_matrix.T, dtype=np.float64)
    centroid_to_all = np.asarray(centroid_matrix @ centroid_matrix.T, dtype=np.float64)

    quality_path = output_dir / "quality_features.csv"
    cached_quality = {}
    if quality_path.is_file():
        with quality_path.open(newline="") as handle:
            cached_quality = {
                row["path"]: {key: float(value) for key, value in row.items() if key != "path"}
                for row in csv.DictReader(handle)
            }
    needed_quality = [str(Path(test["path"]).resolve()) for test in tests]
    missing_quality = [path for path in sorted(set(needed_quality)) if path not in cached_quality]
    if missing_quality:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for path, features in zip(missing_quality, executor.map(audio_quality_features, map(Path, missing_quality)), strict=True):
                cached_quality[path] = dict(features)
    quality = tuple(cached_quality[path] for path in needed_quality)
    temp_quality = quality_path.with_suffix(".tmp.csv")
    with temp_quality.open("w", newline="") as handle:
        fields = ["path", *quality[0]]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for path in sorted(set(needed_quality)):
            writer.writerow({"path": path, **cached_quality[path]})
    temp_quality.replace(quality_path)

    fold_speakers = _folds(speakers, count=int(config["folds"]), salt=config["selection_salt"])
    oof = {
        name: {"scores": [], "labels": [], "low": [], "high": [], "folds": []}
        for name, _, _ in CANDIDATES
    }
    for fold_index, validation_speakers in enumerate(fold_speakers):
        training_speakers = tuple(speaker for speaker in speakers if speaker not in set(validation_speakers))
        train = _trial_arrays(
            training_speakers, tests, speaker_index, test_matrix, test_to_all, centroid_to_all,
            training_speakers, quality, top_k=int(config["cohort_top_k"]),
        )
        validation = _trial_arrays(
            validation_speakers, tests, speaker_index, test_matrix, test_to_all, centroid_to_all,
            training_speakers, quality, top_k=int(config["cohort_top_k"]),
        )
        for name, score_type, quality_conditioned in CANDIDATES:
            model = fit_metadata_free_gate(
                train[score_type], train["labels"], train["features"],
                quality_conditioned=quality_conditioned,
                max_confident_error=float(config["max_confident_error"]),
                confidence=float(config["confidence"]),
            )
            low, high = apply_metadata_free_gate(model, validation["features"])
            metrics = dict(conditioned_dual_threshold_metrics(validation[score_type], validation["labels"], low, high))
            target = oof[name]
            target["scores"].extend(validation[score_type].tolist())
            target["labels"].extend(validation["labels"].tolist())
            target["low"].extend(low.tolist())
            target["high"].extend(high.tolist())
            target["folds"].append({"fold": fold_index, "speakers": list(validation_speakers), "metrics": metrics})
        print(f"fold {fold_index + 1}/{len(fold_speakers)} complete", flush=True)

    candidate_summary = {}
    for name, score_type, quality_conditioned in CANDIDATES:
        values = oof[name]
        metrics = dict(conditioned_dual_threshold_metrics(values["scores"], values["labels"], values["low"], values["high"]))
        eligible = (
            metrics["confident_false_accept_rate"] <= float(config["max_confident_error"])
            and metrics["confident_false_reject_rate"] <= float(config["max_confident_error"])
            and metrics["decided_coverage"] >= float(config["minimum_decided_coverage"])
        )
        candidate_summary[name] = {
            "score_type": score_type,
            "quality_conditioned": quality_conditioned,
            "eligible": eligible,
            "oof_metrics": metrics,
            "folds": values["folds"],
        }
    eligible = [name for name, value in candidate_summary.items() if value["eligible"]]
    if eligible:
        selected_name = max(eligible, key=lambda name: candidate_summary[name]["oof_metrics"]["decided_coverage"])
        selection_status = "SELECTED_WITHIN_PREREGISTERED_GATES"
    else:
        selected_name = min(
            candidate_summary,
            key=lambda name: (
                max(
                    candidate_summary[name]["oof_metrics"]["confident_false_accept_rate"],
                    candidate_summary[name]["oof_metrics"]["confident_false_reject_rate"],
                ),
                -candidate_summary[name]["oof_metrics"]["decided_coverage"],
            ),
        )
        selection_status = "EXPLORATORY_FALLBACK_NO_CANDIDATE_MET_ALL_GATES"
    selected = candidate_summary[selected_name]
    all_rows = _trial_arrays(
        speakers, tests, speaker_index, test_matrix, test_to_all, centroid_to_all,
        speakers, quality, top_k=int(config["cohort_top_k"]),
    )
    final_gate = dict(
        fit_metadata_free_gate(
            all_rows[selected["score_type"]], all_rows["labels"], all_rows["features"],
            quality_conditioned=bool(selected["quality_conditioned"]),
            max_confident_error=float(config["max_confident_error"]),
            confidence=float(config["confidence"]),
        )
    )
    final_gate.update(
        {
            "schema_version": "himia_metadata_free_gate_v1",
            "score_type": selected["score_type"],
            "cohort_top_k": int(config["cohort_top_k"]),
            "encoder": "wespeaker_chinese_resnet34_frozen",
            "uses_mic_or_distance_metadata": False,
        }
    )
    gate_path = output_dir / "locked_gate.json"
    gate_path.write_text(json.dumps(final_gate, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    cohort_path = output_dir / "cohort_centroids.npz"
    np.savez_compressed(cohort_path, speaker_ids=np.asarray(speakers), centroids=centroid_matrix)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": selection_status,
        "policy": {
            "himia_test_used": False,
            "datasetA_used": False,
            "speaker_disjoint_inner_cv": True,
            "runtime_mic_or_distance_required": False,
            "external_holdout_used": False,
        },
        "counts": {
            "speakers": len(speakers),
            "test_audio": len(tests),
            "enrollment_audio": len(enrollment_paths),
            "folds": len(fold_speakers),
        },
        "candidates": candidate_summary,
        "selected_candidate": selected_name,
        "artifacts": {
            "locked_gate.json": {"sha256": sha256_file(gate_path)},
            "cohort_centroids.npz": {"sha256": sha256_file(cohort_path)},
            "quality_features.csv": {"sha256": sha256_file(quality_path)},
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), "status": selection_status, "selected": selected_name, "metrics": selected["oof_metrics"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
