#!/usr/bin/env python3
"""Build and evaluate an expanded HI-MIA + MAGICDATA development pool."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv_full import load_embedding_shards, shard_inventory
from xh202615.public_data_inventory import parse_himia_filename
from xh202615.sv_cross_domain import energy_vad_features
from xh202615.sv_grouped_development import (
    dual_metrics,
    fit_threshold_policy,
    source_group_error_metrics,
    speaker_fold_map,
    thresholds_for_row,
)
from xh202615.sv_score_normalization import normalized_centroid


SCHEMA_VERSION = "sv_expanded_public_dev_v1"


def _stable(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_embeddings(paths: list[str]) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for value in paths:
        values.update(load_embedding_shards(REPO_ROOT / value))
    return values


def _audio_snr(path: Path) -> tuple[float, float]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if int(rate) != 16000 or audio.shape[1] != 1:
        raise ValueError(f"expected mono 16 kHz development audio: {path}")
    features = energy_vad_features(audio[:, 0])
    return float(features["speech_duration"]), float(features["snr_proxy_db"])


def _himia_pool(config: dict[str, object]) -> tuple[list[dict[str, object]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    hcfg = config["himia"]
    root = (REPO_ROOT / hcfg["audio_root"]).resolve(strict=True)
    embeddings = _load_embeddings(hcfg["embedding_shards"])
    speakers = sorted(path.name for path in root.iterdir() if path.is_dir())
    matrices: dict[str, np.ndarray] = {}
    centroids: dict[str, np.ndarray] = {}
    source_views: list[dict[str, object]] = []
    for speaker in speakers:
        parsed = []
        for path in sorted((root / speaker).glob("*.wav")):
            meta = parse_himia_filename(path.name)
            if meta is not None:
                parsed.append((path.resolve(), meta))
        enroll = [
            path for path, meta in parsed
            if meta["point"] == "7" and meta["mic"] == "01" and meta["speed"] == "N"
        ]
        enroll.sort(key=lambda path: (
            _stable(f"{hcfg['selection_salt']}:enroll:{path.name}"), path.name
        ))
        enroll = enroll[: int(hcfg["enrollment_count"])]
        if len(enroll) != int(hcfg["enrollment_count"]):
            raise ValueError(f"HI-MIA enrollment shortage: {speaker}")
        missing = [path for path in enroll if str(path) not in embeddings]
        if missing:
            raise ValueError(f"new embedding extraction would be required: {missing[0]}")
        matrix = np.stack([embeddings[str(path)] for path in enroll])
        key = f"himia:{speaker}"
        matrices[key] = matrix
        centroids[key] = normalized_centroid(matrix)
        enrollment_utterances = {parse_himia_filename(path.name)["utterance"] for path in enroll}
        for point in hcfg["points"]:
            for mic in hcfg["mics"]:
                available = [
                    (path, meta) for path, meta in parsed
                    if meta["point"] == point
                    and meta["mic"] == mic
                    and meta["utterance"] not in enrollment_utterances
                    and str(path) in embeddings
                ]
                available.sort(key=lambda value: (
                    _stable(f"{SCHEMA_VERSION}:himia:{speaker}:{point}:{mic}:{value[0].name}"),
                    value[0].name,
                ))
                selected = available[: int(hcfg["source_groups_per_speaker_point"])]
                if len(selected) != int(hcfg["source_groups_per_speaker_point"]):
                    raise ValueError(f"HI-MIA source shortage: {speaker}/{point}/mic{mic}")
                for path, meta in selected:
                    source_group = (
                        f"himia:{speaker}:p{point}:mic{mic}:"
                        f"{meta['speed']}{meta['utterance']}"
                    )
                    duration, snr = _audio_snr(path)
                    source_views.append({
                        "dataset": "himia_dev",
                        "source_group_id": source_group,
                        "view_id": source_group,
                        "test_speaker_id": key,
                        "condition": f"himia_mic{mic}_point{point}",
                        "device": f"mic{mic}",
                        "distance_point": point,
                        "path": str(path.relative_to(REPO_ROOT)),
                        "speech_duration": duration,
                        "snr_proxy_db": snr,
                    })
    return source_views, matrices, centroids


def _magicdata_pool(config: dict[str, object]) -> tuple[list[dict[str, object]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    mcfg = config["magicdata"]
    embeddings = _load_embeddings(mcfg["embedding_shards"])
    enrollment: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in _rows(REPO_ROOT / mcfg["enrollment_manifest"]):
        if (
            row["scheme"] == "diverse5"
            and row["experiment_split"] == mcfg["selection_split"]
        ):
            enrollment[row["speaker_id"]].append(row)
    matrices = {}
    centroids = {}
    for speaker, values in enrollment.items():
        ordered = sorted(values, key=lambda row: int(row["rank"]))
        if len(ordered) != 5:
            raise ValueError(f"MAGICDATA diverse5 count changed: {speaker}")
        matrix = np.stack([
            embeddings[str((REPO_ROOT / row["path"]).resolve(strict=True))]
            for row in ordered
        ])
        key = f"magicdata:{speaker}"
        matrices[key] = matrix
        centroids[key] = normalized_centroid(matrix)
    source_views = []
    with (REPO_ROOT / mcfg["features"]).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != mcfg["selection_split"] or row["label"] != "target":
                continue
            path = (REPO_ROOT / row["conditioned_test_path"]).resolve(strict=True)
            if str(path) not in embeddings:
                raise ValueError(f"new embedding extraction would be required: {path}")
            source_group = f"magicdata:{row['test_speaker_id']}:{row['test_utterance_id']}"
            source_views.append({
                "dataset": "magicdata_public_train",
                "source_group_id": source_group,
                "view_id": f"{source_group}:{row['condition']}",
                "test_speaker_id": f"magicdata:{row['test_speaker_id']}",
                "condition": row["condition"],
                "device": "magicdata_original_or_augmented",
                "distance_point": "unknown",
                "path": row["conditioned_test_path"],
                "speech_duration": float(row["speech_duration"]),
                "snr_proxy_db": float(row["snr_proxy_db"]),
            })
    return source_views, matrices, centroids


def _trial_pool(
    views: list[dict[str, object]],
    matrices: dict[str, np.ndarray],
    centroids: dict[str, np.ndarray],
    embeddings: dict[str, np.ndarray],
    *,
    hard_negative_count: int,
) -> list[dict[str, object]]:
    by_dataset = defaultdict(list)
    for speaker in centroids:
        by_dataset[speaker.split(":", 1)[0]].append(speaker)
    by_source: dict[str, list[dict[str, object]]] = defaultdict(list)
    for view in views:
        by_source[str(view["source_group_id"])].append(view)
    trials = []
    for source_group, source_views in sorted(by_source.items()):
        test_speaker = str(source_views[0]["test_speaker_id"])
        dataset = test_speaker.split(":", 1)[0]
        candidates = sorted(by_dataset[dataset])
        clean_views = [row for row in source_views if row["condition"] == "clean"]
        ranking_views = clean_views or source_views
        ranking_embeddings = [
            embeddings[str((REPO_ROOT / str(row["path"])).resolve(strict=True))]
            for row in ranking_views
        ]
        impostor_ranking = []
        for owner in candidates:
            if owner == test_speaker:
                continue
            score = float(np.mean([np.dot(centroids[owner], vector) for vector in ranking_embeddings]))
            impostor_ranking.append((score, owner))
        hard_owners = [owner for _, owner in sorted(impostor_ranking, reverse=True)[:hard_negative_count]]
        owners = [test_speaker, *hard_owners]
        for view in source_views:
            vector = embeddings[str((REPO_ROOT / str(view["path"])).resolve(strict=True))]
            for owner in owners:
                individual = matrices[owner] @ vector
                centroid = float(np.dot(centroids[owner], vector))
                median = float(np.median(individual))
                trials.append({
                    **view,
                    "owner_speaker_id": owner,
                    "label": "target" if owner == test_speaker else "nontarget",
                    "label_value": 1 if owner == test_speaker else 0,
                    "hard_negative_rank": 0 if owner == test_speaker else hard_owners.index(owner) + 1,
                    "centroid_raw": centroid,
                    "individual_median": median,
                    "centroid_median_fusion": 0.5 * (centroid + median),
                })
    return trials


def _metric_summary(
    rows: list[dict[str, object]], conditions: tuple[str, ...], *, error_max: float, coverage_min: float
) -> dict[str, object]:
    by_condition = {
        condition: dual_metrics([row for row in rows if row["condition"] == condition])
        for condition in conditions
    }
    return {
        "combined": dual_metrics(rows),
        "by_condition": by_condition,
        "by_dataset": {
            dataset: dual_metrics([row for row in rows if row["dataset"] == dataset])
            for dataset in sorted({str(row["dataset"]) for row in rows})
        },
        "source_group_metrics": source_group_error_metrics(rows),
        "all_condition_gates_pass": all(
            value["confident_false_accept_rate"] <= error_max
            and value["confident_false_reject_rate"] <= error_max
            and value["decided_coverage"] >= coverage_min
            for value in by_condition.values()
        ),
    }


def _selection_key(result: dict[str, object], coverage_min: float) -> tuple[object, ...]:
    values = list(result["by_condition"].values())
    worst_error = max(max(v["confident_false_accept_rate"], v["confident_false_reject_rate"]) for v in values)
    deficit = sum(max(0.0, coverage_min - v["decided_coverage"]) for v in values)
    return (
        bool(result["all_condition_gates_pass"]), -worst_error, -deficit,
        min(v["decided_coverage"] for v in values), result["combined"]["decided_coverage"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=REPO_ROOT / "configs/sv_expanded_public_dev_v1.json",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected expanded development schema")
    expected_policy = {
        "development_only": True,
        "himia_dev_only": True,
        "magicdata_public_train_only": True,
        "hard_negative_selection_development_only": True,
        "public_test_read_allowed": False,
        "alimeeting_read_allowed": False,
        "datasetA_used": False,
        "speaker_encoder_frozen": True,
        "new_embedding_extraction_allowed": False,
        "main_inference_modified": False,
        "secondary_resolver_unlock_allowed": False,
    }
    if config.get("policy") != expected_policy:
        raise ValueError("expanded development policy changed")

    himia_views, himia_matrices, himia_centroids = _himia_pool(config)
    magic_views, magic_matrices, magic_centroids = _magicdata_pool(config)
    embeddings = {}
    embeddings.update(_load_embeddings(config["himia"]["embedding_shards"]))
    embeddings.update(_load_embeddings(config["magicdata"]["embedding_shards"]))
    matrices = {**himia_matrices, **magic_matrices}
    centroids = {**himia_centroids, **magic_centroids}
    views = himia_views + magic_views
    if any("alimeeting" in str(value).lower() or "dataset/dataseta" in str(value).lower() for row in views for value in row.values()):
        raise ValueError("forbidden data reached expanded development")
    trials = _trial_pool(
        views, matrices, centroids, embeddings,
        hard_negative_count=int(config["hard_negatives_per_source"]),
    )
    manifest_fields = (
        "dataset", "source_group_id", "view_id", "owner_speaker_id", "test_speaker_id",
        "label", "condition", "device", "distance_point", "path", "speech_duration",
        "snr_proxy_db", "hard_negative_rank",
    )
    manifest_rows = [{field: row[field] for field in manifest_fields} for row in trials]
    manifest_path = REPO_ROOT / config["manifest_path"]
    _write_csv(manifest_path, manifest_rows)

    fold_map = {}
    for dataset in ("himia", "magicdata"):
        speakers = sorted(speaker for speaker in centroids if speaker.startswith(f"{dataset}:"))
        mapping = speaker_fold_map(
            speakers, fold_count=int(config["fold_count"]),
            salt=f"{config['fold_salt']}:{dataset}",
        )
        fold_map.update(mapping)
    conditions = tuple(sorted({str(row["condition"]) for row in trials}))
    results = {}
    oof_artifact_rows = []
    for score_name in config["score_candidates"]:
        for policy in config["threshold_policies"]:
            candidate = f"{score_name}+{policy}"
            oof = []
            fold_counts = []
            for fold in range(int(config["fold_count"])):
                held = {speaker for speaker, value in fold_map.items() if value == fold}
                fit_rows = [
                    row for row in trials
                    if row["owner_speaker_id"] not in held and row["test_speaker_id"] not in held
                ]
                validation_rows = [
                    row for row in trials
                    if row["owner_speaker_id"] in held and row["test_speaker_id"] in held
                ]
                model = fit_threshold_policy(
                    fit_rows, score_field=score_name, policy=policy,
                    max_confident_error=float(config["max_confident_error"]),
                    confidence=float(config["confidence"]),
                )
                for row in validation_rows:
                    low, high = thresholds_for_row(model, row)
                    score = float(row[score_name])
                    scored = {
                        **row,
                        "candidate": candidate,
                        "fold": fold,
                        "score": score,
                        "low_threshold": low,
                        "high_threshold": high,
                        "decision": "accept" if score >= high else "reject" if score <= low else "route",
                    }
                    oof.append(scored)
                fold_counts.append({
                    "fold": fold, "fit_rows": len(fit_rows), "validation_rows": len(validation_rows),
                    "held_speakers": sorted(held),
                })
            summary = _metric_summary(
                oof, conditions,
                error_max=float(config["max_confident_error"]),
                coverage_min=float(config["minimum_decided_coverage"]),
            )
            summary["score_name"] = score_name
            summary["threshold_policy"] = policy
            summary["fold_counts"] = fold_counts
            summary["oof_rows"] = len(oof)
            summary["dropped_cross_fold_rows"] = len(trials) - len(oof)
            results[candidate] = summary
            oof_artifact_rows.extend({
                key: row[key] for key in (
                    "dataset", "source_group_id", "view_id", "owner_speaker_id",
                    "test_speaker_id", "label", "label_value", "condition", "speech_duration",
                    "snr_proxy_db", "hard_negative_rank", "candidate", "fold", "score",
                    "low_threshold", "high_threshold", "decision",
                )
            } for row in oof)

    selected = max(
        results,
        key=lambda name: _selection_key(results[name], float(config["minimum_decided_coverage"])),
    )
    selected_result = results[selected]
    output_dir = REPO_ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    oof_path = output_dir / "oof_scores.csv"
    _write_csv(oof_path, oof_artifact_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": (
            "EXPANDED_DEVELOPMENT_CANDIDATE_READY_FOR_NEW_FRESH_HOLDOUT"
            if selected_result["all_condition_gates_pass"]
            else "EXPANDED_DEVELOPMENT_NO_ROBUST_CANDIDATE"
        ),
        "selected_candidate": selected,
        "candidate_eligible_for_new_fresh_holdout": selected_result["all_condition_gates_pass"],
        "selected_result": selected_result,
        "candidates": results,
        "fold_map": fold_map,
        "conditions": list(conditions),
        "counts": {
            "speakers": len(centroids),
            "himia_speakers": len(himia_centroids),
            "magicdata_speakers": len(magic_centroids),
            "source_views": len(views),
            "source_groups": len({row["source_group_id"] for row in views}),
            "trial_rows": len(trials),
        },
        "policy": config["policy"],
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
        "fresh_holdout_validated": False,
        "artifacts": {
            "manifest": {"path": config["manifest_path"], "sha256": sha256_file(manifest_path)},
            "oof_scores.csv": {"sha256": sha256_file(oof_path)},
        },
        "source_provenance": {
            "config_sha256": sha256_file(args.config),
            "magicdata_features_sha256": sha256_file(REPO_ROOT / config["magicdata"]["features"]),
            "magicdata_enrollment_manifest_sha256": sha256_file(
                REPO_ROOT / config["magicdata"]["enrollment_manifest"]
            ),
            "embedding_shards": {
                path: shard_inventory(REPO_ROOT / path)
                for path in (
                    config["himia"]["embedding_shards"]
                    + config["magicdata"]["embedding_shards"]
                )
            },
        },
    }
    summary_path = output_dir / "summary.json"
    _write_json(summary_path, summary)
    print(json.dumps({
        "status": summary["status"],
        "selected_candidate": selected,
        "eligible_for_new_fresh_holdout": summary["candidate_eligible_for_new_fresh_holdout"],
        "counts": summary["counts"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
