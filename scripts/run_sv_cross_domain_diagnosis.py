#!/usr/bin/env python3
"""Run consumed-data SV attribution, window ablation and threshold Pareto analysis."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv import calibrate_dual_threshold_ucb, conditioned_dual_threshold_metrics
from xh202615.himia_sv_full import gate_decision, load_embedding_shards
from xh202615.sv_cross_domain import (
    binary_metrics,
    distribution_summary,
    energy_vad_features,
    roc_det_rows,
    sliding_window_spans,
    window_score_statistics,
    window_vad_coverages,
)


SCHEMA_VERSION = "sv_cross_domain_diagnosis_v1"
ABLATIONS = (
    ("global_only", "global_similarity", True),
    ("window_max", "window_max", False),
    ("window_mean", "window_mean", False),
    ("window_median", "window_median", False),
    ("window_topk_robust_mean", "window_topk_robust_mean", False),
    ("global_plus_window", "global_plus_window", True),
)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    names = fields or list(rows[0])
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _signature(config: dict[str, object], paths: list[Path]) -> str:
    payload = {
        "model_name": config["model_name"],
        "window_seconds": config["window_seconds"],
        "window_hop_seconds": config["window_hop_seconds"],
        "minimum_window_seconds": config["minimum_window_seconds"],
        "minimum_window_vad_coverage": config["minimum_window_vad_coverage"],
        "paths": [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in paths],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _extract_window_cache(config: dict[str, object], paths: list[Path], cache_path: Path) -> dict[str, dict[str, object]]:
    signature = _signature(config, paths)
    if cache_path.is_file():
        payload = np.load(cache_path, allow_pickle=False)
        if str(payload["signature"].item()) == signature:
            names = payload["paths"].astype(str).tolist()
            offsets = payload["offsets"].astype(np.int64)
            embeddings = payload["embeddings"].astype(np.float32)
            coverages = payload["window_vad_coverages"].astype(np.float64)
            metadata = payload["metadata"].astype(np.float64)
            return {
                name: {
                    "embeddings": embeddings[offsets[index]:offsets[index + 1]],
                    "window_vad_coverages": coverages[offsets[index]:offsets[index + 1]],
                    "duration_seconds": float(metadata[index, 0]),
                    "speech_duration": float(metadata[index, 1]),
                    "vad_coverage": float(metadata[index, 2]),
                    "snr_proxy_db": float(metadata[index, 3]),
                    "energy_vad_threshold_dbfs": float(metadata[index, 4]),
                }
                for index, name in enumerate(names)
            }

    os.environ.setdefault("MODELSCOPE_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import torchaudio
    import wespeaker

    speaker = wespeaker.load_model(str(config["model_name"]))
    speaker.set_device(str(config["device"]))
    speaker.set_vad(False)
    model = speaker.model
    model.eval()
    records: dict[str, dict[str, object]] = {}
    started = time.perf_counter()
    for index, path in enumerate(paths, start=1):
        pcm, rate = torchaudio.load(str(path), normalize=False)
        if int(rate) != 16_000:
            raise ValueError(f"expected 16 kHz audio: {path}")
        if pcm.shape[0] > 1:
            pcm = pcm.to(torch.float32).mean(dim=0, keepdim=True)
        spans = sliding_window_spans(
            int(pcm.shape[1]),
            window_seconds=float(config["window_seconds"]),
            hop_seconds=float(config["window_hop_seconds"]),
            minimum_window_seconds=float(config["minimum_window_seconds"]),
        )
        if not spans:
            raise ValueError(f"audio is too short for window analysis: {path}")
        scale = 32768.0 if not pcm.dtype.is_floating_point else max(float(pcm.abs().max()), 1.0)
        normalized = pcm.to(torch.float32).mean(dim=0).numpy() / scale
        vad = energy_vad_features(normalized)
        window_coverages = window_vad_coverages(spans, vad)
        features = [
            speaker.compute_features(pcm[:, start:stop].to(torch.float32), sample_rate=rate, cmn=True)
            for start, stop in spans
        ]
        shapes = {tuple(value.shape) for value in features}
        with torch.no_grad():
            if len(shapes) == 1:
                outputs = model(torch.cat(features, dim=0).to(speaker.device))
                outputs = outputs[-1] if isinstance(outputs, tuple) else outputs
            else:
                parts = []
                for value in features:
                    output = model(value.to(speaker.device))
                    parts.append(output[-1] if isinstance(output, tuple) else output)
                outputs = torch.cat(parts, dim=0)
        embeddings = outputs.detach().cpu().numpy().astype(np.float32)
        embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
        records[str(path)] = {
            "embeddings": embeddings,
            "window_vad_coverages": window_coverages,
            "duration_seconds": int(pcm.shape[1]) / 16_000.0,
            "speech_duration": float(vad["speech_duration"]),
            "vad_coverage": float(vad["vad_coverage"]),
            "snr_proxy_db": float(vad["snr_proxy_db"]),
            "energy_vad_threshold_dbfs": float(vad["energy_vad_threshold_dbfs"]),
        }
        if index == 1 or index % 100 == 0 or index == len(paths):
            elapsed = time.perf_counter() - started
            print(f"window embeddings {index}/{len(paths)} elapsed={elapsed:.1f}s", flush=True)

    names = sorted(records)
    offsets = [0]
    embedding_parts = []
    coverage_parts = []
    metadata = []
    for name in names:
        record = records[name]
        embedding_parts.append(record["embeddings"])
        coverage_parts.append(record["window_vad_coverages"])
        offsets.append(offsets[-1] + int(record["embeddings"].shape[0]))
        metadata.append([
            record["duration_seconds"], record["speech_duration"], record["vad_coverage"],
            record["snr_proxy_db"], record["energy_vad_threshold_dbfs"],
        ])
    temporary = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        signature=np.asarray(signature),
        paths=np.asarray(names),
        offsets=np.asarray(offsets, dtype=np.int64),
        embeddings=np.concatenate(embedding_parts),
        window_vad_coverages=np.concatenate(coverage_parts),
        metadata=np.asarray(metadata, dtype=np.float64),
    )
    temporary.replace(cache_path)
    return records


def _owner_centroids(
    condition_rows: list[dict[str, str]], embeddings: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    centroids = {}
    for row in condition_rows:
        owner = row["owner_speaker_id"]
        if owner in centroids:
            continue
        matrix = np.stack([
            embeddings[str((REPO_ROOT / value).resolve())]
            for value in row["enrollment_paths"].split("|")
        ])
        centroid = matrix.mean(axis=0)
        centroids[owner] = centroid / np.linalg.norm(centroid)
    return centroids


def _row_features(
    owner: str,
    test_path: str,
    global_score: float,
    centroids: dict[str, np.ndarray],
    window_cache: dict[str, dict[str, object]],
    *,
    minimum_vad_coverage: float,
    top_k: int,
) -> dict[str, float | int | bool]:
    resolved = str((REPO_ROOT / test_path).resolve())
    record = window_cache[resolved]
    scores = np.asarray(record["embeddings"]) @ centroids[owner]
    coverages = np.asarray(record["window_vad_coverages"])
    valid = coverages >= minimum_vad_coverage
    fallback = not np.any(valid)
    selected = scores if fallback else scores[valid]
    stats = window_score_statistics(selected, top_k=top_k)
    return {
        "global_similarity": float(global_score),
        **stats,
        "global_plus_window": 0.5 * (float(global_score) + stats["window_median"]),
        "valid_window_ratio": float(np.mean(valid)),
        "window_count": int(scores.size),
        "valid_window_count": int(np.sum(valid)),
        "window_fallback_used": fallback,
        "speech_duration": float(record["speech_duration"]),
        "audio_duration": float(record["duration_seconds"]),
        "vad_coverage": float(record["vad_coverage"]),
        "snr_proxy_db": float(record["snr_proxy_db"]),
    }


def _dual_metrics(rows: list[dict[str, object]], score_name: str, low: float, high: float) -> dict[str, float]:
    scores = [float(row[score_name]) for row in rows]
    labels = [int(row["label_value"]) for row in rows]
    metrics = dict(conditioned_dual_threshold_metrics(scores, labels, [low] * len(rows), [high] * len(rows)))
    metrics.update({f"binary_{key}": value for key, value in binary_metrics(scores, labels, 0.5 * (low + high)).items() if key not in {"count", "threshold"}})
    return metrics


def _worst_condition(by_condition: dict[str, dict[str, float]], min_coverage: float) -> str:
    return max(
        by_condition,
        key=lambda name: (
            max(by_condition[name]["confident_false_accept_rate"], by_condition[name]["confident_false_reject_rate"]),
            max(0.0, min_coverage - by_condition[name]["decided_coverage"]),
            name,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/sv_cross_domain_diagnosis_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected diagnosis schema")
    if config["policy"] != {
        "speaker_encoder_frozen": True,
        "external_labels_already_observed": True,
        "diagnosis_only_not_promotion": True,
        "fresh_holdout_used": False,
        "datasetA_used": False,
    }:
        raise ValueError("diagnosis policy boundary changed")
    conditions = tuple(config["conditions"])
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))

    external_scores = _csv_rows(REPO_ROOT / config["external_scores"])
    external_summary = json.loads((REPO_ROOT / config["external_summary"]).read_text())
    if external_summary["status"] != "FAIL" or len(external_scores) != 4800:
        raise ValueError("expected the frozen failing 4800-row external evaluation")
    condition_manifest = _csv_rows(REPO_ROOT / config["conditions_manifest"])
    condition_by_id = {row["condition_id"]: row for row in condition_manifest}
    if set(condition_by_id) != {row["condition_id"] for row in external_scores}:
        raise ValueError("external scores and condition manifest do not align")
    embeddings = dict(load_embedding_shards(REPO_ROOT / config["embedding_shards"]))
    centroids = _owner_centroids(condition_manifest, embeddings)
    test_paths = sorted({(REPO_ROOT / row["conditioned_test_path"]).resolve(strict=True) for row in condition_manifest})
    cache_path = output_dir / "window_embeddings.npz"
    window_cache = _extract_window_cache(config, test_paths, cache_path)

    feature_by_owner_path: dict[tuple[str, str], dict[str, object]] = {}
    enriched: list[dict[str, object]] = []
    for row in external_scores:
        key = (row["owner_speaker_id"], row["conditioned_test_path"])
        if key not in feature_by_owner_path:
            feature_by_owner_path[key] = _row_features(
                key[0], key[1], float(row["score"]), centroids, window_cache,
                minimum_vad_coverage=float(config["minimum_window_vad_coverage"]),
                top_k=int(config["top_k"]),
            )
        features = feature_by_owner_path[key]
        manifest = condition_by_id[row["condition_id"]]
        recomputed_global = float(np.dot(
            centroids[row["owner_speaker_id"]],
            embeddings[str((REPO_ROOT / row["conditioned_test_path"]).resolve())],
        ))
        if not math.isclose(recomputed_global, float(row["score"]), abs_tol=2e-6):
            raise ValueError(f"global score replay mismatch: {row['condition_id']}")
        enriched.append({
            "sample_id": row["condition_id"],
            "condition": row["condition"],
            "label": row["label"],
            "decision": row["decision"],
            **features,
            "overlap_score": "",
            "rir_path": manifest["rir_path"],
            "noise_path": manifest["noise_path"],
            "snr_db": manifest["snr_db"],
            "low_threshold": float(row["low"]),
            "threshold": float(row["high"]),
            "current_error": (
                "false_accept" if row["label"] == "nontarget" and row["decision"] == "accept"
                else "false_reject" if row["label"] == "target" and row["decision"] == "reject"
                else ""
            ),
        })

    feature_fields = list(enriched[0])
    _write_csv(output_dir / "external_scores_enriched.csv", enriched, feature_fields)
    false_accepts = []
    for row in enriched:
        if row["current_error"] != "false_accept":
            continue
        if row["condition"] in {"clean", "real_rir", "simulated_rir"}:
            error_type = "transferred_threshold_clean_or_rir_nontarget_tail"
        elif row["condition"] == "real_rir_noise_5db":
            error_type = "transferred_threshold_real_rir_noise_nontarget_tail"
        else:
            error_type = "transferred_threshold_noise_nontarget_tail"
        false_accepts.append({
            **row,
            "low_vad_quality_flag": (
                float(row["valid_window_ratio"]) < 0.5
                or float(row["vad_coverage"]) < 0.35
                or float(row["speech_duration"]) < 0.8
            ),
            "isolated_window_max_spike_flag": (
                float(row["window_max"]) - float(row["window_median"]) >= 0.10
                and float(row["window_median"]) < float(row["threshold"])
            ),
            "final_error_type": error_type,
        })
    _write_csv(
        output_dir / "false_accept_attribution.csv",
        false_accepts,
        [*feature_fields, "low_vad_quality_flag", "isolated_window_max_spike_flag", "final_error_type"],
    )

    nontargets = [row for row in enriched if row["label"] == "nontarget"]
    attribution_groups: list[dict[str, object]] = []

    def add_group(dimension: str, value: str, subset: list[dict[str, object]]) -> None:
        false_accept_count = sum(row["decision"] == "accept" for row in subset)
        attribution_groups.append({
            "dimension": dimension,
            "value": value,
            "nontarget_count": len(subset),
            "false_accept_count": false_accept_count,
            "false_accept_rate": false_accept_count / len(subset),
            "global_similarity_mean": float(np.mean([float(row["global_similarity"]) for row in subset])),
        })

    for condition in conditions:
        add_group("condition", condition, [row for row in nontargets if row["condition"] == condition])
    diagnostic_flags = {
        "low_vad_coverage": lambda row: float(row["vad_coverage"]) < 0.35,
        "low_valid_window_ratio": lambda row: float(row["valid_window_ratio"]) < 0.5,
        "short_speech": lambda row: float(row["speech_duration"]) < 0.8,
        "isolated_window_max_spike": lambda row: (
            float(row["window_max"]) - float(row["window_median"]) >= 0.10
            and float(row["window_median"]) < float(row["threshold"])
        ),
    }
    for name, predicate in diagnostic_flags.items():
        add_group(name, "true", [row for row in nontargets if predicate(row)])
        add_group(name, "false", [row for row in nontargets if not predicate(row)])
    for threshold in sorted({float(row["threshold"]) for row in nontargets}):
        add_group(
            "transferred_high_threshold",
            f"{threshold:.9f}",
            [row for row in nontargets if math.isclose(float(row["threshold"]), threshold, abs_tol=1e-12)],
        )
    _write_csv(output_dir / "attribution_groups.csv", attribution_groups)

    distributions = []
    roc_rows = []
    for condition in conditions:
        subset = [row for row in enriched if row["condition"] == condition]
        for label in ("target", "nontarget"):
            scores = [float(row["global_similarity"]) for row in subset if row["label"] == label]
            distributions.append({"condition": condition, "label": label, **distribution_summary(scores)})
        curve = roc_det_rows(
            [float(row["global_similarity"]) for row in subset],
            [1 if row["label"] == "target" else 0 for row in subset],
        )
        roc_rows.extend({"condition": condition, **row} for row in curve)
    _write_csv(output_dir / "score_distributions.csv", distributions)
    _write_csv(output_dir / "roc_det.csv", roc_rows)

    # Build strictly speaker-disjoint development rows for A-F. This remains
    # consumed-data diagnosis and cannot be used for promotion.
    domain_manifest = _csv_rows(REPO_ROOT / config["domain_manifest"])
    domain_rows: list[dict[str, object]] = []
    for row in domain_manifest:
        resolved = str((REPO_ROOT / row["conditioned_test_path"]).resolve())
        global_score = float(np.dot(centroids[row["owner_speaker_id"]], embeddings[resolved]))
        features = _row_features(
            row["owner_speaker_id"], row["conditioned_test_path"], global_score,
            centroids, window_cache,
            minimum_vad_coverage=float(config["minimum_window_vad_coverage"]),
            top_k=int(config["top_k"]),
        )
        domain_rows.append({
            **row, **features,
            "label_value": 1 if row["label"] == "target" else 0,
        })
    _write_csv(output_dir / "domain_features.csv", domain_rows)
    split_rows = {
        split: [row for row in domain_rows if row["split"] == config[f"{kind}_split"]]
        for kind, split in (
            ("calibration", config["calibration_split"]),
            ("selection", config["selection_split"]),
            ("audit", config["audit_split"]),
        )
    }
    ablation_summary = {}
    ablation_rows = []
    mean_windows = float(np.mean([row["window_count"] for row in domain_rows]))
    for name, score_name, includes_global in ABLATIONS:
        train = split_rows[config["calibration_split"]]
        calibration = dict(calibrate_dual_threshold_ucb(
            [float(row[score_name]) for row in train],
            [int(row["label_value"]) for row in train],
            max_confident_error=float(config["max_confident_error"]),
            confidence=float(config["confidence"]),
        ))
        low = float(calibration["low_reject_threshold"])
        high = float(calibration["high_accept_threshold"])
        candidate = {"score": score_name, "calibration": calibration, "splits": {}}
        for split in (config["selection_split"], config["audit_split"]):
            rows = split_rows[split]
            overall = _dual_metrics(rows, score_name, low, high)
            by_condition = {
                condition: _dual_metrics(
                    [row for row in rows if row["condition"] == condition], score_name, low, high
                )
                for condition in conditions
            }
            worst = _worst_condition(by_condition, float(config["minimum_decided_coverage"]))
            candidate["splits"][split] = {
                "combined": overall,
                "by_condition": by_condition,
                "worst_condition": worst,
                "all_condition_gates_pass": all(
                    metrics["confident_false_accept_rate"] <= float(config["max_confident_error"])
                    and metrics["confident_false_reject_rate"] <= float(config["max_confident_error"])
                    and metrics["decided_coverage"] >= float(config["minimum_decided_coverage"])
                    for metrics in by_condition.values()
                ),
            }
            for condition, metrics in [("combined", overall), *by_condition.items()]:
                ablation_rows.append({
                    "candidate": name,
                    "split": split,
                    "condition": condition,
                    "low_threshold": low,
                    "high_threshold": high,
                    "inference_embedding_forwards": 1.0 if name == "global_only" else mean_windows + (1.0 if includes_global else 0.0),
                    **metrics,
                })
        candidate["inference"] = {
            "mean_window_embeddings": mean_windows,
            "embedding_forwards_per_utterance": 1.0 if name == "global_only" else mean_windows + (1.0 if includes_global else 0.0),
            "relative_to_global": 1.0 if name == "global_only" else mean_windows + (1.0 if includes_global else 0.0),
        }
        candidate["promotion_status"] = "NOT_ELIGIBLE_CONSUMED_DATA"
        ablation_summary[name] = candidate
    _write_csv(output_dir / "aggregation_ablation.csv", ablation_rows)

    # A unified binary threshold sweep is diagnostic. It is intentionally not
    # used to change the locked dual gate.
    all_values = np.asarray([float(row["global_similarity"]) for row in enriched])
    all_labels = np.asarray([1 if row["label"] == "target" else 0 for row in enriched])
    unique = np.unique(all_values)
    indices = np.linspace(0, unique.size - 1, min(399, unique.size)).astype(int)
    thresholds = np.r_[np.nextafter(unique[0], -np.inf), unique[indices], np.nextafter(unique[-1], np.inf)]
    sweep_rows = []
    for threshold in thresholds:
        combined = binary_metrics(all_values, all_labels, float(threshold))
        condition_metrics = {
            condition: binary_metrics(
                [float(row["global_similarity"]) for row in enriched if row["condition"] == condition],
                [1 if row["label"] == "target" else 0 for row in enriched if row["condition"] == condition],
                float(threshold),
            )
            for condition in conditions
        }
        worst = max(condition_metrics, key=lambda value: max(condition_metrics[value]["far"], condition_metrics[value]["frr"]))
        promotion = all(
            values["far"] <= float(config["max_confident_error"])
            and values["frr"] <= float(config["max_confident_error"])
            for values in condition_metrics.values()
        )
        sweep_rows.append({
            "threshold": float(threshold),
            "cFAR": combined["far"],
            "cFRR": combined["frr"],
            "coverage": 1.0,
            "worst_condition": worst,
            "worst_condition_far": condition_metrics[worst]["far"],
            "worst_condition_frr": condition_metrics[worst]["frr"],
            "promotion_status": "PASS_NUMERIC_ONLY" if promotion else "FAIL",
        })
    _write_csv(output_dir / "threshold_sweep.csv", sweep_rows)
    pareto = []
    for row in sweep_rows:
        dominated = any(
            other["cFAR"] <= row["cFAR"] and other["cFRR"] <= row["cFRR"]
            and (other["cFAR"] < row["cFAR"] or other["cFRR"] < row["cFRR"])
            for other in sweep_rows
        )
        if not dominated:
            pareto.append(row)
    _write_csv(output_dir / "cfar_cfrr_pareto.csv", pareto)

    best_far_constrained = min(
        (row for row in sweep_rows if row["cFAR"] <= float(config["max_confident_error"])),
        key=lambda row: row["cFRR"],
    )
    best_frr_constrained = min(
        (row for row in sweep_rows if row["cFRR"] <= float(config["max_confident_error"])),
        key=lambda row: row["cFAR"],
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "DIAGNOSIS_COMPLETE_NOT_PROMOTION_EVIDENCE",
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "policy": config["policy"],
        "current_locked_external": external_summary["metrics"],
        "counts": {
            "external_rows": len(enriched),
            "false_accepts": len(false_accepts),
            "false_rejects": sum(row["current_error"] == "false_reject" for row in enriched),
            "unique_test_audio": len(test_paths),
            "window_embeddings": int(sum(record["embeddings"].shape[0] for record in window_cache.values())),
        },
        "false_accept_types": dict(Counter(row["final_error_type"] for row in false_accepts)),
        "ablation": ablation_summary,
        "threshold_tradeoff": {
            "best_point_with_overall_cfar_le_1pct": best_far_constrained,
            "best_point_with_overall_cfrr_le_1pct": best_frr_constrained,
            "any_six_condition_binary_threshold_pass": any(row["promotion_status"] == "PASS_NUMERIC_ONLY" for row in sweep_rows),
        },
        "artifacts": {},
    }
    for name in (
        "window_embeddings.npz", "external_scores_enriched.csv", "false_accept_attribution.csv",
        "attribution_groups.csv", "score_distributions.csv", "roc_det.csv",
        "domain_features.csv", "aggregation_ablation.csv",
        "threshold_sweep.csv", "cfar_cfrr_pareto.csv",
    ):
        summary["artifacts"][name] = {"sha256": sha256_file(output_dir / name)}
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "summary": str(summary_path),
        "false_accept_types": summary["false_accept_types"],
        "threshold_tradeoff": summary["threshold_tradeoff"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
