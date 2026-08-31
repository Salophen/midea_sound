#!/usr/bin/env python3
"""Run the single locked MAGICDATA + RIRS external speaker-gate evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_metadata_free import apply_metadata_free_gate, audio_quality_features
from xh202615.himia_sv import conditioned_dual_threshold_metrics
from xh202615.himia_sv_full import extract_embeddings_sharded, gate_decision, shard_inventory

SCHEMA_VERSION = "magicdata_sv_external_eval_v1"


def _metrics(rows):
    return dict(
        conditioned_dual_threshold_metrics(
            [row["score"] for row in rows],
            [row["label"] for row in rows],
            [row["low"] for row in rows],
            [row["high"] for row in rows],
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/magicdata_sv_external_eval_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected MAGICDATA external evaluation schema")
    manifest = (REPO_ROOT / config["conditions_manifest"]).resolve(strict=True)
    holdout = json.loads((REPO_ROOT / config["holdout_summary"]).read_text())
    materialized = json.loads((REPO_ROOT / config["materialization_summary"]).read_text())
    gate_path = (REPO_ROOT / config["locked_gate"]).resolve(strict=True)
    gate = json.loads(gate_path.read_text())
    selection = json.loads((REPO_ROOT / config["gate_selection_summary"]).read_text())
    if sha256_file(manifest) != holdout["artifacts"][config["conditions_manifest"]]["sha256"]:
        raise ValueError("locked condition manifest changed")
    if sha256_file(manifest) != materialized["source_manifest_sha256"]:
        raise ValueError("materialized conditions do not match locked manifest")
    if sha256_file(gate_path) != selection["artifacts"]["locked_gate.json"]["sha256"]:
        raise ValueError("locked gate changed")
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    audio_paths = {
        (REPO_ROOT / path).resolve(strict=True)
        for row in rows
        for path in (*row["enrollment_paths"].split("|"), row["conditioned_test_path"])
    }
    embeddings = extract_embeddings_sharded(
        tuple(sorted(audio_paths)),
        model_name=config["model_name"],
        shard_dir=output_dir / "embedding_shards",
        shard_size=int(config["shard_size"]),
        workers=int(config["workers"]),
        device=config["device"],
    )
    test_paths = sorted({str((REPO_ROOT / row["conditioned_test_path"]).resolve()) for row in rows})
    with ThreadPoolExecutor(max_workers=8) as executor:
        quality_values = list(executor.map(audio_quality_features, map(Path, test_paths)))
    quality = dict(zip(test_paths, quality_values, strict=True))
    owner_centroids = {}
    for row in rows:
        owner = row["owner_speaker_id"]
        if owner in owner_centroids:
            continue
        matrix = np.stack(
            [embeddings[str((REPO_ROOT / path).resolve())] for path in row["enrollment_paths"].split("|")]
        )
        centroid = matrix.mean(axis=0)
        owner_centroids[owner] = centroid / np.linalg.norm(centroid)
    scored = []
    for row in rows:
        test_path = str((REPO_ROOT / row["conditioned_test_path"]).resolve())
        score = float(np.dot(owner_centroids[row["owner_speaker_id"]], embeddings[test_path]))
        low, high = apply_metadata_free_gate(gate, [quality[test_path]])
        decision = gate_decision(score, low=float(low[0]), high=float(high[0]))
        scored.append(
            {
                **row,
                "score": score,
                "low": float(low[0]),
                "high": float(high[0]),
                "label_value": 1 if row["label"] == "target" else 0,
                "decision": decision,
                "quality": quality[test_path],
            }
        )
    metric_rows = [
        {**row, "label": row["label_value"]}
        for row in scored
    ]
    by_condition = {
        condition: _metrics([row for row in metric_rows if row["condition"] == condition])
        for condition in sorted({row["condition"] for row in metric_rows})
    }
    combined = _metrics(metric_rows)
    limits = config["acceptance"]
    condition_pass = {
        condition: (
            metrics["confident_false_accept_rate"] <= limits["confident_far_max"]
            and metrics["confident_false_reject_rate"] <= limits["confident_frr_max"]
            and metrics["decided_coverage"] >= limits["decided_coverage_min"]
        )
        for condition, metrics in by_condition.items()
    }
    fields = [
        "condition_id", "pair_id", "condition", "owner_speaker_id", "test_speaker_id",
        "label", "conditioned_test_path", "score", "low", "high", "decision",
        "rms_dbfs", "dynamic_range_db", "duration_seconds", "silence_fraction",
        "clipping_fraction", "peak",
    ]
    scores_path = output_dir / "scores.csv"
    routes_path = output_dir / "gray_zone_routes.csv"
    for path, subset in (
        (scores_path, scored),
        (routes_path, [row for row in scored if row["decision"] == "route"]),
    ):
        temp = path.with_suffix(".tmp.csv")
        with temp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in subset:
                writer.writerow(
                    {
                        **{name: row[name] for name in fields if name not in row["quality"]},
                        **row["quality"],
                    }
                )
        temp.replace(path)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if all(condition_pass.values()) else "FAIL",
        "policy": {
            "single_locked_evaluation": True,
            "gate_retrained_or_adjusted": False,
            "uses_mic_or_distance_metadata": False,
            "competition_data_used": False,
        },
        "counts": {
            "rows": len(scored),
            "unique_audio": len(audio_paths),
            "routes": sum(row["decision"] == "route" for row in scored),
        },
        "acceptance": limits,
        "condition_pass": condition_pass,
        "metrics": {"combined": combined, "by_condition": by_condition},
        "artifacts": {
            "embedding_shards": shard_inventory(output_dir / "embedding_shards"),
            "scores.csv": {"sha256": sha256_file(scores_path)},
            "gray_zone_routes.csv": {"sha256": sha256_file(routes_path)},
            "locked_gate.json": {"sha256": sha256_file(gate_path)},
            "conditions_manifest": {"sha256": sha256_file(manifest)},
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), "status": summary["status"], "metrics": summary["metrics"], "condition_pass": condition_pass}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
