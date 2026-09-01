#!/usr/bin/env python3
"""Build a balanced development-only cross-view SV training manifest."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sv_expanded_public_dev import _load_embeddings, _magicdata_pool
from xh202615.experiment_freeze import sha256_file
from xh202615.himia_sv_full import shard_inventory
from xh202615.public_data_inventory import parse_himia_filename
from xh202615.sv_cross_view_metric import cross_view_weights, himia_capture_slot


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=REPO_ROOT / "configs/sv_cross_view_metric_v1.json",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["schema_version"] != "sv_cross_view_metric_v1":
        raise ValueError("unexpected cross-view schema")
    source_config_path = REPO_ROOT / config["source_config"]
    source = json.loads(source_config_path.read_text(encoding="utf-8"))
    source_summary_path = REPO_ROOT / source["output_dir"] / "summary.json"
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    embeddings = _load_embeddings(
        source["himia"]["embedding_shards"] + source["magicdata"]["embedding_shards"]
    )

    himia_root = (REPO_ROOT / source["himia"]["audio_root"]).resolve(strict=True)
    captures: dict[tuple[str, str, int], dict[str, tuple[Path, dict[str, str]]]] = defaultdict(dict)
    for speaker_dir in sorted(path for path in himia_root.iterdir() if path.is_dir()):
        for path in sorted(speaker_dir.glob("*.wav")):
            metadata = parse_himia_filename(path.name)
            if (
                metadata is None
                or metadata["mic"] not in set(source["himia"]["mics"])
                or metadata["point"] not in set(source["himia"]["points"])
            ):
                continue
            slot = himia_capture_slot(metadata)
            captures[(speaker_dir.name, metadata["point"], slot)][metadata["mic"]] = (
                path.resolve(), dict(metadata)
            )
    rows: list[dict[str, object]] = []
    required_mics = set(source["himia"]["mics"])
    for (speaker, point, slot), microphone_rows in sorted(captures.items()):
        if set(microphone_rows) != required_mics:
            continue
        if not all(str(value[0]) in embeddings for value in microphone_rows.values()):
            continue
        speeds = {value[1]["speed"] for value in microphone_rows.values()}
        if len(speeds) != 1:
            raise ValueError(f"synchronized HI-MIA speed mismatch: {speaker}/p{point}/{slot}")
        source_group = f"himia:{speaker}:p{point}:slot{slot:02d}"
        for mic, (path, metadata) in sorted(microphone_rows.items()):
            rows.append({
                "dataset": "himia_dev",
                "speaker_id": f"himia:{speaker}",
                "stratum": f"point{point}",
                "source_group_id": source_group,
                "view_id": f"{source_group}:mic{mic}",
                "condition": f"himia_mic{mic}_point{point}",
                "device": f"mic{mic}",
                "distance_point": point,
                "capture_slot": slot,
                "speed": next(iter(speeds)),
                "path": str(path.relative_to(REPO_ROOT)),
            })

    magic_views, _, _ = _magicdata_pool(source)
    for view in magic_views:
        rows.append({
            "dataset": "magicdata_public_train",
            "speaker_id": view["test_speaker_id"],
            "stratum": "six_conditions",
            "source_group_id": view["source_group_id"],
            "view_id": view["view_id"],
            "condition": view["condition"],
            "device": view["device"],
            "distance_point": "unknown",
            "capture_slot": "unknown",
            "speed": "unknown",
            "path": view["path"],
        })
    flattened = "\n".join(str(value).lower() for row in rows for value in row.values())
    if "alimeeting" in flattened or "dataset/dataseta" in flattened or "public_test" in flattened:
        raise ValueError("forbidden data reached cross-view manifest")

    weights = cross_view_weights(rows)
    fold_map = {key: int(value) for key, value in source_summary["fold_map"].items()}
    output_rows = [
        {**row, "speaker_fold": fold_map[str(row["speaker_id"])], "sample_weight": weight}
        for row, weight in zip(rows, weights, strict=True)
    ]
    output_path = REPO_ROOT / config["cross_view_manifest"]
    _write_csv(output_path, output_rows)

    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in output_rows:
        groups[str(row["source_group_id"])].append(row)
    by_dataset = Counter(row["dataset"] for row in output_rows)
    weight_by_dataset = defaultdict(float)
    for row in output_rows:
        weight_by_dataset[str(row["dataset"])] += float(row["sample_weight"])
    report = {
        "schema_version": "sv_cross_view_training_manifest_v1",
        "status": "CROSS_VIEW_TRAINING_MANIFEST_READY_DEVELOPMENT_ONLY",
        "manifest": config["cross_view_manifest"],
        "manifest_sha256": sha256_file(output_path),
        "counts": {
            "rows": len(output_rows),
            "speakers": len({row["speaker_id"] for row in output_rows}),
            "source_groups": len(groups),
            "by_dataset": dict(sorted(by_dataset.items())),
            "group_size_histogram": dict(sorted(Counter(len(value) for value in groups.values()).items())),
        },
        "weight_sums": {
            "total": sum(float(row["sample_weight"]) for row in output_rows),
            "by_dataset": dict(sorted(weight_by_dataset.items())),
        },
        "source_provenance": {
            "config_sha256": sha256_file(args.config),
            "source_config_sha256": sha256_file(source_config_path),
            "source_summary_sha256": sha256_file(source_summary_path),
            "builder_sha256": sha256_file(Path(__file__)),
            "embedding_shards": {
                path: shard_inventory(REPO_ROOT / path)
                for path in source["himia"]["embedding_shards"] + source["magicdata"]["embedding_shards"]
            },
        },
        "policy": config["policy"],
        "promotion_status": "BLOCKED_FRESH_HOLDOUT_REQUIRED",
        "secondary_resolver_unlock_allowed": False,
    }
    report_path = REPO_ROOT / config["output_dir"] / "cross_view_manifest_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"], "counts": report["counts"],
        "weight_sums": report["weight_sums"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
