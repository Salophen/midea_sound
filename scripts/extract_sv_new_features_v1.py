#!/usr/bin/env python3
"""Extract frozen WeSpeaker embeddings for the locked lightweight protocol."""

from __future__ import annotations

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
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROTOCOL_DIR = ROOT / "data/manifests/sv_new_dev_v1"
OUTPUT_DIR = ROOT / "output/sv_new_dev_v1/features/new_frozen_embeddings_v1"
SHARD_DIR = OUTPUT_DIR / "shards"
CHECKPOINT = Path("/Users/salophen/.wespeaker/chinese/avg_model.pt")
CHECKPOINT_SHA256 = "e44852f375b6e22de812f64dc8dad17d2634ed44b90098b5da6c36e0a076cc30"
SHARD_SIZE = 256
METADATA_FIELDS = (
    "protocol_sample_id", "dataset", "speaker_id", "speaker_key", "role",
    "condition", "session_id", "channel", "view_group_id", "path",
    "segment_start", "segment_end", "duration", "embedding_shard",
    "embedding_index", "embedding_dimension", "embedding_norm_before",
    "speech_duration", "vad_coverage", "snr_proxy_db", "sample_weight",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def main() -> int:
    if sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("frozen speaker encoder checkpoint hash mismatch")
    freeze_path = ROOT / "output/sv_new_dev_v1/protocol/protocol_freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "FROZEN" or freeze.get("selection_uses_performance") is not False:
        raise ValueError("media protocol is not frozen")
    protocol_paths = (
        PROTOCOL_DIR / "himia_cw_protocol.csv",
        PROTOCOL_DIR / "aishell5_dev_protocol.csv",
    )
    records = []
    for protocol_path in protocol_paths:
        expected = freeze["protocol_manifests"].get(str(protocol_path.relative_to(ROOT)))
        if expected != sha256(protocol_path):
            raise ValueError(f"protocol hash mismatch: {protocol_path}")
        records.extend(read_csv(protocol_path))
    records.sort(key=lambda row: (
        row["path"], row["segment_start"], row["segment_end"], row["protocol_sample_id"]
    ))
    ids = [row["protocol_sample_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate protocol sample id")
    if any("alimeeting" in row["path"].lower() or "dataseta" in row["path"].lower() for row in records):
        raise ValueError("blocked data boundary in protocol")

    os.environ.setdefault("MODELSCOPE_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import wespeaker

    from xh202615.sv_cross_domain import energy_vad_features

    torch.set_num_threads(1)
    speaker = wespeaker.load_model("chinese")
    speaker.set_device("cpu")
    speaker.set_vad(False)
    speaker.model.eval()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_count = math.ceil(len(records) / SHARD_SIZE)
    metadata_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for shard_index in range(shard_count):
        shard_records = records[shard_index * SHARD_SIZE:(shard_index + 1) * SHARD_SIZE]
        expected_ids = [row["protocol_sample_id"] for row in shard_records]
        shard_path = SHARD_DIR / f"embeddings-{shard_index:04d}-of-{shard_count:04d}.npz"
        if shard_path.is_file():
            payload = np.load(shard_path, allow_pickle=False)
            if payload["sample_ids"].astype(str).tolist() != expected_ids:
                raise ValueError(f"stale embedding shard membership: {shard_path}")
            if str(payload["checkpoint_sha256"].item()) != CHECKPOINT_SHA256:
                raise ValueError(f"stale embedding checkpoint: {shard_path}")
            embeddings = payload["embeddings"].astype(np.float32)
            quality = payload["quality"].astype(np.float64)
        else:
            vectors = []
            quality_values = []
            cached_path: Path | None = None
            cached_audio: np.ndarray | None = None
            cached_rate = 0
            for row in shard_records:
                path = (ROOT / row["path"]).resolve(strict=True)
                if path != cached_path:
                    audio, rate = sf.read(path, dtype="int16", always_2d=True)
                    if int(rate) != 16000 or audio.shape[1] != 1:
                        raise ValueError(f"unexpected protocol audio format: {path}")
                    cached_path = path
                    cached_audio = audio[:, 0]
                    cached_rate = int(rate)
                assert cached_audio is not None
                if row["segment_start"] in {"", "NA"}:
                    segment = cached_audio
                else:
                    start = round(float(row["segment_start"]) * cached_rate)
                    end = round(float(row["segment_end"]) * cached_rate)
                    segment = cached_audio[start:end]
                if len(segment) < int(0.3 * cached_rate):
                    raise ValueError(f"protocol segment too short: {row['protocol_sample_id']}")
                pcm = torch.from_numpy(np.ascontiguousarray(segment)).unsqueeze(0)
                vector = speaker.extract_embedding_from_pcm(pcm, cached_rate)
                if vector is None:
                    raise ValueError(f"no embedding: {row['protocol_sample_id']}")
                array = vector.detach().cpu().numpy().astype(np.float32).reshape(-1)
                norm = float(np.linalg.norm(array))
                if array.size != 256 or not math.isfinite(norm) or norm <= 0:
                    raise ValueError(f"invalid embedding: {row['protocol_sample_id']}")
                vectors.append(array / norm)
                vad = energy_vad_features(segment.astype(np.float32) / 32768.0)
                quality_values.append([
                    norm, float(vad["speech_duration"]), float(vad["vad_coverage"]),
                    float(vad["snr_proxy_db"]),
                ])
            embeddings = np.stack(vectors).astype(np.float32)
            quality = np.asarray(quality_values, dtype=np.float64)
            temporary = shard_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                sample_ids=np.asarray(expected_ids),
                embeddings=embeddings,
                quality=quality,
                checkpoint_sha256=np.asarray(CHECKPOINT_SHA256),
                protocol_freeze_sha256=np.asarray(sha256(freeze_path)),
            )
            temporary.replace(shard_path)
        if embeddings.shape != (len(shard_records), 256) or not np.all(np.isfinite(embeddings)):
            raise ValueError(f"invalid embedding shard matrix: {shard_path}")
        normalized = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(normalized, 1.0, atol=1e-5):
            raise ValueError(f"embedding normalization failure: {shard_path}")
        for local_index, (row, values) in enumerate(zip(shard_records, quality, strict=True)):
            metadata_rows.append({
                **{field: row[field] for field in (
                    "protocol_sample_id", "dataset", "speaker_id", "speaker_key",
                    "role", "condition", "session_id", "channel", "view_group_id",
                    "path", "segment_start", "segment_end", "duration", "sample_weight",
                )},
                "embedding_shard": str(shard_path.relative_to(ROOT)),
                "embedding_index": local_index,
                "embedding_dimension": 256,
                "embedding_norm_before": float(values[0]),
                "speech_duration": float(values[1]),
                "vad_coverage": float(values[2]),
                "snr_proxy_db": float(values[3]),
            })
        elapsed = time.perf_counter() - started
        print(
            f"frozen embeddings {min((shard_index + 1) * SHARD_SIZE, len(records))}/"
            f"{len(records)} shards {shard_index + 1}/{shard_count} elapsed={elapsed:.1f}s",
            flush=True,
        )

    write_csv(OUTPUT_DIR / "embedding_index.csv", metadata_rows)
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in metadata_rows:
        grouped[f"{row['dataset']}|{row['role']}|{row['condition']}"] .append(row)
    summary = {
        "schema_version": "sv_new_frozen_embedding_extraction_v1",
        "status": "FROZEN_FEATURE_EXTRACTION_COMPLETE",
        "sample_count": len(metadata_rows),
        "speaker_count": len({row["speaker_key"] for row in metadata_rows}),
        "embedding_dimension": 256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "protocol_freeze_sha256": sha256(freeze_path),
        "shards": {
            path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in sorted(SHARD_DIR.glob("embeddings-*.npz"))
        },
        "quality_by_dataset_role_condition": {
            key: {
                "count": len(values),
                "speech_duration": quantiles([float(row["speech_duration"]) for row in values]),
                "vad_coverage": quantiles([float(row["vad_coverage"]) for row in values]),
                "snr_proxy_db": quantiles([float(row["snr_proxy_db"]) for row in values]),
                "embedding_norm_before": quantiles([
                    float(row["embedding_norm_before"]) for row in values
                ]),
            }
            for key, values in sorted(grouped.items())
        },
        "speaker_encoder_modified": False,
        "candidate_trained": False,
        "threshold_tuned": False,
        "main_inference_modified": False,
        "alimeeting_accessed": False,
    }
    write_json(OUTPUT_DIR / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"], "samples": summary["sample_count"],
        "speakers": summary["speaker_count"], "shards": len(summary["shards"]),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
