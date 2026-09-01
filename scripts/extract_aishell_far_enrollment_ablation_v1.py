#!/usr/bin/env python3
"""Extract frozen embeddings for the locked AISHELL far-enrollment ablation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/manifests/sv_new_dev_v1"
PROTOCOL = DATA / "aishell5_far_enrollment_ablation.csv"
FREEZE = ROOT / "output/sv_new_dev_v1/protocol/aishell5_far_enrollment_ablation_freeze.json"
OUT = ROOT / "output/sv_new_dev_v1/features/aishell_far_enrollment_ablation_v1"
CHECKPOINT = Path("/Users/salophen/.wespeaker/chinese/avg_model.pt")
CHECKPOINT_SHA256 = "e44852f375b6e22de812f64dc8dad17d2634ed44b90098b5da6c36e0a076cc30"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["derived_manifest_sha256"] != sha256(PROTOCOL):
        raise ValueError("far enrollment ablation protocol hash mismatch")
    if sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("speaker encoder checkpoint hash mismatch")
    with PROTOCOL.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: (row["path"], row["segment_start"], row["protocol_sample_id"]))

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
    vectors = []
    quality = []
    cached_path = None
    cached_audio = None
    for index, row in enumerate(rows, start=1):
        path = (ROOT / row["path"]).resolve(strict=True)
        if path != cached_path:
            audio, rate = sf.read(path, dtype="int16", always_2d=True)
            if int(rate) != 16000 or audio.shape[1] != 1:
                raise ValueError(f"unexpected audio format: {path}")
            cached_path = path
            cached_audio = audio[:, 0]
        assert cached_audio is not None
        start = round(float(row["segment_start"]) * 16000)
        end = round(float(row["segment_end"]) * 16000)
        segment = cached_audio[start:end]
        pcm = torch.from_numpy(np.ascontiguousarray(segment)).unsqueeze(0)
        value = speaker.extract_embedding_from_pcm(pcm, 16000)
        if value is None:
            raise ValueError(f"no embedding: {row['protocol_sample_id']}")
        array = value.detach().cpu().numpy().astype(np.float32).reshape(-1)
        norm = float(np.linalg.norm(array))
        if array.size != 256 or not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"invalid embedding: {row['protocol_sample_id']}")
        vectors.append(array / norm)
        vad = energy_vad_features(segment.astype(np.float32) / 32768.0)
        quality.append([
            norm, float(vad["speech_duration"]), float(vad["vad_coverage"]),
            float(vad["snr_proxy_db"]),
        ])
        if index == 1 or index % 100 == 0 or index == len(rows):
            print(f"far enrollment embeddings {index}/{len(rows)}", flush=True)
    matrix = np.stack(vectors).astype(np.float32)
    quality_matrix = np.asarray(quality, dtype=np.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    output_path = OUT / "embeddings.npz"
    temporary = output_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        sample_ids=np.asarray([row["protocol_sample_id"] for row in rows]),
        embeddings=matrix,
        quality=quality_matrix,
        checkpoint_sha256=np.asarray(CHECKPOINT_SHA256),
        protocol_sha256=np.asarray(sha256(PROTOCOL)),
    )
    temporary.replace(output_path)
    summary = {
        "schema_version": "aishell_far_enrollment_embedding_ablation_v1",
        "status": "FROZEN_ABLATION_FEATURE_EXTRACTION_COMPLETE",
        "sample_count": len(rows), "speaker_count": len({row["speaker_id"] for row in rows}),
        "embedding_dimension": 256, "embedding_sha256": sha256(output_path),
        "protocol_sha256": sha256(PROTOCOL), "checkpoint_sha256": CHECKPOINT_SHA256,
        "candidate_trained": False, "threshold_tuned": False,
        "main_inference_modified": False, "alimeeting_accessed": False,
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
