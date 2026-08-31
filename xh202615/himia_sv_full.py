"""Full 16-microphone HI-MIA dual-gate validation."""

from __future__ import annotations

import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .himia_sv import SCHEMA_VERSION, Trial, _speaker


FULL_SCHEMA_VERSION = "himia_sv_full_multimic_v1"


def gate_decision(score: float, *, low: float, high: float) -> str:
    """Apply the locked dual gate; the open interval is always routed."""
    if low > high:
        raise ValueError("low threshold must not exceed high threshold")
    if score >= high:
        return "accept"
    if score <= low:
        return "reject"
    return "route"


def build_official_trials_for_mic(test_root: Path, *, protocol: str, mic: str) -> tuple[Trial, ...]:
    if protocol not in {"trials_mic", "trials_1m"}:
        raise ValueError("unsupported protocol")
    if not (len(mic) == 2 and mic.isdigit() and 0 <= int(mic) <= 15):
        raise ValueError("mic must be 00-15")
    test_root = Path(test_root)
    wav_root = test_root / "wav"
    trials = []
    for index, line in enumerate((test_root / protocol).read_text().splitlines()):
        if not line.strip():
            continue
        enroll_ref, test_ref, label_name = line.split()
        enroll_path = wav_root / enroll_ref.replace("{}", mic)
        test_path = wav_root / test_ref.replace("{}", mic)
        if not enroll_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(f"unresolved official trial: {line}")
        label = 1 if label_name == "target" else 0 if label_name == "nontarget" else -1
        if label < 0:
            raise ValueError(f"invalid official label: {label_name}")
        enroll_speaker, test_speaker = _speaker(enroll_path), _speaker(test_path)
        if (enroll_speaker == test_speaker) != bool(label):
            raise ValueError(f"speaker/label mismatch: {line}")
        trials.append(
            Trial(
                trial_id=f"{protocol}:mic{mic}:{index:05d}",
                protocol=protocol,
                enroll_path=enroll_path,
                test_path=test_path,
                label=label,
                enroll_speaker=enroll_speaker,
                test_speaker=test_speaker,
            )
        )
    return tuple(trials)


def _load_npz_cache(path: Path) -> Mapping[str, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    paths = payload["paths"].astype(str).tolist()
    embeddings = payload["embeddings"].astype(np.float32)
    if len(paths) != embeddings.shape[0]:
        raise ValueError(f"invalid embedding cache: {path}")
    return {value: embeddings[index] for index, value in enumerate(paths)}


def load_embedding_shards(shard_dir: Path) -> Mapping[str, np.ndarray]:
    """Load deterministic embedding shards and reject duplicate path keys."""
    completed: dict[str, np.ndarray] = {}
    shards = sorted(Path(shard_dir).glob("embeddings-*.npz"))
    if not shards:
        raise ValueError(f"no embedding shards found in {shard_dir}")
    for shard in shards:
        payload = _load_npz_cache(shard)
        overlap = set(completed).intersection(payload)
        if overlap:
            raise ValueError(f"duplicate embedding path across shards: {next(iter(overlap))}")
        completed.update(payload)
    return completed


def extract_embeddings_sharded(
    paths: Sequence[Path],
    *,
    model_name: str,
    shard_dir: Path,
    seed_caches: Sequence[Path] = (),
    shard_size: int = 2048,
    workers: int = 8,
    device: str = "cpu",
) -> Mapping[str, np.ndarray]:
    """Extract normalized embeddings with deterministic resumable shards."""
    if shard_size <= 0 or workers <= 0:
        raise ValueError("shard_size and workers must be positive")
    resolved = tuple(sorted({str(Path(path).resolve(strict=True)) for path in paths}))
    shard_dir.mkdir(parents=True, exist_ok=True)
    seed: dict[str, np.ndarray] = {}
    for path in seed_caches:
        if Path(path).is_file():
            seed.update(_load_npz_cache(Path(path)))

    os.environ.setdefault("MODELSCOPE_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    speaker = None
    torch = None
    completed: dict[str, np.ndarray] = {}
    shard_count = math.ceil(len(resolved) / shard_size)
    for shard_index in range(shard_count):
        expected = resolved[shard_index * shard_size : (shard_index + 1) * shard_size]
        shard_path = shard_dir / f"embeddings-{shard_index:04d}-of-{shard_count:04d}.npz"
        cached: dict[str, np.ndarray] = {}
        if shard_path.is_file():
            cached = dict(_load_npz_cache(shard_path))
            if tuple(cached) != expected:
                raise ValueError(f"embedding shard path mismatch: {shard_path}")
        else:
            missing = [path for path in expected if path not in seed]
            vectors = {path: seed[path] for path in expected if path in seed}
            if missing:
                if speaker is None:
                    import torch as torch_module
                    import wespeaker

                    torch = torch_module
                    torch.set_num_threads(1)
                    speaker = wespeaker.load_model(model_name)
                    if callable(getattr(speaker, "set_device", None)):
                        speaker.set_device(device)
                    speaker.set_vad(False)

                def embed_one(path_value: str) -> tuple[str, np.ndarray]:
                    vector = speaker.extract_embedding(path_value)
                    if vector is None:
                        raise ValueError(f"no embedding: {path_value}")
                    array = vector.detach().cpu().numpy().astype(np.float32).reshape(-1)
                    norm = float(np.linalg.norm(array))
                    if not math.isfinite(norm) or norm <= 0:
                        raise ValueError(f"invalid embedding: {path_value}")
                    return path_value, array / norm

                with ThreadPoolExecutor(max_workers=workers) as executor:
                    for path_value, vector in executor.map(embed_one, missing):
                        vectors[path_value] = vector
            matrix = np.stack([vectors[path] for path in expected], axis=0)
            temp = shard_path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, paths=np.asarray(expected), embeddings=matrix)
            temp.replace(shard_path)
            cached = {path: matrix[index] for index, path in enumerate(expected)}
        completed.update(cached)
        print(
            f"embedding shards {shard_index + 1}/{shard_count} "
            f"audio {min((shard_index + 1) * shard_size, len(resolved))}/{len(resolved)}",
            flush=True,
        )
    return completed


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_inventory(shard_dir: Path) -> Mapping[str, object]:
    shards = sorted(Path(shard_dir).glob("embeddings-*.npz"))
    return {
        "count": len(shards),
        "size_bytes": sum(path.stat().st_size for path in shards),
        "index_sha256": hashlib.sha256(
            "\n".join(f"{path.name}:{path.stat().st_size}:{sha256_file(path)}" for path in shards).encode()
        ).hexdigest(),
    }
