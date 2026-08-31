"""Deterministic MAGICDATA + RIRS_NOISES ASR robustness pilot."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from .metrics import cer_stats
from .text import clean_asr_text, normalize_text


SCHEMA_VERSION = "magicdata_rirs_asr_pilot_v1"


def condition_names(snr_db: float) -> tuple[str, str, str, str]:
    rendered = f"{float(snr_db):g}db"
    return ("clean", "reverb", f"noise_{rendered}", f"reverb_noise_{rendered}")


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def select_magicdata_rows(
    manifest_path: Path, *, per_speaker: int = 10
) -> tuple[dict[str, str], ...]:
    if per_speaker <= 0:
        raise ValueError("per_speaker must be positive")
    with Path(manifest_path).open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["experiment_split"] == "public_test"
            and row["command_like_candidate"].lower() == "true"
        ]
    by_speaker: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_speaker.setdefault(row["speaker_id"], []).append(row)
    selected = []
    for speaker, speaker_rows in sorted(by_speaker.items()):
        ordered = sorted(
            speaker_rows,
            key=lambda row: (
                stable_hash(f"{SCHEMA_VERSION}:{row['utterance_id']}"),
                row["utterance_id"],
            ),
        )
        if len(ordered) < per_speaker:
            raise ValueError(f"not enough command-like public-test rows for {speaker}")
        selected.extend(ordered[:per_speaker])
    return tuple(selected)


def select_rirs_assets(
    manifest_path: Path, *, repo_root: Path
) -> Mapping[str, tuple[Path, ...]]:
    with Path(manifest_path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rirs = []
    for room_size in ("smallroom", "mediumroom", "largeroom"):
        candidates = [
            row
            for row in rows
            if row["asset_subtype"] == "simulated_rir"
            and row["room_size"] == room_size
            and row["direct_augmentation_ok"].lower() == "true"
        ]
        selected = min(candidates, key=lambda row: stable_hash(f"{SCHEMA_VERSION}:{row['path']}"))
        rirs.append((repo_root / selected["path"]).resolve(strict=True))
    noise_candidates = [
        row
        for row in rows
        if row["asset_subtype"] == "point_source_noise"
        and row["noise_class"] == "background"
        and row["direct_augmentation_ok"].lower() == "true"
    ]
    noises = sorted(
        noise_candidates,
        key=lambda row: (stable_hash(f"{SCHEMA_VERSION}:{row['path']}"), row["path"]),
    )[:3]
    if len(noises) != 3:
        raise ValueError("fewer than three suitable background noises")
    return {
        "rirs": tuple(rirs),
        "noises": tuple((repo_root / row["path"]).resolve(strict=True) for row in noises),
    }


def load_mono_16k(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if int(sample_rate) != 16000:
        raise ValueError(f"expected 16 kHz WAV: {path}")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError(f"invalid audio: {path}")
    return mono


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))


def apply_rir(audio: np.ndarray, rir: np.ndarray) -> np.ndarray:
    impulse = np.asarray(rir, dtype=np.float32)
    norm = float(np.linalg.norm(impulse))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("RIR has zero or invalid energy")
    reverberant = fftconvolve(audio, impulse / norm, mode="full").astype(np.float32)
    reverberant *= _rms(audio) / _rms(reverberant)
    return reverberant


def add_noise(audio: np.ndarray, noise: np.ndarray, *, snr_db: float, offset: int) -> np.ndarray:
    if noise.size == 0:
        raise ValueError("noise is empty")
    repeats = math.ceil((audio.size + offset) / noise.size) + 1
    tiled = np.tile(noise, repeats)
    segment = tiled[offset : offset + audio.size].astype(np.float32)
    segment -= float(np.mean(segment))
    scale = _rms(audio) / (_rms(segment) * (10.0 ** (snr_db / 20.0)))
    return (audio + segment * scale).astype(np.float32)


def peak_limit(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    maximum = float(np.max(np.abs(audio)))
    if maximum > peak:
        return (audio * (peak / maximum)).astype(np.float32)
    return audio.astype(np.float32)


def build_synthetic_pilot(
    rows: Sequence[Mapping[str, str]],
    *,
    repo_root: Path,
    assets: Mapping[str, Sequence[Path]],
    synthetic_root: Path,
    manifest_path: Path,
    snr_db: float = 10.0,
) -> tuple[dict[str, object], ...]:
    synthetic_root.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, object]] = []
    conditions = condition_names(snr_db)
    for index, row in enumerate(rows):
        source = (repo_root / row["path"]).resolve(strict=True)
        source_audio = load_mono_16k(source)
        rir_path = assets["rirs"][index % len(assets["rirs"])]
        noise_path = assets["noises"][index % len(assets["noises"])]
        rir = load_mono_16k(rir_path)
        noise = load_mono_16k(noise_path)
        offset = int(stable_hash(row["utterance_id"])[:8], 16) % noise.size
        reverberant = peak_limit(apply_rir(source_audio, rir))
        noisy = peak_limit(add_noise(source_audio, noise, snr_db=snr_db, offset=offset))
        reverb_noisy = peak_limit(add_noise(reverberant, noise, snr_db=snr_db, offset=offset))
        generated = {
            "reverb": reverberant,
            conditions[2]: noisy,
            conditions[3]: reverb_noisy,
        }
        paths: dict[str, Path] = {"clean": source}
        stem = Path(row["utterance_id"]).stem
        for condition, audio in generated.items():
            path = synthetic_root / condition / f"{stem}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp.wav")
            sf.write(str(temp), audio, 16000, subtype="PCM_16")
            temp.replace(path)
            paths[condition] = path.resolve(strict=True)
        for condition in conditions:
            output_rows.append(
                {
                    "key": f"{row['utterance_id']}:{condition}",
                    "utterance_id": row["utterance_id"],
                    "speaker_id": row["speaker_id"],
                    "condition": condition,
                    "audio_path": paths[condition].relative_to(repo_root).as_posix(),
                    "reference": row["transcript"],
                    "rir_path": "" if condition in {"clean", "noise_10db"} else rir_path.relative_to(repo_root).as_posix(),
                    "noise_path": "" if condition in {"clean", "reverb"} else noise_path.relative_to(repo_root).as_posix(),
                    "snr_db": "" if condition in {"clean", "reverb"} else snr_db,
                    "source_split": row["experiment_split"],
                }
            )
    temp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temp_manifest.parent.mkdir(parents=True, exist_ok=True)
    temp_manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    temp_manifest.replace(manifest_path)
    return tuple(output_rows)


def decode_rows(
    rows: Sequence[Mapping[str, object]], *, repo_root: Path, model_dir: Path
) -> tuple[dict[str, object], ...]:
    from funasr import AutoModel

    model_dir = model_dir.resolve(strict=True)
    model = AutoModel(model=str(model_dir), device="cpu", disable_update=True)
    decoded = []
    for index, row in enumerate(rows, start=1):
        path = repo_root / str(row["audio_path"])
        result = model.generate(input=str(path), batch_size_s=30)
        hypothesis = clean_asr_text(
            "".join(str(item.get("text", "")) for item in result if isinstance(item, dict))
        )
        stats = cer_stats(str(row["reference"]), hypothesis)
        decoded.append(
            {
                **row,
                "hypothesis": hypothesis,
                "reference_normalized": normalize_text(str(row["reference"])),
                "hypothesis_normalized": normalize_text(hypothesis),
                "errors": stats.errors,
                "reference_characters": stats.ref_chars,
                "sample_cer": stats.cer,
                "exact_match": stats.errors == 0,
            }
        )
        if index == 1 or index % 20 == 0 or index == len(rows):
            print(f"ASR {index}/{len(rows)}", flush=True)
    return tuple(decoded)


def summarize_decodes(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    by_condition: dict[str, dict[str, object]] = {}
    conditions = sorted({str(row["condition"]) for row in rows}, key=lambda value: (value != "clean", value != "reverb", value))
    for condition in conditions:
        subset = [row for row in rows if row["condition"] == condition]
        errors = sum(int(row["errors"]) for row in subset)
        characters = sum(int(row["reference_characters"]) for row in subset)
        by_condition[condition] = {
            "rows": len(subset),
            "cer": errors / characters if characters else float("nan"),
            "exact_match_rate": sum(bool(row["exact_match"]) for row in subset) / len(subset),
            "empty_rate": sum(not str(row["hypothesis_normalized"]) for row in subset) / len(subset),
        }
    clean_cer = float(by_condition["clean"]["cer"])
    for condition in conditions:
        if condition == "clean":
            continue
        by_condition[condition]["cer_delta_vs_clean"] = float(by_condition[condition]["cer"]) - clean_cer
    return {"by_condition": by_condition}
