"""Zero-download local-TTS pilot generation for the R97 lightweight route."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


_SPLITS = ("train", "valid", "test")
_CONDITIONS = ("clean", "white_snr15", "pink_snr10", "echo", "overlap_sir5")
_ROOMS = ("客厅", "卧室", "书房", "厨房", "阳台")
_DEVICES = ("空调", "灯光", "窗帘", "电视", "新风")
_VALUES = ("十八度", "二十度", "二十二度", "百分之三十", "百分之六十")
_DIRECTIONS = ("向上", "向下", "向左", "向右")


@dataclass(frozen=True)
class PilotSpec:
    key: str
    split: str
    voice: str
    template_group: str
    target: str
    condition: str
    tts_rate: int


@dataclass(frozen=True)
class PilotSummary:
    root: Path
    metadata_path: Path
    report_path: Path
    row_count: int
    hours: float
    metadata_sha256: str


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _texts_for_split(split: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if split == "train":
        families = {
            "train_direct_open": lambda room, device: f"打开{room}的{device}",
            "train_direct_close": lambda room, device: f"关闭{room}的{device}",
            "train_polite_open": lambda room, device: f"请把{room}的{device}打开",
            "train_polite_close": lambda room, device: f"请把{room}的{device}关闭",
        }
        for family, render in families.items():
            rows.extend((family, render(room, device)) for room, device in itertools.product(_ROOMS, _DEVICES))
        rows.extend(
            ("train_set_value", f"把{room}空调设置到{value}")
            for room, value in itertools.product(_ROOMS, _VALUES[:4])
        )
    elif split == "valid":
        rows.extend(
            ("valid_request_toggle", f"麻烦将{room}{device}{action}")
            for room, device, action in itertools.product(_ROOMS[:4], _DEVICES[:2], ("开启", "关掉"))
        )
        rows.extend(
            ("valid_adjust_direction", f"我想让{room}窗帘{direction}一点")
            for room, direction in itertools.product(_ROOMS[:4], _DIRECTIONS)
        )
        rows.extend(
            ("valid_set_value", f"麻烦将{room}空调调到{value}")
            for room, value in itertools.product(_ROOMS[:2], _VALUES[:4])
        )
    elif split == "test":
        rows.extend(
            ("test_help_toggle", f"帮我把{room}{device}{action}")
            for room, device, action in itertools.product(_ROOMS[:4], _DEVICES[2:4], ("开起来", "停掉"))
        )
        rows.extend(
            ("test_direction", f"{room}的窗帘给我{direction}调整")
            for room, direction in itertools.product(_ROOMS[:4], _DIRECTIONS)
        )
        rows.extend(
            ("test_set_value", f"我需要{room}空调变成{value}")
            for room, value in itertools.product(_ROOMS[:2], _VALUES[:4])
        )
    else:
        raise ValueError(f"unknown split: {split}")
    return rows


def build_pilot_specs(config: Mapping[str, Any]) -> tuple[PilotSpec, ...]:
    """Build exactly 200 deterministic, voice/template-disjoint specifications."""
    if config.get("schema_version") != "r97_lightweight_pilot_v1":
        raise ValueError("unsupported lightweight pilot schema")
    if config.get("policy", {}).get("network_downloads") != "forbidden":
        raise ValueError("network downloads must remain forbidden")
    if tuple(config.get("conditions", ())) != _CONDITIONS:
        raise ValueError("pilot conditions changed")
    voices = config.get("voices")
    counts = config.get("row_counts")
    rates = config.get("audio", {}).get("tts_rates")
    if not isinstance(voices, dict) or not isinstance(counts, dict) or not isinstance(rates, list):
        raise ValueError("pilot voices, counts or rates are missing")
    all_voices = [voice for split in _SPLITS for voice in voices[split]]
    if len(all_voices) != len(set(all_voices)):
        raise ValueError("voices cross pilot splits")

    specs: list[PilotSpec] = []
    seed = int(config["seed"])
    for split in _SPLITS:
        desired = int(counts[split])
        text_rows = _texts_for_split(split)
        if len(text_rows) != desired:
            raise AssertionError(f"{split} template count is {len(text_rows)}, expected {desired}")
        if len({text for _, text in text_rows}) != desired:
            raise AssertionError(f"{split} contains duplicate text")
        for index, (family, target) in enumerate(text_rows):
            voice = voices[split][index % len(voices[split])]
            condition = _CONDITIONS[index % len(_CONDITIONS)]
            rate = int(rates[(index + seed) % len(rates)])
            specs.append(
                PilotSpec(
                    key=f"r97-{split}-{index:04d}",
                    split=split,
                    voice=voice,
                    template_group=family,
                    target=target,
                    condition=condition,
                    tts_rate=rate,
                )
            )
    if len(specs) != 200:
        raise AssertionError("pilot must contain exactly 200 rows")
    split_by_voice: dict[str, str] = {}
    split_by_template: dict[str, str] = {}
    for spec in specs:
        if split_by_voice.setdefault(spec.voice, spec.split) != spec.split:
            raise AssertionError("voice leakage")
        if split_by_template.setdefault(spec.template_group, spec.split) != spec.split:
            raise AssertionError("template leakage")
    return tuple(specs)


def _read_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getframerate() != 16000 or handle.getsampwidth() != 2:
            raise ValueError(f"noncanonical TTS WAV: {path}")
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-6:
        raise ValueError(f"empty TTS WAV: {path}")
    return samples, 16000


def _write_pcm16(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 0.98:
        samples = samples * (0.98 / peak)
    pcm = np.asarray(np.clip(samples, -1.0, 1.0) * 32767, dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _noise_like(samples: np.ndarray, *, pink: bool, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(samples.size)
    if pink and samples.size > 1:
        spectrum = np.fft.rfft(noise)
        frequencies = np.arange(spectrum.size, dtype=np.float64)
        frequencies[0] = 1.0
        spectrum /= np.sqrt(frequencies)
        noise = np.fft.irfft(spectrum, n=samples.size)
    rms = math.sqrt(float(np.mean(noise * noise)))
    return noise / max(rms, 1e-12)


def _mix_at_ratio(signal: np.ndarray, other: np.ndarray, ratio_db: float) -> np.ndarray:
    if other.size < signal.size:
        other = np.pad(other, (0, signal.size - other.size))
    other = other[: signal.size]
    signal_rms = math.sqrt(float(np.mean(signal * signal)))
    other_rms = math.sqrt(float(np.mean(other * other)))
    scale = signal_rms / max(other_rms, 1e-12) / (10 ** (ratio_db / 20))
    return signal + other * scale


def apply_condition(
    samples: np.ndarray,
    condition: str,
    *,
    rng: np.random.Generator,
    distractor: np.ndarray | None = None,
) -> np.ndarray:
    if condition == "clean":
        return samples.copy()
    if condition in {"white_snr15", "pink_snr10"}:
        snr = 15.0 if condition == "white_snr15" else 10.0
        noise = _noise_like(samples, pink=condition.startswith("pink"), rng=rng)
        return _mix_at_ratio(samples, noise, snr)
    if condition == "echo":
        delay = 1280
        output = np.pad(samples, (0, delay))
        output[delay:] += samples * 0.35
        return output
    if condition == "overlap_sir5":
        if distractor is None:
            raise ValueError("overlap condition requires a distractor")
        return _mix_at_ratio(samples, distractor, 5.0)
    raise ValueError(f"unknown condition: {condition}")


def _synthesize(spec: PilotSpec, aiff_path: Path, wav_path: Path) -> None:
    subprocess.run(
        ("say", "-v", spec.voice, "-r", str(spec.tts_rate), "-o", str(aiff_path), spec.target),
        check=True,
    )
    subprocess.run(
        ("afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff_path), str(wav_path)),
        check=True,
    )


def generate_pilot(config_path: Path, output_root: Path) -> PilotSummary:
    config_path = Path(config_path)
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    specs = build_pilot_specs(config)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}-stage-", dir=output_root.parent))
    try:
        clean_root = stage / "clean"
        audio_root = stage / "audio"
        clean_root.mkdir()
        audio_root.mkdir()
        clean_samples: dict[str, np.ndarray] = {}
        durations: dict[str, float] = {}
        for spec in specs:
            aiff_path = clean_root / f"{spec.key}.aiff"
            wav_path = clean_root / f"{spec.key}.wav"
            _synthesize(spec, aiff_path, wav_path)
            samples, sample_rate = _read_pcm16(wav_path)
            clean_samples[spec.key] = samples
            durations[spec.key] = samples.size / sample_rate
            aiff_path.unlink()

        metadata_rows: list[dict[str, Any]] = []
        by_split = {split: [spec for spec in specs if spec.split == split] for split in _SPLITS}
        for index, spec in enumerate(specs):
            peers = by_split[spec.split]
            distractor_spec = peers[(peers.index(spec) + 1) % len(peers)]
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{config['seed']}\0{spec.key}".encode()).digest()[:8], "big"))
            output = apply_condition(
                clean_samples[spec.key],
                spec.condition,
                rng=rng,
                distractor=clean_samples[distractor_spec.key],
            )
            wav_path = audio_root / f"{spec.key}.wav"
            _write_pcm16(wav_path, output)
            verified, sample_rate = _read_pcm16(wav_path)
            normalized_target = unicodedata.normalize("NFKC", spec.target).strip()
            metadata_rows.append(
                {
                    "key": spec.key,
                    "split": spec.split,
                    "source": str((output_root / "audio" / wav_path.name).resolve(strict=False)),
                    "target": normalized_target,
                    "dataset": "independent_command_synthetic",
                    "speaker_id": f"macos-{spec.voice}",
                    "template_group": spec.template_group,
                    "parent_id": spec.key,
                    "augmentation_id": spec.condition,
                    "sampling_class": "command" if spec.condition == "clean" else "hard",
                    "source_len": max(1, int(verified.size * 100 / sample_rate)),
                    "target_len": len(normalized_target),
                    "tts_rate": spec.tts_rate,
                    "source_sha256": _sha_file(wav_path),
                }
            )
        metadata_path = stage / "metadata.jsonl"
        metadata_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in metadata_rows),
            encoding="utf-8",
            newline="\n",
        )
        report_path = stage / "report.json"
        metadata_sha256 = _sha_file(metadata_path)
        report = {
            "schema_version": "r97_lightweight_pilot_artifact_v1",
            "run_id": config["run_id"],
            "config_sha256": _sha_file(config_path),
            "metadata_sha256": metadata_sha256,
            "row_count": len(metadata_rows),
            "split_counts": {split: sum(row["split"] == split for row in metadata_rows) for split in _SPLITS},
            "condition_counts": {
                condition: sum(row["augmentation_id"] == condition for row in metadata_rows)
                for condition in _CONDITIONS
            },
            "voice_counts": {
                split: len(set(row["speaker_id"] for row in metadata_rows if row["split"] == split))
                for split in _SPLITS
            },
            "hours": sum(row["source_len"] for row in metadata_rows) / 100 / 3600,
            "clean_source_hours": sum(durations.values()) / 3600,
            "network_downloads": False,
            "sealed_validation_accessed": False,
        }
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        shutil.rmtree(clean_root)
        os.replace(stage, output_root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return PilotSummary(
        root=output_root,
        metadata_path=output_root / "metadata.jsonl",
        report_path=output_root / "report.json",
        row_count=200,
        hours=report["hours"],
        metadata_sha256=metadata_sha256,
    )
