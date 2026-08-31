"""Convert an extracted official AISHELL-1 corpus into R97 public metadata."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_SPEAKER_RE = re.compile(r"S\d{4}")
_ORIGIN_SPLITS = ("train", "dev", "test")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_transcripts(path: Path) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"invalid AISHELL transcript at {path}:{line_number}")
        key, raw_target = parts
        target = unicodedata.normalize("NFKC", raw_target).replace(" ", "").strip()
        if not target or key in transcripts:
            raise ValueError(f"empty or duplicate AISHELL transcript at {path}:{line_number}")
        transcripts[key] = target
    if not transcripts:
        raise ValueError("AISHELL transcript file is empty")
    return transcripts


def _wav_metadata(path: Path) -> tuple[int, float]:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_rate = handle.getframerate()
            frame_count = handle.getnframes()
            sample_width = handle.getsampwidth()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"invalid WAV file: {path}") from exc
    if channels != 1 or sample_rate != 16000 or sample_width != 2 or frame_count <= 0:
        raise ValueError(f"AISHELL WAV must be 16 kHz mono PCM16: {path}")
    duration = frame_count / sample_rate
    source_len = max(1, int(duration * 1000 / 10))
    return source_len, duration


@dataclass(frozen=True)
class Aishell1MetadataSummary:
    metadata_path: Path
    report_path: Path
    row_count: int
    speaker_count: int
    hours: float
    metadata_sha256: str


def prepare_aishell1_metadata(corpus_root: Path, output_root: Path) -> Aishell1MetadataSummary:
    """Validate the extracted corpus and publish immutable R97 source metadata."""
    corpus_root = Path(corpus_root).resolve(strict=True)
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    transcript_path = corpus_root / "transcript/aishell_transcript_v0.8.txt"
    wav_root = corpus_root / "wav"
    if not transcript_path.is_file() or not wav_root.is_dir():
        raise ValueError("AISHELL corpus_root must contain transcript/ and wav/")
    transcripts = _load_transcripts(transcript_path)

    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    speakers: set[str] = set()
    split_counts: Counter[str] = Counter()
    split_hours: Counter[str] = Counter()
    for origin_split in _ORIGIN_SPLITS:
        split_root = wav_root / origin_split
        if not split_root.is_dir():
            raise ValueError(f"missing AISHELL origin split: {origin_split}")
        for source in sorted(split_root.rglob("*.wav")):
            key = source.stem
            if key in seen_keys:
                raise ValueError(f"duplicate AISHELL utterance key: {key}")
            seen_keys.add(key)
            target = transcripts.get(key)
            if target is None:
                raise ValueError(f"AISHELL WAV has no transcript: {key}")
            speaker_matches = [part for part in source.parts if _SPEAKER_RE.fullmatch(part)]
            if len(speaker_matches) != 1:
                raise ValueError(f"cannot determine one AISHELL speaker for {source}")
            speaker = speaker_matches[0]
            source_len, duration = _wav_metadata(source)
            speakers.add(speaker)
            split_counts[origin_split] += 1
            split_hours[origin_split] += duration / 3600
            rows.append(
                {
                    "key": f"aishell1-{key}",
                    "source": str(source.resolve(strict=True)),
                    "target": target,
                    "dataset": "aishell_1",
                    "speaker_id": f"aishell1-{speaker}",
                    "template_group": f"general-aishell1-{key}",
                    "parent_id": f"aishell1-{key}",
                    "augmentation_id": "original",
                    "sampling_class": "general",
                    "source_len": source_len,
                    "target_len": len(target),
                }
            )
    missing_audio = sorted(set(transcripts) - seen_keys)
    if missing_audio:
        raise ValueError(f"AISHELL transcripts without WAV files: {len(missing_audio)}")
    if not rows:
        raise ValueError("AISHELL corpus contains no WAV files")

    output_root.mkdir(parents=True, exist_ok=False)
    metadata_path = output_root / "public_metadata.jsonl"
    metadata_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    report_path = output_root / "adapter_report.json"
    metadata_sha256 = _sha_file(metadata_path)
    report = {
        "schema_version": "r97_aishell1_adapter_v1",
        "dataset": "aishell_1",
        "source_url": "https://www.openslr.org/33/",
        "license": "Apache-2.0",
        "corpus_root": str(corpus_root),
        "transcript_sha256": _sha_file(transcript_path),
        "metadata_sha256": metadata_sha256,
        "row_count": len(rows),
        "speaker_count": len(speakers),
        "hours": sum(split_hours.values()),
        "origin_split_rows": dict(sorted(split_counts.items())),
        "origin_split_hours": dict(sorted(split_hours.items())),
        "audio_contract": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},
        "source_len_definition": "floor(duration_seconds * 100)",
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return Aishell1MetadataSummary(
        metadata_path=metadata_path,
        report_path=report_path,
        row_count=len(rows),
        speaker_count=len(speakers),
        hours=sum(split_hours.values()),
        metadata_sha256=metadata_sha256,
    )
