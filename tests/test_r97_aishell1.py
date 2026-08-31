from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from xh202615.r97_aishell1 import prepare_aishell1_metadata


def _write_wav(path: Path, *, sample_rate: int = 16000, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\0\0" * sample_rate * channels)


def _corpus(tmp_path: Path) -> Path:
    root = tmp_path / "data_aishell"
    transcript_rows = []
    for index, split in enumerate(("train", "dev", "test"), start=2):
        speaker = f"S{index:04d}"
        key = f"BAC009{speaker}W0001"
        _write_wav(root / "wav" / split / speaker / f"{key}.wav")
        transcript_rows.append(f"{key} 打 开 空 调\n")
    transcript = root / "transcript/aishell_transcript_v0.8.txt"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("".join(transcript_rows), encoding="utf-8")
    return root


def test_aishell_adapter_emits_strict_10ms_lengths_and_speaker_ids(tmp_path: Path) -> None:
    summary = prepare_aishell1_metadata(_corpus(tmp_path), tmp_path / "metadata")
    assert summary.row_count == 3
    assert summary.speaker_count == 3
    rows = [json.loads(line) for line in summary.metadata_path.read_text().splitlines()]
    assert {row["source_len"] for row in rows} == {100}
    assert {row["target"] for row in rows} == {"打开空调"}
    assert {row["sampling_class"] for row in rows} == {"general"}
    assert len({row["speaker_id"] for row in rows}) == 3
    report = json.loads(summary.report_path.read_text())
    assert report["origin_split_rows"] == {"dev": 1, "test": 1, "train": 1}
    assert report["audio_contract"]["sample_rate"] == 16000


def test_aishell_adapter_rejects_noncanonical_audio(tmp_path: Path) -> None:
    root = _corpus(tmp_path)
    bad = next((root / "wav/train").rglob("*.wav"))
    _write_wav(bad, sample_rate=8000)
    with pytest.raises(ValueError, match="16 kHz mono PCM16"):
        prepare_aishell1_metadata(root, tmp_path / "metadata")


def test_aishell_adapter_is_immutable(tmp_path: Path) -> None:
    root = _corpus(tmp_path)
    output = tmp_path / "metadata"
    prepare_aishell1_metadata(root, output)
    with pytest.raises(FileExistsError):
        prepare_aishell1_metadata(root, output)
