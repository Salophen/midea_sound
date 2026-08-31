from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import r31_qwen3_onnx_probe as probe


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_resolve_model_accepts_int8_files(tmp_path: Path) -> None:
    model = tmp_path / "nested"
    model.mkdir()
    for name in (
        "conv_frontend.onnx",
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ):
        (model / name).write_bytes(b"test")

    resolved = probe.resolve_model(tmp_path)

    assert resolved["encoder"] == (model / "encoder.int8.onnx").resolve()
    assert resolved["decoder"] == (model / "decoder.int8.onnx").resolve()
    assert resolved["tokenizer"] == model.resolve()


def test_load_audio_resamples_and_downmixes(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    stereo = np.column_stack(
        [np.linspace(-0.5, 0.5, 800, dtype=np.float32)] * 2
    )
    sf.write(path, stereo, 8_000)

    signal = probe._load_audio(path)

    assert signal.dtype == np.float32
    assert signal.ndim == 1
    assert 1_590 <= signal.size <= 1_610


def test_evaluate_proceeds_on_hard_oracle_gain(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    labels = tmp_path / "labels.json"
    canonical = tmp_path / "canonical.jsonl"
    decoded = tmp_path / "decoded.jsonl"
    output = tmp_path / "result.json"
    selection.write_text(
        json.dumps(
            {
                "hard_ids": ["h1", "h2", "h3", "h4"],
                "control_ids": ["c1"],
            }
        ),
        encoding="utf-8",
    )
    labels.write_text(
        json.dumps(
            {
                "h1": "甲乙丙",
                "h2": "丁戊己",
                "h3": "庚辛壬",
                "h4": "癸子丑",
                "c1": "对",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    bad = "错误答"
    canonical_rows = []
    for sample_id in ("h1", "h2", "h3", "h4", "c1"):
        canonical_rows.append(
            {
                "id": sample_id,
                **{f"{action}_text": bad for action in probe.ACTIONS},
            }
        )
    _write_jsonl(canonical, canonical_rows)
    _write_jsonl(
        decoded,
        [
            {"id": "h1", "text": "甲乙丙"},
            {"id": "h2", "text": "丁戊己"},
            {"id": "h3", "text": "庚辛壬"},
            {"id": "h4", "text": "癸子丑"},
            {"id": "c1", "text": "对"},
        ],
    )

    args = type(
        "Args",
        (),
        {
            "selection": selection,
            "train_core_labels": labels,
            "canonical_input_jsonl": canonical,
            "decode_output": decoded,
            "output": output,
        },
    )()
    assert probe.evaluate(args) == 0
    result = json.loads(output.read_text(encoding="utf-8"))

    assert result["decision"] == "PROCEED"
    assert result["oracle_gain_chars"] >= probe.MIN_ORACLE_GAIN_CHARS
    assert result["hard_improved"] == 4
