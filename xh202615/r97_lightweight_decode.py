"""Local-only ASR decoding for the R97 lightweight synthetic pilot."""

from __future__ import annotations

import hashlib
import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from .text import clean_asr_text


_METADATA_KEYS = frozenset(
    {
        "key", "split", "source", "target", "dataset", "speaker_id", "template_group",
        "parent_id", "augmentation_id", "sampling_class", "source_len", "target_len",
        "tts_rate", "source_sha256",
    }
)


@dataclass(frozen=True)
class PilotDecodeSummary:
    output_path: Path
    backend: str
    row_count: int
    empty_count: int
    output_sha256: str
    total_latency_ms: float


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pilot_metadata(path: Path) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        raw = json.loads(line)
        if not isinstance(raw, dict) or frozenset(raw) != _METADATA_KEYS:
            raise ValueError(f"invalid pilot metadata at {path}:{line_number}")
        key = raw["key"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"duplicate pilot key at {path}:{line_number}")
        seen.add(key)
        source = Path(raw["source"])
        if not source.is_file() or _sha_file(source) != raw["source_sha256"]:
            raise ValueError(f"pilot audio digest mismatch for {key}")
        rows.append(raw)
    if len(rows) != 200:
        raise ValueError(f"pilot metadata must contain 200 rows, found {len(rows)}")
    return tuple(rows)


def _load_audio(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getframerate() != 16000 or handle.getsampwidth() != 2:
            raise ValueError(f"noncanonical pilot WAV: {path}")
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def _seaco_decoder(model_dir: Path) -> tuple[Callable[[Path], str], Mapping[str, Any]]:
    from funasr import AutoModel

    model_dir = model_dir.resolve(strict=True)
    model_file = model_dir / "model.pt"
    model = AutoModel(model=str(model_dir), device="cpu", disable_update=True)

    def decode(path: Path) -> str:
        result = model.generate(input=str(path), batch_size_s=30)
        text = "".join(str(item.get("text", "")) for item in result if isinstance(item, dict))
        return clean_asr_text(text)

    return decode, {
        "family": "seaco_paraformer",
        "model_sha256": _sha_file(model_file),
        "device": "cpu",
    }


def _firered_decoder(model_dir: Path) -> tuple[Callable[[Path], str], Mapping[str, Any]]:
    import sherpa_onnx

    model_dir = model_dir.resolve(strict=True)
    model_files = list(model_dir.rglob("model.int8.onnx"))
    token_files = list(model_dir.rglob("tokens.txt"))
    if len(model_files) != 1 or len(token_files) != 1:
        raise ValueError("FireRed directory must contain one model.int8.onnx and tokens.txt")
    model_path, tokens_path = model_files[0], token_files[0]
    recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(
        model=str(model_path), tokens=str(tokens_path), num_threads=2,
        decoding_method="greedy_search", debug=False, provider="cpu",
    )

    def decode(path: Path) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, _load_audio(path))
        recognizer.decode_stream(stream)
        return clean_asr_text(str(stream.result.text))

    return decode, {
        "family": "fire_red_asr2_ctc_zh_en_int8",
        "model_sha256": _sha_file(model_path),
        "tokens_sha256": _sha_file(tokens_path),
        "device": "cpu",
        "num_threads": 2,
    }


def _nano_decoder(model_dir: Path) -> tuple[Callable[[Path], str], Mapping[str, Any]]:
    import sherpa_onnx

    model_dir = model_dir.resolve(strict=True)
    required = {name: list(model_dir.rglob(name)) for name in (
        "encoder_adaptor.int8.onnx", "llm.int8.onnx", "embedding.int8.onnx"
    )}
    if any(len(paths) != 1 for paths in required.values()):
        raise ValueError("FunASR Nano directory has incomplete model files")
    tokenizers = [path.parent for path in model_dir.rglob("tokenizer.json")]
    if len(tokenizers) != 1:
        raise ValueError("FunASR Nano directory must contain one tokenizer.json")
    recognizer = sherpa_onnx.OfflineRecognizer.from_funasr_nano(
        encoder_adaptor=str(required["encoder_adaptor.int8.onnx"][0]),
        llm=str(required["llm.int8.onnx"][0]),
        embedding=str(required["embedding.int8.onnx"][0]),
        tokenizer=str(tokenizers[0]), num_threads=1, decoding_method="greedy_search",
        debug=False, provider="cpu", system_prompt="You are a helpful assistant.",
        user_prompt="语音转写:", max_new_tokens=64, temperature=1e-6, top_p=0.8,
        seed=42, language="zh", itn=True, hotwords="",
    )

    def decode(path: Path) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, _load_audio(path))
        recognizer.decode_stream(stream)
        return clean_asr_text(str(stream.result.text))

    recipe: dict[str, Any] = {
        "family": "funasr_nano_int8_2025_12_30", "device": "cpu", "num_threads": 1,
        "tokenizer_sha256": _sha_file(tokenizers[0] / "tokenizer.json"),
    }
    recipe.update({f"{name}_sha256": _sha_file(paths[0]) for name, paths in required.items()})
    return decode, recipe


def decode_pilot(metadata_path: Path, output_path: Path, *, backend: str, model_dir: Path) -> PilotDecodeSummary:
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    rows = load_pilot_metadata(metadata_path)
    factories = {"seaco": _seaco_decoder, "firered": _firered_decoder, "nano": _nano_decoder}
    if backend not in factories:
        raise ValueError(f"unsupported pilot backend: {backend}")
    decode, recipe = factories[backend](Path(model_dir))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, Any]] = []
    total_latency = 0.0
    for position, row in enumerate(rows, start=1):
        started = time.perf_counter()
        text = decode(Path(row["source"]))
        latency = (time.perf_counter() - started) * 1000
        total_latency += latency
        output_rows.append(
            {
                "key": row["key"], "split": row["split"], "text": text,
                "latency_ms": latency, "audio_sha256": row["source_sha256"], "recipe": recipe,
            }
        )
        if position % 25 == 0:
            print(json.dumps({"backend": backend, "completed": position, "total": len(rows)}, ensure_ascii=False), flush=True)
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8", newline="\n",
    )
    return PilotDecodeSummary(
        output_path=output_path,
        backend=backend,
        row_count=len(output_rows),
        empty_count=sum(not row["text"] for row in output_rows),
        output_sha256=_sha_file(output_path),
        total_latency_ms=total_latency,
    )
