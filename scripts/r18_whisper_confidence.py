"""Extract label-free Whisper confidence for already decoded transcripts.

The extractor teacher-forces each cached Whisper transcript through the same
local ``large-v3-turbo`` checkpoint.  This avoids a second autoregressive
decode while exposing token likelihood, entropy, margin, and no-speech
evidence.  Output is append-and-resume JSONL and binds every record to the
audio bytes and source transcript digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r15_whisper_probe import SIMPLIFIED_PROMPT, _load_wav_16k_mono


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _records(path: Path) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        item = json.loads(line)
        sample_id = str(item["id"])
        if sample_id in result:
            raise ValueError(f"duplicate source id: {sample_id}")
        result[sample_id] = item
    return result


def _ids(path: Path) -> list[str]:
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(values) != len(set(values)):
        raise ValueError("confidence ids contain duplicates")
    return values


def _existing(path: Path) -> set[str]:
    if not path.exists():
        return set()
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            values.append(str(json.loads(line)["id"]))
    if len(values) != len(set(values)):
        raise ValueError("confidence output contains duplicate IDs")
    return set(values)


def extract(args) -> int:
    import numpy as np
    import torch
    import whisper
    from whisper.decoding import DecodingOptions, DecodingTask

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    source = _records(args.source)
    ids = _ids(args.ids_file)
    missing = [sample_id for sample_id in ids if sample_id not in source]
    if missing:
        raise ValueError(f"confidence source missing IDs: {missing[:5]}")
    done = _existing(args.output)
    model = whisper.load_model(args.model, device="cpu")
    task = DecodingTask(
        model,
        DecodingOptions(
            language="zh",
            task="transcribe",
            without_timestamps=True,
            fp16=False,
            prompt=SIMPLIFIED_PROMPT,
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        for position, sample_id in enumerate(ids):
            if sample_id in done:
                continue
            item = source[sample_id]
            audio_path = Path(str(item["command_audio"]))
            audio_bytes = audio_path.read_bytes()
            text = str(item.get("text", ""))
            audio = _load_wav_16k_mono(audio_path)
            mel = whisper.log_mel_spectrogram(
                whisper.pad_or_trim(audio), n_mels=model.dims.n_mels
            )
            # Cached hypotheses are untrusted plain text.  A model can emit a
            # literal string such as ``<|hu|>``; for teacher forcing that must
            # be scored as text rather than reinterpreted as a control token.
            text_tokens = task.tokenizer.encode(text, disallowed_special=())
            sequence = [*task.initial_tokens, *text_tokens, task.tokenizer.eot]
            tokens = torch.tensor(sequence, dtype=torch.long).unsqueeze(0)
            started = time.perf_counter()
            with torch.no_grad():
                audio_features = model.encoder(mel.unsqueeze(0))
                logits = model.decoder(tokens[:, :-1], audio_features).float()
                log_probs = logits.log_softmax(dim=-1)
                probs = log_probs.exp()
                targets = tokens[:, 1:]
                target_log_probs = log_probs.gather(
                    -1, targets.unsqueeze(-1)
                ).squeeze(-1)
                top2 = probs.topk(2, dim=-1).values
                entropy = -(probs * log_probs).sum(dim=-1)
            start = len(task.initial_tokens) - 1
            end = start + len(text_tokens)
            token_log_probs = target_log_probs[0, start:end]
            token_top1 = top2[0, start:end, 0]
            token_margin = top2[0, start:end, 0] - top2[0, start:end, 1]
            token_entropy = entropy[0, start:end]
            if len(text_tokens):
                values = token_log_probs.numpy()
                features = {
                    "avg_logprob": float(token_log_probs.mean()),
                    "min_logprob": float(token_log_probs.min()),
                    "q10_logprob": float(np.quantile(values, 0.10)),
                    "top1_mean": float(token_top1.mean()),
                    "top1_min": float(token_top1.min()),
                    "margin_mean": float(token_margin.mean()),
                    "entropy_mean": float(token_entropy.mean()),
                    "low_conf_ratio": float((token_top1 < 0.5).float().mean()),
                }
            else:
                features = {
                    "avg_logprob": -20.0,
                    "min_logprob": -20.0,
                    "q10_logprob": -20.0,
                    "top1_mean": 0.0,
                    "top1_min": 0.0,
                    "margin_mean": 0.0,
                    "entropy_mean": 20.0,
                    "low_conf_ratio": 1.0,
                }
            no_speech = float(
                probs[0, task.sot_index, task.tokenizer.no_speech]
            )
            eot_position = len(sequence) - 2
            record = {
                "id": sample_id,
                "audio_sha256": _sha_bytes(audio_bytes),
                "text_sha256": _sha_bytes(text.encode("utf-8")),
                "model": f"whisper-{args.model}",
                "recipe": "teacher_forced_zh_transcribe_simplified_prompt_v1",
                "token_count": len(text_tokens),
                "no_speech_prob": no_speech,
                "eot_logprob": float(target_log_probs[0, eot_position]),
                "compression_ratio": float(
                    len(text.encode("utf-8"))
                    / max(len(zlib.compress(text.encode("utf-8"))), 1)
                ),
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                **features,
            }
            if not all(
                isinstance(value, (int, float)) and math.isfinite(float(value))
                for key, value in record.items()
                if key
                not in {"id", "audio_sha256", "text_sha256", "model", "recipe"}
            ):
                raise ValueError(f"non-finite confidence record for {sample_id}")
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if args.progress_every and (position + 1) % args.progress_every == 0:
                print(
                    json.dumps(
                        {"completed": position + 1, "total": len(ids), "output": str(args.output)},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    print(json.dumps({"complete": len(ids), "output": str(args.output)}, ensure_ascii=False))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=50)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    return extract(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
