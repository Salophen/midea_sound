"""Low-resource Qwen3-ASR ONNX capacity probe for the frozen R23 protocol.

The decoder processes one utterance at a time, defaults to two CPU threads,
and writes resumable JSONL.  It only probes train-core IDs selected before the
model is decoded; it never reads the locked development labels or validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.data import load_dataset
from xh202615.metrics import cer_stats


ACTIONS = ("r3", "primary", "energy", "tse", "sensevoice", "whisper")
TARGET_SAMPLE_RATE = 16_000
MIN_ORACLE_GAIN_CHARS = 8
MIN_IMPROVED_ROWS = 4
MODEL_FILES = {
    "conv_frontend": ("conv_frontend.onnx",),
    "encoder": ("encoder.int8.onnx", "encoder.onnx"),
    "decoder": ("decoder.int8.onnx", "decoder.onnx"),
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _selection_ids(selection: dict[str, object]) -> tuple[str, ...]:
    if "ids" in selection:
        ids = tuple(str(value) for value in selection["ids"])
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("selection IDs must be nonempty and unique")
        return ids
    hard = tuple(str(value) for value in selection["hard_ids"])
    controls = tuple(str(value) for value in selection.get("control_ids", []))
    ids = hard + controls
    if not hard or len(ids) != len(set(ids)):
        raise ValueError("selection IDs must be nonempty and unique")
    return ids


def prepare_core(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.dev_manifest.read_text(encoding="utf-8"))
    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    ids = tuple(sorted(labels, key=lambda value: (len(value), value)))
    roles = manifest["roles_by_id"]
    invalid = [sample_id for sample_id in ids if roles.get(sample_id) != "train_core"]
    if invalid:
        raise ValueError(f"labels contain non-core IDs: {invalid[:10]}")
    payload = {
        "artifact_kind": "r31_qwen3_train_core_decode_selection",
        "schema_version": "v1",
        "ids": ids,
        "row_count": len(ids),
        "provenance": {
            "dev_manifest_sha256": _sha(args.dev_manifest),
            "train_core_labels_sha256": _sha(args.train_core_labels),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"row_count": len(ids)}, sort_keys=True))
    return 0


def _find_one(root: Path, names: tuple[str, ...], label: str) -> Path:
    matches = sorted(
        path.resolve()
        for name in names
        for path in root.rglob(name)
        if path.is_file()
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one {label} under {root}; found {len(matches)}: {matches}"
        )
    return matches[0]


def resolve_model(model_dir: Path) -> dict[str, Path]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {model_dir}")
    paths = {
        label: _find_one(model_dir, names, label)
        for label, names in MODEL_FILES.items()
    }
    tokenizer_candidates = sorted(
        path.parent.resolve()
        for path in model_dir.rglob("tokenizer_config.json")
        if (path.parent / "vocab.json").is_file()
        and (path.parent / "merges.txt").is_file()
    )
    if len(tokenizer_candidates) != 1:
        raise FileNotFoundError(
            "expected exactly one tokenizer directory containing "
            f"tokenizer_config.json, vocab.json, and merges.txt; found {tokenizer_candidates}"
        )
    paths["tokenizer"] = tokenizer_candidates[0]
    return paths


def _load_audio(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    signal = np.mean(audio, axis=1, dtype=np.float32)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        signal = resample_poly(
            signal,
            TARGET_SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError(f"invalid audio: {path}")
    return np.ascontiguousarray(signal, dtype=np.float32)


def _existing_rows(output: Path, requested_ids: set[str]) -> dict[str, dict[str, object]]:
    if not output.exists():
        return {}
    rows = _read_jsonl(output)
    indexed = {str(row["id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"decode output contains duplicate IDs: {output}")
    unexpected = sorted(set(indexed) - requested_ids)
    if unexpected:
        raise ValueError(f"decode output contains unexpected IDs: {unexpected}")
    return indexed


def decode(args: argparse.Namespace) -> int:
    if not 1 <= args.num_threads <= 2:
        raise ValueError("num_threads must be 1 or 2 for this low-resource probe")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("temperature must be positive and top_p must be in (0, 1]")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    ids = _selection_ids(selection)
    requested = set(ids)
    samples = {
        str(sample.id): sample
        for sample in load_dataset(args.dataset_root, ("pos", "neg"))
    }
    missing = sorted(requested - set(samples))
    if missing:
        raise ValueError(f"probe IDs missing from dataset: {missing}")
    completed = _existing_rows(args.output, requested)
    model = resolve_model(args.model_dir)

    hotwords = args.hotwords
    hotword_provenance = None
    if args.hotwords_file is not None:
        tokens = args.hotwords_file.read_text(encoding="utf-8-sig").split()
        if not tokens:
            raise ValueError("hotwords file is empty")
        hotwords = ",".join(tokens)
        hotword_provenance = {
            "path": str(args.hotwords_file),
            "sha256": _sha(args.hotwords_file),
            "token_count": len(tokens),
        }

    import sherpa_onnx

    recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(model["conv_frontend"]),
        encoder=str(model["encoder"]),
        decoder=str(model["decoder"]),
        tokenizer=str(model["tokenizer"]),
        num_threads=args.num_threads,
        provider="cpu",
        max_total_len=args.max_total_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        hotwords=hotwords,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    recipe = {
        "family": "qwen3_asr_0.6b_int8_sherpa_onnx",
        "num_threads": args.num_threads,
        "max_total_len": args.max_total_len,
        "max_new_tokens": args.max_new_tokens,
        "hotwords": hotwords,
        "hotwords_file": hotword_provenance,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }
    with args.output.open("a", encoding="utf-8", newline="\n") as handle:
        for position, sample_id in enumerate(ids, start=1):
            if sample_id in completed:
                continue
            sample = samples[sample_id]
            signal = _load_audio(sample.command_audio)
            started = time.perf_counter()
            stream = recognizer.create_stream()
            stream.accept_waveform(TARGET_SAMPLE_RATE, signal)
            recognizer.decode_stream(stream)
            latency_ms = (time.perf_counter() - started) * 1000.0
            row = {
                "id": sample_id,
                "text": str(stream.result.text),
                "latency_ms": latency_ms,
                "audio_sha256": _sha(sample.command_audio),
                "recipe": recipe,
            }
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            print(
                json.dumps(
                    {
                        "completed": position,
                        "total": len(ids),
                        "id": sample_id,
                        "latency_ms": round(latency_ms, 1),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
    return 0


def evaluate(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise FileExistsError(args.output)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    ids = _selection_ids(selection)
    hard_ids = {str(value) for value in selection["hard_ids"]}
    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    canonical_rows = _read_jsonl(args.canonical_input_jsonl)
    canonical = {str(row["id"]): row for row in canonical_rows}
    decoded_rows = _read_jsonl(args.decode_output)
    decoded = {str(row["id"]): str(row.get("text", "")) for row in decoded_rows}
    if len(decoded) != len(decoded_rows) or set(decoded) != set(ids):
        raise ValueError("Qwen decode must exactly cover unique selected IDs")
    missing = sorted(set(ids) - set(canonical))
    if missing:
        raise ValueError(f"selected IDs missing from canonical input: {missing}")
    if any(sample_id not in labels or labels[sample_id] is None for sample_id in ids):
        raise ValueError("probe IDs must be positive train-core rows")

    existing_errors = qwen_errors = combined_errors = ref_chars = 0
    hard_improved = hard_equal = hard_worse = control_regressed = 0
    details = []
    for sample_id in ids:
        label = str(labels[sample_id])
        row = canonical[sample_id]
        old = min(
            cer_stats(label, str(row.get(f"{action}_text", ""))).errors
            for action in ACTIONS
        )
        new = cer_stats(label, decoded[sample_id]).errors
        is_hard = sample_id in hard_ids
        if is_hard:
            existing_errors += old
            qwen_errors += new
            combined_errors += min(old, new)
            ref_chars += cer_stats(label, "").ref_chars
            hard_improved += int(new < old)
            hard_equal += int(new == old)
            hard_worse += int(new > old)
        else:
            control_regressed += int(new > old)
        details.append(
            {
                "id": sample_id,
                "hard": is_hard,
                "existing_oracle_errors": old,
                "qwen_errors": new,
                "expanded_oracle_errors": min(old, new),
            }
        )
    gain = existing_errors - combined_errors
    proceed = gain >= MIN_ORACLE_GAIN_CHARS and hard_improved >= MIN_IMPROVED_ROWS
    payload = {
        "artifact_kind": "r31_qwen3_onnx_capacity_probe_evaluation",
        "schema_version": "v1",
        "decision": "PROCEED" if proceed else "REJECT",
        "promotion_gate": {
            "min_oracle_gain_chars": MIN_ORACLE_GAIN_CHARS,
            "min_improved_rows": MIN_IMPROVED_ROWS,
        },
        "hard_row_count": len(hard_ids),
        "control_row_count": len(ids) - len(hard_ids),
        "hard_ref_chars": ref_chars,
        "existing_oracle_errors": existing_errors,
        "qwen_errors": qwen_errors,
        "expanded_oracle_errors": combined_errors,
        "oracle_gain_chars": gain,
        "hard_improved": hard_improved,
        "hard_equal": hard_equal,
        "hard_worse": hard_worse,
        "control_regressed": control_regressed,
        "details": details,
        "provenance": {
            "selection_sha256": _sha(args.selection),
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "decode_sha256": _sha(args.decode_output),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "decision",
                    "oracle_gain_chars",
                    "hard_improved",
                    "hard_equal",
                    "hard_worse",
                    "control_regressed",
                )
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-core")
    prepare.add_argument("--dev-manifest", type=Path, required=True)
    prepare.add_argument("--train-core-labels", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(func=prepare_core)

    runner = sub.add_parser("decode")
    runner.add_argument("--model-dir", type=Path, required=True)
    runner.add_argument("--selection", type=Path, required=True)
    runner.add_argument("--dataset-root", type=Path, required=True)
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--num-threads", type=int, default=2)
    runner.add_argument("--max-total-len", type=int, default=512)
    runner.add_argument("--max-new-tokens", type=int, default=128)
    runner.add_argument("--temperature", type=float, default=1e-6)
    runner.add_argument("--top-p", type=float, default=0.8)
    runner.add_argument("--seed", type=int, default=42)
    hotword_group = runner.add_mutually_exclusive_group()
    hotword_group.add_argument("--hotwords", default="")
    hotword_group.add_argument("--hotwords-file", type=Path)
    runner.set_defaults(func=decode)

    score = sub.add_parser("evaluate")
    score.add_argument("--selection", type=Path, required=True)
    score.add_argument("--train-core-labels", type=Path, required=True)
    score.add_argument("--canonical-input-jsonl", type=Path, required=True)
    score.add_argument("--decode-output", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(func=evaluate)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
