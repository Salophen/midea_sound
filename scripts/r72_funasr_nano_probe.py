"""Low-resource FunASR Nano INT8 capacity probe against the current candidates."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r31_qwen3_onnx_probe import _existing_rows, _load_audio, _read_jsonl, _selection_ids
from scripts.r61_firered_ctc_probe import BASE_SOURCES, _inside
from xh202615.data import load_dataset
from xh202615.metrics import cer_stats


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(model_dir: Path):
    root = _inside(model_dir)
    names = ("encoder_adaptor.int8.onnx", "llm.int8.onnx", "embedding.int8.onnx")
    files = {}
    for name in names:
        matches = sorted(path.resolve() for path in root.rglob(name) if path.is_file())
        if len(matches) != 1:
            raise FileNotFoundError(f"expected exactly one {name} under {root}; found {len(matches)}")
        files[name] = matches[0]
    tokenizers = sorted(path.parent.resolve() for path in root.rglob("tokenizer.json") if path.is_file())
    if len(tokenizers) != 1:
        raise FileNotFoundError(f"expected exactly one tokenizer.json under {root}; found {len(tokenizers)}")
    return files, tokenizers[0]


def decode(args: argparse.Namespace) -> int:
    for value in vars(args).values():
        if isinstance(value, Path):
            _inside(value)
    if args.num_threads != 1:
        raise ValueError("R72 fixes num_threads=1 for low resource usage")
    if not 1 <= args.max_new_tokens <= 128:
        raise ValueError("max_new_tokens must be between 1 and 128")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    ids = _selection_ids(selection)
    requested = set(ids)
    samples = {str(item.id): item for item in load_dataset(args.dataset_root, ("pos", "neg"))}
    if requested - set(samples):
        raise ValueError("R72 selected IDs are missing from the dataset")
    completed = _existing_rows(args.output, requested)
    files, tokenizer = _resolve(args.model_dir)
    import sherpa_onnx
    base_recipe = {
        "family": "funasr_nano_int8_2025_12_30", "num_threads": 1,
        "max_new_tokens": args.max_new_tokens,
        **{name + "_sha256": _sha(path) for name, path in files.items()},
        "tokenizer_sha256": _sha(tokenizer / "tokenizer.json"),
    }
    batches = [(None, ids, "")]
    if args.fold_hotwords_manifest is not None:
        if args.atlas_rows is None:
            raise ValueError("--atlas-rows is required with --fold-hotwords-manifest")
        manifest = json.loads(args.fold_hotwords_manifest.read_text(encoding="utf-8"))
        hotwords_by_fold = {int(entry["fold"]): ",".join(str(value) for value in entry["hotwords"]) for entry in manifest["entries"]}
        fold_by_id = {str(row["id"]): int(row["fold"]) for row in _read_jsonl(args.atlas_rows)}
        if requested - set(fold_by_id) or set(hotwords_by_fold) != set(range(5)):
            raise ValueError("R72 fold metadata is incomplete")
        batches = [
            (fold, [sample_id for sample_id in ids if fold_by_id[sample_id] == fold], hotwords_by_fold[fold])
            for fold in range(5)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8", newline="\n") as handle:
        completed_count = len(completed)
        for fold, batch_ids, hotwords in batches:
            pending = [sample_id for sample_id in batch_ids if sample_id not in completed]
            if not pending:
                continue
            recognizer = sherpa_onnx.OfflineRecognizer.from_funasr_nano(
                encoder_adaptor=str(files["encoder_adaptor.int8.onnx"]), llm=str(files["llm.int8.onnx"]),
                embedding=str(files["embedding.int8.onnx"]), tokenizer=str(tokenizer), num_threads=1,
                decoding_method="greedy_search", debug=False, provider="cpu",
                system_prompt=args.system_prompt, user_prompt=args.user_prompt,
                max_new_tokens=args.max_new_tokens, temperature=1e-6, top_p=0.8, seed=42,
                language="zh", itn=True, hotwords=hotwords,
            )
            recipe = {
                **base_recipe, "fold": fold, "system_prompt": args.system_prompt,
                "user_prompt": args.user_prompt,
                "hotwords_sha256": hashlib.sha256(hotwords.encode("utf-8")).hexdigest(),
                "hotword_count": 0 if not hotwords else len(hotwords.split(",")),
            }
            for sample_id in pending:
                sample = samples[sample_id]
                signal = _load_audio(sample.command_audio)
                started = time.perf_counter()
                stream = recognizer.create_stream()
                stream.accept_waveform(16000, signal)
                recognizer.decode_stream(stream)
                latency = (time.perf_counter() - started) * 1000.0
                row = {
                    "id": sample_id, "text": str(stream.result.text), "latency_ms": latency,
                    "audio_sha256": _sha(sample.command_audio), "recipe": recipe,
                }
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                completed_count += 1
                print(json.dumps({"completed": completed_count, "total": len(ids), "id": sample_id, "fold": fold, "latency_ms": round(latency, 1)}, ensure_ascii=False), flush=True)
            recognizer = None
            gc.collect()
    return 0


def evaluate(args: argparse.Namespace) -> int:
    for value in vars(args).values():
        if isinstance(value, Path):
            _inside(value)
    if args.output.exists():
        raise FileExistsError(args.output)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    hard_ids = {str(value) for value in selection["hard_ids"]}
    ids = set(_selection_ids(selection))
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    canonical = {str(item["id"]): item for item in _read_jsonl(args.canonical_input_jsonl)}
    decoded = {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(args.decode_output)}
    views = {
        name: {str(item["id"]): str(item.get("text", "")) for item in _read_jsonl(path)}
        for name, path in (
            ("qwen_hot", args.qwen_hot), ("qwen_nohot", args.qwen_nohot),
            ("qwen_cap25", args.qwen_cap25), ("firered", args.firered),
            ("whisper_corrected", args.whisper_corrected),
        )
    }
    if set(decoded) != ids:
        raise ValueError("R72 decode must exactly cover selection IDs")
    base = expanded = funasr_errors = 0
    improved = equal = worse = 0
    details = []
    for sample_id in sorted(hard_ids, key=lambda value: (len(value), value)):
        ref = str(labels[sample_id])
        texts = [str(canonical[sample_id][f"{source}_text"]) for source in BASE_SOURCES]
        texts.extend(values[sample_id] for values in views.values())
        old = min(cer_stats(ref, text).errors for text in texts)
        new = cer_stats(ref, decoded[sample_id]).errors
        base += old
        expanded += min(old, new)
        funasr_errors += new
        improved += new < old
        equal += new == old
        worse += new > old
        details.append({"id": sample_id, "current_oracle_errors": old, "funasr_errors": new, "expanded_oracle_errors": min(old, new)})
    gain = base - expanded
    payload = {
        "artifact_kind": "r72_funasr_nano_capacity_probe", "schema_version": "v1",
        "decision": "PROCEED_TO_FULL_OOF" if gain >= 8 and improved >= 4 else "REJECT",
        "hard_rows": len(hard_ids), "current_oracle_errors": base,
        "funasr_errors": funasr_errors, "expanded_oracle_errors": expanded,
        "oracle_gain_chars": gain, "improved_rows": improved, "equal_rows": equal,
        "worse_rows": worse, "details": details,
        "provenance": {
            "selection_sha256": _sha(args.selection), "labels_sha256": _sha(args.labels),
            "decode_sha256": _sha(args.decode_output),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: payload[key] for key in ("decision", "oracle_gain_chars", "improved_rows", "equal_rows", "worse_rows")}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    decode_parser = sub.add_parser("decode")
    decode_parser.add_argument("--model-dir", type=Path, required=True)
    decode_parser.add_argument("--selection", type=Path, required=True)
    decode_parser.add_argument("--dataset-root", type=Path, required=True)
    decode_parser.add_argument("--output", type=Path, required=True)
    decode_parser.add_argument("--num-threads", type=int, default=1)
    decode_parser.add_argument("--max-new-tokens", type=int, default=64)
    decode_parser.add_argument("--fold-hotwords-manifest", type=Path)
    decode_parser.add_argument("--atlas-rows", type=Path)
    decode_parser.add_argument("--system-prompt", default="You are a helpful assistant.")
    decode_parser.add_argument("--user-prompt", default="语音转写:")
    decode_parser.set_defaults(func=decode)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--selection", type=Path, required=True)
    eval_parser.add_argument("--labels", type=Path, required=True)
    eval_parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    eval_parser.add_argument("--qwen-hot", type=Path, required=True)
    eval_parser.add_argument("--qwen-nohot", type=Path, required=True)
    eval_parser.add_argument("--qwen-cap25", type=Path, required=True)
    eval_parser.add_argument("--firered", type=Path, required=True)
    eval_parser.add_argument("--whisper-corrected", type=Path, required=True)
    eval_parser.add_argument("--decode-output", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.set_defaults(func=evaluate)
    return parser.parse_args(argv)


if __name__ == "__main__":
    parsed = parse_args()
    raise SystemExit(parsed.func(parsed))
