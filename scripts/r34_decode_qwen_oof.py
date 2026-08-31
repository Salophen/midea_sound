"""Decode R34 fold selections with their fold-excluded Qwen hotwords."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r31_qwen3_onnx_probe import (
    TARGET_SAMPLE_RATE,
    _existing_rows,
    _load_audio,
    _sha,
    resolve_model,
)
from xh202615.data import load_dataset


def run(args: argparse.Namespace) -> int:
    if not 1 <= args.num_threads <= 2:
        raise ValueError("num_threads must be 1 or 2")
    manifest = json.loads((args.inputs_root / "manifest.json").read_text(encoding="utf-8"))
    selected_filter = None
    if args.id_selection is not None:
        raw_selection = json.loads(args.id_selection.read_text(encoding="utf-8"))
        selected_filter = {
            str(value)
            for key in ("ids", "hard_ids", "control_ids")
            for value in raw_selection.get(key, [])
        }
        if not selected_filter:
            raise ValueError("ID selection is empty")
    folds = []
    requested = set()
    for entry in manifest["entries"]:
        fold = int(entry["fold"])
        fold_root = args.inputs_root / f"fold_{fold}"
        selection_path = fold_root / "selection.json"
        hotwords_path = fold_root / "hotwords.txt"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        ids = tuple(
            str(value)
            for value in selection["ids"]
            if selected_filter is None or str(value) in selected_filter
        )
        if entry["selection_sha256"] != _sha(selection_path):
            raise ValueError(f"fold {fold} selection digest mismatch")
        if entry["hotwords_sha256"] != _sha(hotwords_path):
            raise ValueError(f"fold {fold} hotwords digest mismatch")
        if requested.intersection(ids):
            raise ValueError("fold selections overlap")
        requested.update(ids)
        folds.append((fold, ids, hotwords_path))
    if len(requested) != sum(len(ids) for _, ids, _ in folds):
        raise ValueError("OOF selections must be unique")
    if selected_filter is not None and requested != selected_filter:
        raise ValueError("ID selection is not exactly covered by the OOF folds")

    samples = {
        str(sample.id): sample
        for sample in load_dataset(args.dataset_root, ("pos", "neg"))
    }
    missing = sorted(requested - set(samples))
    if missing:
        raise ValueError(f"OOF IDs missing from dataset: {missing}")
    completed = _existing_rows(args.output, requested)
    audio_paths = {sample_id: samples[sample_id].command_audio for sample_id in requested}
    if args.audio_map_jsonl is not None:
        audio_rows = [
            json.loads(line)
            for line in args.audio_map_jsonl.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        audio_map = {str(row["id"]): row for row in audio_rows}
        if len(audio_map) != len(audio_rows):
            raise ValueError("audio map contains duplicate IDs")
        if not requested.issubset(audio_map):
            raise ValueError("audio map does not cover all requested IDs")
        for sample_id in requested:
            raw_path = Path(str(audio_map[sample_id]["enhanced_command_audio"]))
            path = raw_path if raw_path.is_absolute() else REPO_ROOT / raw_path
            path = path.resolve()
            if not path.is_relative_to(REPO_ROOT) or not path.is_file():
                raise ValueError(f"enhanced audio must be an existing project file: {path}")
            audio_paths[sample_id] = path
    model = resolve_model(args.model_dir)
    import sherpa_onnx

    args.output.parent.mkdir(parents=True, exist_ok=True)
    absolute_position = 0
    with args.output.open("a", encoding="utf-8", newline="\n") as handle:
        for fold, ids, hotwords_path in folds:
            hotword_tokens = (
                []
                if args.disable_hotwords
                else hotwords_path.read_text(encoding="utf-8-sig").split()
            )
            hotwords = ",".join(hotword_tokens)
            recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(model["conv_frontend"]),
                encoder=str(model["encoder"]),
                decoder=str(model["decoder"]),
                tokenizer=str(model["tokenizer"]),
                num_threads=args.num_threads,
                provider="cpu",
                max_total_len=512,
                max_new_tokens=128,
                temperature=1e-6,
                top_p=0.8,
                seed=42,
                hotwords=hotwords,
            )
            for sample_id in ids:
                absolute_position += 1
                if sample_id in completed:
                    continue
                sample = samples[sample_id]
                audio_path = audio_paths[sample_id]
                signal = _load_audio(audio_path)
                started = time.perf_counter()
                stream = recognizer.create_stream()
                stream.accept_waveform(TARGET_SAMPLE_RATE, signal)
                recognizer.decode_stream(stream)
                latency_ms = (time.perf_counter() - started) * 1000.0
                row = {
                    "id": sample_id,
                    "text": str(stream.result.text),
                    "latency_ms": latency_ms,
                    "audio_sha256": _sha(audio_path),
                    "recipe": {
                        "family": "qwen3_asr_0.6b_int8_sherpa_onnx",
                        "protocol": (
                            "r34_fold_selection_no_hotwords"
                            if args.disable_hotwords
                            else "r34_fold_excluded_hotwords"
                        ),
                        "fold": fold,
                        "num_threads": args.num_threads,
                        "hotwords_sha256": _sha(hotwords_path),
                        "hotword_token_count": len(hotword_tokens),
                        "audio_source": "enhanced" if args.audio_map_jsonl else "mixture",
                    },
                }
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                print(
                    json.dumps(
                        {
                            "completed": absolute_position,
                            "total": len(requested),
                            "fold": fold,
                            "id": sample_id,
                            "latency_ms": round(latency_ms, 1),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    flush=True,
                )
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--id-selection", type=Path)
    parser.add_argument("--audio-map-jsonl", type=Path)
    parser.add_argument(
        "--disable-hotwords",
        action="store_true",
        help="Decode the fold selections without injecting their hotword lists.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
