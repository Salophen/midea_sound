"""Decode the zero-download R97 pilot with one existing local ASR backend."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_lightweight_decode import decode_pilot


DEFAULT_MODELS = {
    "seaco": REPO_ROOT / "dataset/asr_seaco_paraformer",
    "firered": REPO_ROOT / "dataset/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25",
    "nano": REPO_ROOT / "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=tuple(DEFAULT_MODELS), required=True)
    parser.add_argument("--metadata", type=Path, default=REPO_ROOT / "output/r97_lightweight_pilot_200/metadata.jsonl")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    model_dir = args.model_dir or DEFAULT_MODELS[args.backend]
    output = args.output or REPO_ROOT / f"output/r97_lightweight_pilot_200/decodes/{args.backend}.jsonl"
    summary = decode_pilot(args.metadata, output, backend=args.backend, model_dir=model_dir)
    print(json.dumps(dataclasses.asdict(summary), ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
