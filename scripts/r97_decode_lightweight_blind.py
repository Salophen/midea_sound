"""Decode the R97 L0-B blind manifest with one existing local ASR backend."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_lightweight_blind import decode_blind


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "output/r97_lightweight_l0b_blind_80/manifest.jsonl")
    parser.add_argument("--backend", choices=("seaco", "firered", "nano"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args(argv)
    defaults = {
        "seaco": REPO_ROOT / "dataset/asr_seaco_paraformer",
        "firered": REPO_ROOT / "dataset/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25",
        "nano": REPO_ROOT / "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30",
    }
    output = args.output or REPO_ROOT / f"output/r97_lightweight_l0b_blind_80/decodes/{args.backend}.jsonl"
    result = decode_blind(args.manifest, output, backend=args.backend, model_dir=args.model_dir or defaults[args.backend])
    print(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
