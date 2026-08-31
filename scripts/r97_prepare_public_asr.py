"""Validate public metadata and create immutable R97 FunASR splits."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_public_data import build_public_asr_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=REPO_ROOT / "configs/r97_public_asr_plan.json")
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    bundle = build_public_asr_bundle(
        args.metadata,
        args.public_root,
        args.output_root,
        seed=plan["seed"],
        split_ratios=plan["split_ratios"],
        allowed_datasets=plan["allowed_datasets"],
        forbidden_source_fragments=plan["forbidden_source_fragments"],
        sampling_repeats=plan["sampling_repeats"],
    )
    print(json.dumps(dataclasses.asdict(bundle), ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
