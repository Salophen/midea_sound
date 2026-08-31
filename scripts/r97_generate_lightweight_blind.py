"""Generate the frozen R97 L0-B 80-row blind holdout with local macOS voices."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_lightweight_blind import generate_blind_holdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-metadata", type=Path, default=REPO_ROOT / "output/r97_lightweight_pilot_200/metadata.jsonl")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/r97_lightweight_l0b_v2.json")
    parser.add_argument("--frozen-root", type=Path, default=REPO_ROOT / "output/r97_lightweight_l0b_freeze_v2")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "output/r97_lightweight_l0b_blind_80")
    args = parser.parse_args(argv)
    result = generate_blind_holdout(args.old_metadata, args.config, args.frozen_root, args.output_root)
    print(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
