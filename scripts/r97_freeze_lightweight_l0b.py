"""Select and freeze the R97 lightweight L0-B channel before blind generation."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_lightweight_l0b import freeze_l0b


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = REPO_ROOT / "output/r97_lightweight_pilot_200"
    parser.add_argument("--metadata", type=Path, default=root / "metadata.jsonl")
    parser.add_argument("--seaco", type=Path, default=root / "decodes/seaco.jsonl")
    parser.add_argument("--firered", type=Path, default=root / "decodes/firered.jsonl")
    parser.add_argument("--nano", type=Path, default=root / "decodes/nano.jsonl")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/r97_lightweight_l0b.json")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "output/r97_lightweight_l0b_freeze")
    args = parser.parse_args(argv)
    result = freeze_l0b(
        args.metadata,
        {"seaco": args.seaco, "firered": args.firered, "nano": args.nano},
        args.config,
        args.output_root,
    )
    print(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
