"""Generate the approved 200-row zero-download R97 local-TTS pilot."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_lightweight_pilot import generate_pilot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/r97_lightweight_pilot.json")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "output/r97_lightweight_pilot_200")
    args = parser.parse_args(argv)
    summary = generate_pilot(args.config, args.output_root)
    print(json.dumps(dataclasses.asdict(summary), ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
