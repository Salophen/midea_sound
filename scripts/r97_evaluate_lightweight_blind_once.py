"""Open and evaluate the frozen R97 L0-B blind holdout exactly once."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_lightweight_blind import evaluate_blind_once


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    blind = REPO_ROOT / "output/r97_lightweight_l0b_blind_80"
    parser.add_argument("--blind-root", type=Path, default=blind)
    parser.add_argument("--frozen-root", type=Path, default=REPO_ROOT / "output/r97_lightweight_l0b_freeze_v2")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/r97_lightweight_l0b_v2.json")
    parser.add_argument("--report", type=Path, default=blind / "blind_report_once.json")
    args = parser.parse_args(argv)
    result = evaluate_blind_once(
        args.blind_root, args.frozen_root, args.config,
        {backend: blind / f"decodes/{backend}.jsonl" for backend in ("seaco", "firered", "nano")},
        args.report,
    )
    print(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
