#!/usr/bin/env python3
"""Independently validate the locked MAGICDATA + RIRS external evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.magicdata_sv_validation import validate_external_evaluation_artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/magicdata_sv_external_eval_v1.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output/magicdata_sv_external_eval_v1/validation_report.json",
    )
    args = parser.parse_args(argv)
    report = validate_external_evaluation_artifacts(REPO_ROOT, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
