#!/usr/bin/env python3
"""Build read-only inventories for HI-MIA, MAGICDATA and RIRS_NOISES."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.public_data_inventory import build_public_data_inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/manifests")
    args = parser.parse_args(argv)
    report_path = build_public_data_inventory(args.repo_root, args.output_dir)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "report": str(report_path),
                "hi_mia_audio": report["hi_mia"]["audio_rows"],
                "magicdata_audio": report["magicdata"]["audio_rows"],
                "rirs_audio": report["rirs_noises"]["audio_rows"],
                "competition_data_used": report["policy"]["competition_data_used"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
