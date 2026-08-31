"""Prepare a compact Qwen no-hotword probe from the strict OOF error atlas."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R48 paths must remain inside the current project")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = _read_jsonl(args.atlas_rows)
    coverage = sorted(
        (
            row
            for row in rows
            if row["positive"] and row["category"] == "candidate_coverage_gap"
        ),
        key=lambda row: (
            -int(row["seven_oracle_error"]),
            -int(row["qwen_normalized_length"]),
            str(row["id"]),
        ),
    )[: args.hard_count]
    negative = sorted(
        (row for row in rows if not row["positive"]),
        key=lambda row: (
            not bool(row["qwen_guard"]),
            -int(row["qwen_normalized_length"]),
            str(row["id"]),
        ),
    )[: args.negative_count]
    controls = sorted(
        (
            row
            for row in rows
            if row["positive"]
            and row["category"] == "oracle_matched"
            and int(row["qwen_normalized_length"]) <= 20
        ),
        key=lambda row: (int(row["fold"]), str(row["id"])),
    )[: args.control_count]
    hard_ids = [str(row["id"]) for row in coverage]
    negative_ids = [str(row["id"]) for row in negative]
    control_ids = [str(row["id"]) for row in controls]
    ids = hard_ids + negative_ids + control_ids
    if len(ids) != len(set(ids)):
        raise ValueError("R48 probe IDs overlap")
    payload = {
        "artifact_kind": "r48_qwen_no_hotword_probe_selection",
        "schema_version": "v1",
        "ids": ids,
        "hard_ids": hard_ids,
        "negative_ids": negative_ids,
        "control_ids": control_ids,
        "counts": {
            "hard": len(hard_ids),
            "negative": len(negative_ids),
            "control": len(control_ids),
            "total": len(ids),
        },
        "provenance": {"atlas_rows_sha256": _sha(args.atlas_rows)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(payload["counts"], sort_keys=True))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hard-count", type=int, default=64)
    parser.add_argument("--negative-count", type=int, default=24)
    parser.add_argument("--control-count", type=int, default=24)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
