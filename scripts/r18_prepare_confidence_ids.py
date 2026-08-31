"""Prepare deterministic original-train + validation shards for R18."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=3)
    args = parser.parse_args()
    if args.shards <= 0:
        raise ValueError("shards must be positive")
    if args.output_root.exists():
        raise FileExistsError(f"output root already exists: {args.output_root}")
    selected: list[str] = []
    for line in args.canonical_input_jsonl.read_text(encoding="utf-8-sig").splitlines():
        if not line:
            continue
        item = json.loads(line)
        sample_id = str(item["id"])
        role = str(item.get("split", ""))
        if role == "validation" or (role == "train" and "__aug_" not in sample_id):
            selected.append(sample_id)
    if len(selected) != len(set(selected)):
        raise ValueError("selected confidence IDs contain duplicates")
    args.output_root.mkdir(parents=True)
    shards = [selected[index :: args.shards] for index in range(args.shards)]
    for index, values in enumerate(shards):
        (args.output_root / f"ids_{index}.txt").write_text(
            "".join(f"{sample_id}\n" for sample_id in values), encoding="utf-8"
        )
    (args.output_root / "manifest.json").write_text(
        json.dumps(
            {
                "row_count": len(selected),
                "shard_count": args.shards,
                "shard_sizes": [len(values) for values in shards],
                "roles": ["train_original", "validation"],
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"row_count": len(selected), "shard_sizes": [len(v) for v in shards]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
