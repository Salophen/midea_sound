"""Prepare group-excluded train-core hotwords for the R29 SeACo probe."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import jieba


TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> int:
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    manifest = json.loads(args.dev_manifest.read_text(encoding="utf-8"))
    hard_ids = tuple(str(value) for value in selection["hard_ids"])
    hard_groups = {manifest["groups_by_id"][sample_id] for sample_id in hard_ids}
    counts: Counter[str] = Counter()
    included = 0
    for sample_id, label in labels.items():
        if label is None or manifest["groups_by_id"][sample_id] in hard_groups:
            continue
        included += 1
        for raw in jieba.cut(str(label), HMM=False):
            token = raw.strip().lower()
            if 2 <= len(token) <= 8 and TOKEN_RE.search(token):
                counts[token] += 1
    ranked = tuple(sorted(counts, key=lambda token: (-counts[token], token.encode("utf-8"))))
    capacities = tuple(int(value) for value in args.capacities.split(","))
    if any(value < 1 or value > len(ranked) for value in capacities):
        raise ValueError("capacity is outside the ranked vocabulary")
    args.output_root.mkdir(parents=True)
    entries = []
    for capacity in capacities:
        path = args.output_root / f"hotwords_{capacity}.txt"
        path.write_text(" ".join(ranked[:capacity]) + "\n", encoding="utf-8", newline="\n")
        entries.append(
            {
                "capacity": capacity,
                "token_count": capacity,
                "sha256": _sha(path),
                "path": str(path),
            }
        )
    (args.output_root / "probe_ids.txt").write_text(
        "\n".join(hard_ids) + "\n", encoding="utf-8", newline="\n"
    )
    payload = {
        "artifact_kind": "r29_group_excluded_hotword_probe",
        "schema_version": "v1",
        "included_positive_rows": included,
        "excluded_group_count": len(hard_groups),
        "ranked_token_count": len(ranked),
        "entries": entries,
        "provenance": {
            "selection_sha256": _sha(args.selection),
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "dev_manifest_sha256": _sha(args.dev_manifest),
        },
    }
    (args.output_root / "prepare.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--train-core-labels", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--capacities", default="50,100,200")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
