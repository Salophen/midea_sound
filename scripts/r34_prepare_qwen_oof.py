"""Prepare fold-excluded Qwen hotwords and decode selections for R23 OOF."""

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
    cache_path = (args.output_root.parent / ".jieba.cache").resolve()
    if not cache_path.is_relative_to(Path.cwd().resolve()):
        raise ValueError("jieba cache must remain inside the current project")
    jieba.dt.cache_file = str(cache_path)
    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    manifest = json.loads(args.dev_manifest.read_text(encoding="utf-8"))
    folds = sorted({int(manifest["core_fold_by_id"][sample_id]) for sample_id in labels})
    entries = []
    args.output_root.mkdir(parents=True)
    for fold in folds:
        held_ids = tuple(
            sorted(
                (
                    sample_id
                    for sample_id in labels
                    if int(manifest["core_fold_by_id"][sample_id]) == fold
                ),
                key=lambda value: (len(value), value),
            )
        )
        held_groups = {manifest["groups_by_id"][sample_id] for sample_id in held_ids}
        counts: Counter[str] = Counter()
        included = 0
        for sample_id, label in labels.items():
            if label is None or manifest["groups_by_id"][sample_id] in held_groups:
                continue
            included += 1
            for raw in jieba.cut(str(label), HMM=False):
                token = raw.strip().lower()
                if 2 <= len(token) <= 8 and TOKEN_RE.search(token):
                    counts[token] += 1
        ranked = sorted(counts, key=lambda token: (-counts[token], token.encode("utf-8")))
        if len(ranked) < args.capacity:
            raise ValueError(f"fold {fold} has only {len(ranked)} eligible hotwords")
        fold_root = args.output_root / f"fold_{fold}"
        fold_root.mkdir()
        hotwords_path = fold_root / "hotwords.txt"
        selection_path = fold_root / "selection.json"
        hotwords_path.write_text(
            " ".join(ranked[: args.capacity]) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        selection_path.write_text(
            json.dumps(
                {
                    "artifact_kind": "r34_qwen_fold_decode_selection",
                    "schema_version": "v1",
                    "fold": fold,
                    "ids": held_ids,
                    "row_count": len(held_ids),
                },
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        entries.append(
            {
                "fold": fold,
                "held_row_count": len(held_ids),
                "held_group_count": len(held_groups),
                "included_positive_rows": included,
                "hotwords_sha256": _sha(hotwords_path),
                "selection_sha256": _sha(selection_path),
                "hotwords": ranked[: args.capacity],
            }
        )
    payload = {
        "artifact_kind": "r34_fold_excluded_qwen_oof_inputs",
        "schema_version": "v1",
        "capacity": args.capacity,
        "fold_count": len(entries),
        "unique_hotword_sets": len({entry["hotwords_sha256"] for entry in entries}),
        "entries": entries,
        "provenance": {
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "dev_manifest_sha256": _sha(args.dev_manifest),
        },
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "fold_count": len(entries),
                "unique_hotword_sets": payload["unique_hotword_sets"],
                "row_count": sum(entry["held_row_count"] for entry in entries),
            },
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-core-labels", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=50)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
