"""Prepare label-free locked-dev Qwen selection and train-core hotwords."""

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


def _sort_id(value: str) -> tuple[int, str]:
    return (len(value), value)


def run(args: argparse.Namespace) -> int:
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    project_root = Path.cwd().resolve()
    output_root = args.output_root.resolve()
    if not output_root.is_relative_to(project_root):
        raise ValueError("output must remain inside the current project")
    args.output_root.mkdir(parents=True)
    cache_path = (args.output_root / ".jieba.cache").resolve()
    if not cache_path.is_relative_to(project_root):
        raise ValueError("jieba cache must remain inside the current project")
    jieba.dt.cache_file = str(cache_path)

    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    manifest = json.loads(args.dev_manifest.read_text(encoding="utf-8"))
    roles = manifest["roles_by_id"]
    parents = manifest["parents_by_id"]
    if any(roles.get(sample_id) != "train_core" for sample_id in labels):
        raise ValueError("hotword labels must contain train-core IDs only")

    locked_dev_ids = tuple(
        sorted(
            (
                sample_id
                for sample_id, role in roles.items()
                if role == "locked_dev" and parents[sample_id] == sample_id
            ),
            key=_sort_id,
        )
    )
    if not locked_dev_ids:
        raise ValueError("locked-dev selection is empty")

    counts: Counter[str] = Counter()
    included_positive_rows = 0
    for label in labels.values():
        if label is None:
            continue
        included_positive_rows += 1
        for raw in jieba.cut(str(label), HMM=False):
            token = raw.strip().lower()
            if 2 <= len(token) <= 8 and TOKEN_RE.search(token):
                counts[token] += 1
    ranked = sorted(counts, key=lambda token: (-counts[token], token.encode("utf-8")))
    if len(ranked) < args.capacity:
        raise ValueError(f"only {len(ranked)} eligible hotwords")

    hotwords_path = args.output_root / "hotwords.txt"
    selection_path = args.output_root / "selection.json"
    hotwords_path.write_text(
        " ".join(ranked[: args.capacity]) + "\n", encoding="utf-8", newline="\n"
    )
    selection_path.write_text(
        json.dumps(
            {
                "artifact_kind": "r39_locked_dev_qwen_selection",
                "schema_version": "v1",
                "ids": locked_dev_ids,
                "row_count": len(locked_dev_ids),
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    payload = {
        "artifact_kind": "r39_locked_dev_qwen_inputs",
        "schema_version": "v1",
        "capacity": args.capacity,
        "locked_dev_row_count": len(locked_dev_ids),
        "included_positive_train_core_rows": included_positive_rows,
        "hotwords": ranked[: args.capacity],
        "provenance": {
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "dev_manifest_sha256": _sha(args.dev_manifest),
            "selection_sha256": _sha(selection_path),
            "hotwords_sha256": _sha(hotwords_path),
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
                "locked_dev_row_count": len(locked_dev_ids),
                "hotword_count": args.capacity,
                "included_positive_train_core_rows": included_positive_rows,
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
