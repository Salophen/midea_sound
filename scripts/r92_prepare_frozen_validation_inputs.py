"""Prepare label-free R92 validation IDs and development-only hotwords."""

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


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(text, encoding="utf-8", newline="\n")


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R92 paths must remain inside the current project")
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    args.output_root.mkdir(parents=True)

    split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    roles = split["roles_by_id"]
    ids = tuple(sorted((str(key) for key, role in roles.items() if role == "validation"), key=lambda value: (len(value), value)))
    if len(ids) != 276 or len(ids) != len(set(ids)):
        raise ValueError("expected exactly 276 unique frozen validation IDs")

    labels = json.loads(args.development_labels.read_text(encoding="utf-8-sig"))
    counts: Counter[str] = Counter()
    positive_rows = 0
    cache = args.output_root / ".jieba.cache"
    jieba.dt.cache_file = str(cache.resolve())
    for label in labels.values():
        if label is None:
            continue
        positive_rows += 1
        for raw in jieba.cut(str(label), HMM=False):
            token = raw.strip().lower()
            if 2 <= len(token) <= 8 and TOKEN_RE.search(token):
                counts[token] += 1
    ranked = sorted(counts, key=lambda token: (-counts[token], token.encode("utf-8")))
    if len(ranked) < 50:
        raise ValueError("insufficient development-only hotwords")

    selection_path = args.output_root / "selection.json"
    hot50_path = args.output_root / "hotwords50.txt"
    cap25_path = args.output_root / "hotwords25.txt"
    atlas_path = args.output_root / "fold_map.jsonl"
    _write_new(selection_path, json.dumps({
        "artifact_kind": "r92_frozen_validation_selection", "schema_version": "v1",
        "ids": ids, "row_count": len(ids), "contains_labels": False,
    }, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    _write_new(hot50_path, " ".join(ranked[:50]) + "\n")
    _write_new(cap25_path, " ".join(ranked[:25]) + "\n")
    _write_new(atlas_path, "".join(json.dumps({"id": sample_id, "fold": 0}, sort_keys=True) + "\n" for sample_id in ids))

    for name, values in (("nano_hot50", ranked[:50]), ("nano_cap25", ranked[:25])):
        manifest_path = args.output_root / f"{name}_manifest.json"
        entries = [{"fold": fold, "hotwords": values} for fold in range(5)]
        _write_new(manifest_path, json.dumps({
            "artifact_kind": "r92_validation_nano_hotwords", "schema_version": "v1",
            "entries": entries, "source": "combined-development-labels-only",
        }, ensure_ascii=False, sort_keys=True, indent=2) + "\n")

    payload = {
        "artifact_kind": "r92_frozen_validation_inputs", "schema_version": "v1",
        "validation_row_count": len(ids), "development_positive_rows_used_for_hotwords": positive_rows,
        "hotword50": ranked[:50], "hotword25": ranked[:25],
        "validation_labels_opened": False, "validation_groups_used": False,
        "provenance": {
            "split_manifest_sha256": _sha(args.split_manifest),
            "development_labels_sha256": _sha(args.development_labels),
            "selection_sha256": _sha(selection_path), "hotwords50_sha256": _sha(hot50_path),
            "hotwords25_sha256": _sha(cap25_path), "fold_map_sha256": _sha(atlas_path),
        },
    }
    _write_new(args.output_root / "manifest.json", json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"validation_rows": len(ids), "hotword50": len(ranked[:50]), "hotword25": len(ranked[:25]), "validation_labels_opened": False}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--development-labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
