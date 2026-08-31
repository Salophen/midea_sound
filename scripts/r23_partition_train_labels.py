"""Partition original train labels according to the frozen R23 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r12_dataa_augmentation import load_lineage
from xh202615.r23_dev_protocol import load_r23_dev_manifest


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"R23 private output already exists: {path}")
    path.write_bytes(payload)


def run(args: argparse.Namespace) -> int:
    labels = json.loads(args.train_labels.read_text(encoding="utf-8-sig"))
    if not isinstance(labels, dict) or any(
        value is not None and not isinstance(value, str) for value in labels.values()
    ):
        raise ValueError("R23 source train labels are invalid")
    lineage = load_lineage(args.lineage)
    manifest = load_r23_dev_manifest(args.dev_manifest)
    originals = {
        sample_id
        for sample_id, item in lineage.items()
        if item.role == "train" and item.augmentation_id == "original"
    }
    if set(labels) != originals:
        raise ValueError("R23 source train labels do not exactly cover train originals")
    core_ids = sorted(
        sample_id for sample_id in originals if manifest.roles_by_id[sample_id] == "train_core"
    )
    dev_ids = sorted(
        sample_id for sample_id in originals if manifest.roles_by_id[sample_id] == "locked_dev"
    )
    if set(core_ids).intersection(dev_ids) or set(core_ids).union(dev_ids) != originals:
        raise ValueError("R23 private label partition is incomplete or overlapping")
    core = {sample_id: labels[sample_id] for sample_id in core_ids}
    dev = {sample_id: labels[sample_id] for sample_id in dev_ids}
    core_path = args.output_root / "train_core_labels.json"
    dev_path = args.output_root / "locked_dev_labels.json"
    _write_new(core_path, _canonical(core) + b"\n")
    _write_new(dev_path, _canonical(dev) + b"\n")
    attestation = {
        "artifact_kind": "r23_private_label_partition",
        "schema_version": "v1",
        "dev_manifest_sha256": hashlib.sha256(args.dev_manifest.read_bytes()).hexdigest(),
        "source_train_labels_sha256": hashlib.sha256(args.train_labels.read_bytes()).hexdigest(),
        "train_core": {
            "rows": len(core),
            "positive": sum(value is not None for value in core.values()),
            "negative": sum(value is None for value in core.values()),
            "sha256": hashlib.sha256(core_path.read_bytes()).hexdigest(),
        },
        "locked_dev": {
            "rows": len(dev),
            "positive": sum(value is not None for value in dev.values()),
            "negative": sum(value is None for value in dev.values()),
            "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        },
    }
    attestation_path = args.output_root / "partition_attestation.json"
    _write_new(attestation_path, _canonical(attestation) + b"\n")
    print(json.dumps(attestation, ensure_ascii=False, sort_keys=True))
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
