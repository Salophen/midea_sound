"""Freeze validation provenance and create the R23 train-core/locked-dev split.

The validation-label file is hashed as opaque bytes and is never parsed.  Only
the existing train labels are opened to stratify original train groups.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import _load_labels
from xh202615.r12_dataa_augmentation import load_lineage
from xh202615.r12_dataa_augmented_split import load_augmented_internal_split
from xh202615.r23_dev_protocol import build_r23_dev_manifest, write_r23_dev_manifest


TARGET_OVERALL = 0.81
RR_FLOOR = 0.94
RR_BOOTSTRAP_P05_FLOOR = 0.89


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"R23 output already exists: {path}")
    path.write_bytes(payload)


def run(args: argparse.Namespace) -> int:
    lineage = load_lineage(args.lineage)
    original_ids = [
        sample_id for sample_id, item in lineage.items() if item.augmentation_id == "original"
    ]
    split = load_augmented_internal_split(args.split_manifest, original_ids)
    train_ids = [
        sample_id for sample_id in original_ids if split.roles_by_id[sample_id] == "train"
    ]
    labels = _load_labels(args.train_labels, train_ids, "train")
    groups = {sample_id: split.groups_by_id[sample_id] for sample_id in train_ids}

    freeze_payload: dict[str, object] = {
        "artifact_kind": "r23_validation_freeze",
        "schema_version": "v1",
        "status": "LOCKED",
        "target_overall": TARGET_OVERALL,
        "floors": {
            "raw_rr": RR_FLOOR,
            "bootstrap_rr_p05": RR_BOOTSTRAP_P05_FLOOR,
        },
        "validation_row_count": sum(
            role == "validation" for role in split.roles_by_id.values()
        ),
        "validation_group_count": len(
            {
                split.groups_by_id[sample_id]
                for sample_id, role in split.roles_by_id.items()
                if role == "validation"
            }
        ),
        "validation_labels_sha256": _sha(args.validation_labels),
        "split_manifest_sha256": _sha(args.split_manifest),
        "frozen_champion": {
            "overall": 0.7922404933196301,
            "validation_result_sha256": _sha(args.champion_validation),
            "decision_bundle_sha256": _sha(args.champion_bundle),
            "postprocess_oof_sha256": _sha(args.champion_postprocess_oof),
        },
        "unlock_policy": {
            "required_locked_dev_overall": 0.82,
            "required_locked_dev_rr": RR_FLOOR,
            "maximum_final_validation_runs": 1,
            "predictions_must_be_frozen_before_labels": True,
        },
    }
    freeze_payload["manifest_sha256"] = hashlib.sha256(
        _canonical(freeze_payload)
    ).hexdigest()
    freeze_path = args.output_root / "validation_freeze.json"
    _write_new(freeze_path, _canonical(freeze_payload) + b"\n")

    source_digests = {
        "split_manifest": _sha(args.split_manifest),
        "lineage": _sha(args.lineage),
        "train_labels": _sha(args.train_labels),
        "validation_freeze": _sha(freeze_path),
    }
    manifest = build_r23_dev_manifest(
        train_ids, labels, groups, lineage, source_digests
    )
    split_path = args.output_root / "dev_split_manifest.json"
    write_r23_dev_manifest(split_path, manifest)
    summary = {
        "artifact_kind": "r23_protocol_summary",
        "schema_version": "v1",
        "validation_status": "LOCKED",
        "target_overall": TARGET_OVERALL,
        "rr_floor": RR_FLOOR,
        "dev_manifest_sha256": manifest.manifest_sha256,
        "counts": manifest.counts,
        "outputs": {
            "validation_freeze": str(freeze_path),
            "dev_split_manifest": str(split_path),
        },
    }
    summary_path = args.output_root / "protocol_summary.json"
    _write_new(summary_path, _canonical(summary) + b"\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--champion-validation", type=Path, required=True)
    parser.add_argument("--champion-bundle", type=Path, required=True)
    parser.add_argument("--champion-postprocess-oof", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
