"""Promote the unlocked dev labels into a new five-fold group-disjoint pool."""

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
from xh202615.r23_dev_protocol import (
    CORE_SPLITS,
    LOCKED_DEV_FOLD,
    OUTER_SPLITS,
    SCHEMA_VERSION,
    SEED,
    _fold_assignment,
    load_r23_dev_manifest,
    manifest_sha256,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(text, encoding="utf-8", newline="\n")


def run(args: argparse.Namespace) -> int:
    project_root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(project_root) for path in paths):
        raise ValueError("all R41 paths must remain inside the current project")
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    old = load_r23_dev_manifest(args.dev_manifest)
    core = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    unlocked = json.loads(args.locked_dev_labels.read_text(encoding="utf-8-sig"))
    if set(core).intersection(unlocked):
        raise ValueError("core and unlocked-dev label IDs overlap")
    labels = {**core, **unlocked}
    original_ids = sorted(labels, key=lambda value: (len(value), value))
    if any(old.parents_by_id.get(sample_id) != sample_id for sample_id in original_ids):
        raise ValueError("combined labels must contain original IDs only")
    groups = {sample_id: old.groups_by_id[sample_id] for sample_id in original_ids}
    folds = _fold_assignment(
        original_ids,
        labels,
        groups,
        n_splits=CORE_SPLITS,
        seed=SEED + 41,
    )
    lineage = load_lineage(args.lineage)
    roles_by_id = {}
    groups_by_id = {}
    parents_by_id = {}
    core_fold_by_id = {}
    for sample_id, item in lineage.items():
        if item.role != "train" or item.parent_id not in labels:
            continue
        roles_by_id[sample_id] = "train_core"
        groups_by_id[sample_id] = groups[item.parent_id]
        parents_by_id[sample_id] = item.parent_id
        core_fold_by_id[sample_id] = folds[item.parent_id]
    if set(original_ids) - set(roles_by_id):
        raise ValueError("combined manifest misses original rows")
    for group in set(groups.values()):
        assigned = {
            core_fold_by_id[sample_id]
            for sample_id, value in groups_by_id.items()
            if value == group
        }
        if len(assigned) != 1:
            raise ValueError("combined development group leakage")

    class_counts = {
        "positive": sum(value is not None for value in labels.values()),
        "negative": sum(value is None for value in labels.values()),
    }
    counts = {
        "original_rows": {"train_core": len(original_ids), "locked_dev": 0},
        "all_rows": {"train_core": len(roles_by_id), "locked_dev": 0},
        "original_classes": {
            "train_core": class_counts,
            "locked_dev": {"positive": 0, "negative": 0},
        },
        "groups": {"train_core": len(set(groups.values())), "locked_dev": 0},
        "core_folds_original": {
            str(fold): sum(value == fold for value in folds.values())
            for fold in range(CORE_SPLITS)
        },
    }
    source_digests = {
        "r23_dev_manifest": _sha(args.dev_manifest),
        "train_core_labels": _sha(args.train_core_labels),
        "unlocked_dev_labels": _sha(args.locked_dev_labels),
        "lineage": _sha(args.lineage),
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "outer_splits": OUTER_SPLITS,
        "core_splits": CORE_SPLITS,
        "locked_dev_fold": LOCKED_DEV_FOLD,
        "roles_by_id": roles_by_id,
        "groups_by_id": groups_by_id,
        "parents_by_id": parents_by_id,
        "core_fold_by_id": core_fold_by_id,
        "counts": counts,
        "source_digests": source_digests,
    }
    payload["manifest_sha256"] = manifest_sha256(payload)
    labels_path = args.output_root / "private" / "combined_labels.json"
    manifest_path = args.output_root / "combined_dev_manifest.json"
    _write_new(
        labels_path,
        json.dumps(labels, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n",
    )
    _write_new(
        manifest_path,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n",
    )
    summary = {
        "artifact_kind": "r41_combined_group_disjoint_development",
        "schema_version": "v1",
        "validation_status": "STILL_FROZEN",
        "original_row_count": len(original_ids),
        "positive_count": class_counts["positive"],
        "negative_count": class_counts["negative"],
        "group_count": len(set(groups.values())),
        "fold_counts": counts["core_folds_original"],
        "combined_labels_sha256": _sha(labels_path),
        "combined_manifest_sha256": _sha(manifest_path),
    }
    _write_new(
        args.output_root / "summary.json",
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-core-labels", type=Path, required=True)
    parser.add_argument("--locked-dev-labels", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
