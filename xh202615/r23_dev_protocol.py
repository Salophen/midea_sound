"""Frozen group-disjoint development protocol for post-R19 experiments.

The protocol creates one locked development partition from the original R12
train role, then creates five cross-fitting folds inside the remaining core.
Augmented children always inherit their original parent's role and fold.
Validation labels are not an input to this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .postprocess import has_command_context
from .r12_dataa_augmentation import LineageRow
from .text import normalize_text


SCHEMA_VERSION = "r23_group_disjoint_dev_v1"
SEED = 20260829
OUTER_SPLITS = 5
CORE_SPLITS = 5
LOCKED_DEV_FOLD = 0
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SERIAL_KEYS = frozenset(
    {
        "schema_version",
        "seed",
        "outer_splits",
        "core_splits",
        "locked_dev_fold",
        "roles_by_id",
        "groups_by_id",
        "parents_by_id",
        "core_fold_by_id",
        "counts",
        "source_digests",
        "manifest_sha256",
    }
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def manifest_sha256(payload: Mapping[str, object]) -> str:
    return _digest(
        {key: value for key, value in payload.items() if key != "manifest_sha256"}
    )


def _stratum(label: str | None) -> str:
    if label is None:
        return "negative"
    normalized = normalize_text(label)
    length = "short" if len(normalized) <= 8 else "long"
    domain = "command" if has_command_context(normalized) else "other"
    return f"positive:{domain}:{length}"


def _fold_assignment(
    ids: Sequence[str],
    labels: Mapping[str, str | None],
    groups: Mapping[str, str],
    *,
    n_splits: int,
    seed: int,
) -> dict[str, int]:
    strata = np.asarray([_stratum(labels[sample_id]) for sample_id in ids], dtype=object)
    group_values = np.asarray([groups[sample_id] for sample_id in ids], dtype=object)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    assigned = np.full(len(ids), -1, dtype=np.int64)
    for fold, (_train, held) in enumerate(
        splitter.split(np.zeros((len(ids), 1)), strata, group_values)
    ):
        if np.any(assigned[held] >= 0):
            raise ValueError("sample assigned to multiple development folds")
        assigned[held] = fold
    if np.any(assigned < 0):
        raise ValueError("development fold assignment is incomplete")
    result = {sample_id: int(fold) for sample_id, fold in zip(ids, assigned)}
    grouped: dict[str, set[int]] = {}
    for sample_id, fold in result.items():
        grouped.setdefault(groups[sample_id], set()).add(fold)
    if any(len(folds) != 1 for folds in grouped.values()):
        raise ValueError("group spans multiple development folds")
    return result


@dataclass(frozen=True)
class R23DevManifest:
    roles_by_id: Mapping[str, str]
    groups_by_id: Mapping[str, str]
    parents_by_id: Mapping[str, str]
    core_fold_by_id: Mapping[str, int | None]
    counts: Mapping[str, object]
    source_digests: Mapping[str, str]
    manifest_sha256: str


def build_r23_dev_manifest(
    original_train_ids: Sequence[str],
    labels: Mapping[str, str | None],
    groups: Mapping[str, str],
    lineage: Mapping[str, LineageRow],
    source_digests: Mapping[str, str],
    *,
    seed: int = SEED,
) -> R23DevManifest:
    """Build locked-dev and core-CV assignments from original train groups."""

    if seed != SEED:
        raise ValueError(f"R23 seed must be {SEED}")
    ids = list(original_train_ids)
    if len(ids) != len(set(ids)) or set(labels) != set(ids) or set(groups) != set(ids):
        raise ValueError("R23 original train IDs, labels, and groups must align exactly")
    if len(set(groups.values())) < OUTER_SPLITS * CORE_SPLITS:
        raise ValueError("R23 requires enough groups for nested development folds")
    if any(value is not None and not isinstance(value, str) for value in labels.values()):
        raise ValueError("R23 labels must be strings or null")
    if any(not isinstance(value, str) or not value for value in groups.values()):
        raise ValueError("R23 groups must be nonempty strings")
    if not source_digests or any(
        not isinstance(value, str) or not _HEX64.fullmatch(value)
        for value in source_digests.values()
    ):
        raise ValueError("R23 source digests must be SHA-256 hex strings")

    outer = _fold_assignment(
        ids, labels, groups, n_splits=OUTER_SPLITS, seed=seed
    )
    parent_roles = {
        sample_id: ("locked_dev" if outer[sample_id] == LOCKED_DEV_FOLD else "train_core")
        for sample_id in ids
    }
    core_ids = [sample_id for sample_id in ids if parent_roles[sample_id] == "train_core"]
    core_folds = _fold_assignment(
        core_ids,
        {sample_id: labels[sample_id] for sample_id in core_ids},
        {sample_id: groups[sample_id] for sample_id in core_ids},
        n_splits=CORE_SPLITS,
        seed=seed + 1,
    )

    roles_by_id: dict[str, str] = {}
    groups_by_id: dict[str, str] = {}
    parents_by_id: dict[str, str] = {}
    core_fold_by_id: dict[str, int | None] = {}
    for sample_id, item in lineage.items():
        if item.role != "train":
            continue
        if item.parent_id not in parent_roles:
            raise ValueError("train lineage child has no original train parent")
        if item.group != groups[item.parent_id]:
            raise ValueError("lineage group differs from original train group")
        role = parent_roles[item.parent_id]
        roles_by_id[sample_id] = role
        groups_by_id[sample_id] = item.group
        parents_by_id[sample_id] = item.parent_id
        core_fold_by_id[sample_id] = (
            core_folds[item.parent_id] if role == "train_core" else None
        )
    if not set(ids) <= set(roles_by_id):
        raise ValueError("R23 lineage does not contain every original train row")

    grouped_roles: dict[str, set[str]] = {}
    grouped_folds: dict[str, set[int | None]] = {}
    for sample_id, group in groups_by_id.items():
        grouped_roles.setdefault(group, set()).add(roles_by_id[sample_id])
        grouped_folds.setdefault(group, set()).add(core_fold_by_id[sample_id])
    if any(len(value) != 1 for value in grouped_roles.values()) or any(
        len(value) != 1 for value in grouped_folds.values()
    ):
        raise ValueError("R23 group leakage detected after lineage expansion")

    original_counts = {
        role: sum(parent_roles[sample_id] == role for sample_id in ids)
        for role in ("train_core", "locked_dev")
    }
    class_counts = {
        role: {
            "positive": sum(
                parent_roles[sample_id] == role and labels[sample_id] is not None
                for sample_id in ids
            ),
            "negative": sum(
                parent_roles[sample_id] == role and labels[sample_id] is None
                for sample_id in ids
            ),
        }
        for role in ("train_core", "locked_dev")
    }
    counts: dict[str, object] = {
        "original_rows": original_counts,
        "all_rows": {
            role: sum(value == role for value in roles_by_id.values())
            for role in ("train_core", "locked_dev")
        },
        "original_classes": class_counts,
        "groups": {
            role: len(
                {
                    groups[sample_id]
                    for sample_id in ids
                    if parent_roles[sample_id] == role
                }
            )
            for role in ("train_core", "locked_dev")
        },
        "core_folds_original": {
            str(fold): sum(core_folds[sample_id] == fold for sample_id in core_ids)
            for fold in range(CORE_SPLITS)
        },
    }
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "outer_splits": OUTER_SPLITS,
        "core_splits": CORE_SPLITS,
        "locked_dev_fold": LOCKED_DEV_FOLD,
        "roles_by_id": roles_by_id,
        "groups_by_id": groups_by_id,
        "parents_by_id": parents_by_id,
        "core_fold_by_id": core_fold_by_id,
        "counts": counts,
        "source_digests": dict(source_digests),
    }
    digest = manifest_sha256(payload)
    return R23DevManifest(
        roles_by_id,
        groups_by_id,
        parents_by_id,
        core_fold_by_id,
        counts,
        dict(source_digests),
        digest,
    )


def _serial_form(manifest: R23DevManifest) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "outer_splits": OUTER_SPLITS,
        "core_splits": CORE_SPLITS,
        "locked_dev_fold": LOCKED_DEV_FOLD,
        "roles_by_id": dict(manifest.roles_by_id),
        "groups_by_id": dict(manifest.groups_by_id),
        "parents_by_id": dict(manifest.parents_by_id),
        "core_fold_by_id": dict(manifest.core_fold_by_id),
        "counts": dict(manifest.counts),
        "source_digests": dict(manifest.source_digests),
    }
    payload["manifest_sha256"] = manifest_sha256(payload)
    return payload


def write_r23_dev_manifest(path, manifest: R23DevManifest) -> None:
    payload = _serial_form(manifest)
    if payload["manifest_sha256"] != manifest.manifest_sha256:
        raise ValueError("R23 manifest digest mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"R23 manifest already exists: {path}")
    path.write_bytes(_canonical(payload) + b"\n")


def load_r23_dev_manifest(path) -> R23DevManifest:
    data = json.loads(
        path.read_text(encoding="utf-8-sig"), object_pairs_hook=_reject_duplicate_keys
    )
    if not isinstance(data, dict) or set(data) != _SERIAL_KEYS:
        raise ValueError("R23 manifest has invalid keys")
    if (
        data["schema_version"] != SCHEMA_VERSION
        or data["seed"] != SEED
        or data["outer_splits"] != OUTER_SPLITS
        or data["core_splits"] != CORE_SPLITS
        or data["locked_dev_fold"] != LOCKED_DEV_FOLD
    ):
        raise ValueError("R23 manifest schema or constants differ")
    if data["manifest_sha256"] != manifest_sha256(data):
        raise ValueError("R23 manifest digest mismatch")
    roles = data["roles_by_id"]
    groups = data["groups_by_id"]
    parents = data["parents_by_id"]
    folds = data["core_fold_by_id"]
    if not all(isinstance(value, dict) for value in (roles, groups, parents, folds)):
        raise ValueError("R23 manifest mappings are invalid")
    if not (set(roles) == set(groups) == set(parents) == set(folds)):
        raise ValueError("R23 manifest mapping IDs differ")
    if any(role not in {"train_core", "locked_dev"} for role in roles.values()):
        raise ValueError("R23 manifest contains an invalid role")
    if any(
        (roles[sample_id] == "locked_dev" and fold is not None)
        or (
            roles[sample_id] == "train_core"
            and (not isinstance(fold, int) or not 0 <= fold < CORE_SPLITS)
        )
        for sample_id, fold in folds.items()
    ):
        raise ValueError("R23 manifest contains an invalid core fold")
    if not isinstance(data["source_digests"], dict) or any(
        not isinstance(value, str) or not _HEX64.fullmatch(value)
        for value in data["source_digests"].values()
    ):
        raise ValueError("R23 manifest source digests are invalid")
    return R23DevManifest(
        roles,
        groups,
        parents,
        folds,
        data["counts"],
        data["source_digests"],
        data["manifest_sha256"],
    )


__all__ = [
    "CORE_SPLITS",
    "LOCKED_DEV_FOLD",
    "OUTER_SPLITS",
    "R23DevManifest",
    "SCHEMA_VERSION",
    "SEED",
    "build_r23_dev_manifest",
    "load_r23_dev_manifest",
    "manifest_sha256",
    "write_r23_dev_manifest",
]
