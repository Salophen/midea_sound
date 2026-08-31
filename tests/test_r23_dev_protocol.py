from __future__ import annotations

import hashlib
import json

import pytest


def _fixture():
    from xh202615.r12_dataa_augmentation import LineageRow

    ids = [f"p{i:02d}" for i in range(30)] + [f"n{i:02d}" for i in range(30)]
    labels = {
        sample_id: (
            f"打开空调{i}" if sample_id.startswith("p") else None
        )
        for i, sample_id in enumerate(ids)
    }
    groups = {sample_id: f"group:{sample_id}" for sample_id in ids}
    lineage = {}
    for sample_id in ids:
        for augmentation in ("original", "aug_a", "aug_b"):
            child = sample_id if augmentation == "original" else f"{sample_id}__{augmentation}"
            lineage[child] = LineageRow(
                id=child,
                parent_id=sample_id,
                augmentation_id=augmentation,
                role="train",
                group=groups[sample_id],
                source_split="pos" if labels[sample_id] is not None else "neg",
                command_audio_sha256="a" * 64,
                wake_audio_sha256="b" * 64,
                wakeup_audio="wake.wav",
                command_audio="command.wav",
                parameters={},
            )
    return ids, labels, groups, lineage


def test_r23_split_is_deterministic_group_disjoint_and_lineage_closed(tmp_path):
    from xh202615.r23_dev_protocol import (
        build_r23_dev_manifest,
        load_r23_dev_manifest,
        write_r23_dev_manifest,
    )

    ids, labels, groups, lineage = _fixture()
    sources = {"fixture": hashlib.sha256(b"fixture").hexdigest()}
    first = build_r23_dev_manifest(ids, labels, groups, lineage, sources)
    second = build_r23_dev_manifest(ids, labels, groups, lineage, sources)
    assert first.manifest_sha256 == second.manifest_sha256
    assert first.roles_by_id == second.roles_by_id
    assert set(first.roles_by_id) == set(lineage)

    for sample_id, item in lineage.items():
        assert first.roles_by_id[sample_id] == first.roles_by_id[item.parent_id]
        assert first.core_fold_by_id[sample_id] == first.core_fold_by_id[item.parent_id]
    core_groups = {
        first.groups_by_id[sample_id]
        for sample_id, role in first.roles_by_id.items()
        if role == "train_core"
    }
    dev_groups = {
        first.groups_by_id[sample_id]
        for sample_id, role in first.roles_by_id.items()
        if role == "locked_dev"
    }
    assert core_groups.isdisjoint(dev_groups)
    assert all(
        value > 0
        for value in first.counts["original_classes"]["locked_dev"].values()
    )

    path = tmp_path / "manifest.json"
    write_r23_dev_manifest(path, first)
    loaded = load_r23_dev_manifest(path)
    assert loaded.manifest_sha256 == first.manifest_sha256


def test_r23_manifest_rejects_tampering(tmp_path):
    from xh202615.r23_dev_protocol import (
        build_r23_dev_manifest,
        load_r23_dev_manifest,
        write_r23_dev_manifest,
    )

    ids, labels, groups, lineage = _fixture()
    manifest = build_r23_dev_manifest(
        ids, labels, groups, lineage, {"fixture": "c" * 64}
    )
    path = tmp_path / "manifest.json"
    write_r23_dev_manifest(path, manifest)
    data = json.loads(path.read_text())
    sample_id = next(
        sample_id
        for sample_id, role in data["roles_by_id"].items()
        if role == "train_core"
    )
    data["roles_by_id"][sample_id] = "locked_dev"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        load_r23_dev_manifest(path)
