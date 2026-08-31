"""Round-trip contract for the offline submission decision bundle."""

from __future__ import annotations

import pickle
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_r11_pvad_oracle import _fixture
from tests.test_r12_calibrated_gate import (
    _full_cpu_manifest,
    _patch_feasible_finite,
)


@pytest.fixture()
def split_bundle():
    """Rebuild the calibrated-gate fixture while keeping BOTH role splits."""
    from xh202615.r11_pvad_oracle import join_pvad_e0_rows

    rows, labels, groups, cache, _ = _fixture()
    all_groups = sorted({groups[row.id] for row in rows})
    train_names = set(all_groups[:6])
    val_names = set(all_groups[6:10])

    train_rows = [row for row in rows if groups[row.id] in train_names]
    val_rows = [row for row in rows if groups[row.id] in val_names]
    train_labels = {row.id: labels[row.id] for row in train_rows}
    val_labels = {row.id: labels[row.id] for row in val_rows}

    def _join(row_set, label_map):
        row_cache = [record for record in cache if record["id"] in label_map]
        manifest = _full_cpu_manifest(row_cache)
        group_map = {row.id: groups[row.id] for row in row_set}
        return join_pvad_e0_rows(row_set, label_map, group_map, row_cache, manifest)

    return {
        "rows": rows,
        "groups": groups,
        "cache": cache,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "joined_train": _join(train_rows, train_labels),
        "joined_val": _join(val_rows, val_labels),
    }


def _fit_stack(bundle):
    from xh202615.r12_calibrated_gate import fit_train_calibrated_gate
    from xh202615.r12_candidate_router import fit_train_candidate_router
    from xh202615.r12_text_presence import fit_train_text_presence

    seed = 20260807
    gate = fit_train_calibrated_gate(bundle["joined_train"], seed=seed)
    router = fit_train_candidate_router(
        bundle["train_rows"], bundle["joined_train"], bundle["train_labels"], seed=seed
    )
    text = fit_train_text_presence(
        bundle["train_rows"], bundle["train_labels"], seed=seed
    )
    return gate, router, text


def test_bundle_roundtrip_matches_direct_inference(tmp_path: Path, monkeypatch, split_bundle) -> None:
    import xh202615.r12_calibrated_gate as gate_module
    from xh202615.model_export import (
        export_submission_bundle,
        load_submission_bundle,
        predict_texts,
    )
    from xh202615.r12_calibrated_gate import (
        predict_with_selection,
        select_on_validation,
    )
    from xh202615.r12_candidate_router import predict_router_actions
    from xh202615.r12_text_presence import predict_text_presence

    _patch_feasible_finite(gate_module, monkeypatch)
    gate, router, text = _fit_stack(split_bundle)

    selection = select_on_validation(
        gate,
        split_bundle["joined_val"],
        split_bundle["val_rows"],
        split_bundle["val_labels"],
        n_boot=10,
        seed=20260807,
        accepted_actions=predict_router_actions(
            router, split_bundle["val_rows"], split_bundle["joined_val"]
        ),
        text_scores=predict_text_presence(text, split_bundle["val_rows"]),
    )

    out = tmp_path / "model" / "decision_bundle.pkl"
    published = export_submission_bundle(
        out,
        selection=selection,
        gate=gate,
        router=router,
        text=text,
        provenance={"purpose": "unit-test"},
    )
    assert published == out

    loaded = load_submission_bundle(out)
    restored = predict_texts(loaded, split_bundle["val_rows"], split_bundle["joined_val"])
    expected_decisions = predict_with_selection(
        gate,
        selection,
        split_bundle["joined_val"],
        text_scores=predict_text_presence(text, split_bundle["val_rows"]),
    )
    actions = predict_router_actions(router, split_bundle["val_rows"], split_bundle["joined_val"])
    expected = [
        row.texts[action] if bool(decision) else ""
        for row, decision, action in zip(
            split_bundle["val_rows"], expected_decisions, actions
        )
    ]
    assert restored == expected


def test_export_refuses_overwrite_and_rejects_tampered_selection(tmp_path: Path, monkeypatch, split_bundle) -> None:
    import dataclasses

    import xh202615.r12_calibrated_gate as gate_module
    from xh202615.model_export import export_submission_bundle, load_submission_bundle

    _patch_feasible_finite(gate_module, monkeypatch)
    gate, router, text = _fit_stack(split_bundle)
    from xh202615.r12_calibrated_gate import select_on_validation
    from xh202615.r12_candidate_router import predict_router_actions
    from xh202615.r12_text_presence import predict_text_presence

    selection = select_on_validation(
        gate,
        split_bundle["joined_val"],
        split_bundle["val_rows"],
        split_bundle["val_labels"],
        n_boot=10,
        seed=20260807,
        accepted_actions=predict_router_actions(router, split_bundle["val_rows"], split_bundle["joined_val"]),
        text_scores=predict_text_presence(text, split_bundle["val_rows"]),
    )
    kwargs = dict(selection=selection, gate=gate, router=router, text=text, provenance={})

    out = tmp_path / "bundle.pkl"
    export_submission_bundle(out, **kwargs)
    with pytest.raises(FileExistsError):
        export_submission_bundle(out, **kwargs)

    loaded = load_submission_bundle(out)
    tampered = dataclasses.replace(loaded.selection, threshold=-1.0)
    bad = dataclasses.replace(loaded, selection=tampered)
    with pytest.raises(ValueError):
        bad.validate()

    blob = bytearray(pickle.dumps(loaded))
    blob[0] ^= 0xFF
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(bytes(blob))
    with pytest.raises(Exception):
        load_submission_bundle(corrupt)


def test_bundle_supports_frozen_five_way_order_and_rejects_provenance_drift(tmp_path: Path, monkeypatch, split_bundle) -> None:
    """Action width is model-owned; contradictory provenance still fails closed."""
    import dataclasses

    import xh202615.r12_calibrated_gate as gate_module
    from xh202615.model_export import export_submission_bundle
    from xh202615.r12_calibrated_gate import select_on_validation
    from xh202615.r12_candidate_router import R14_ROUTER_ACTIONS, predict_router_actions
    from xh202615.r12_text_presence import predict_text_presence

    _patch_feasible_finite(gate_module, monkeypatch)
    gate, router, text = _fit_stack(split_bundle)

    selection = select_on_validation(
        gate,
        split_bundle["joined_val"],
        split_bundle["val_rows"],
        split_bundle["val_labels"],
        n_boot=10,
        seed=20260807,
        accepted_actions=predict_router_actions(router, split_bundle["val_rows"], split_bundle["joined_val"]),
        text_scores=predict_text_presence(text, split_bundle["val_rows"]),
    )
    from xh202615.r12_candidate_router import fit_train_candidate_router
    five_way_router = fit_train_candidate_router(
        split_bundle["train_rows"],
        split_bundle["joined_train"],
        split_bundle["train_labels"],
        seed=20260807,
        action_order=R14_ROUTER_ACTIONS,
    )
    export_submission_bundle(
        tmp_path / "five-way-bundle.pkl",
        selection=selection,
        gate=gate,
        router=five_way_router,
        text=text,
        provenance={"router_action_order": list(R14_ROUTER_ACTIONS)},
    )
    with pytest.raises(ValueError, match="disagrees with provenance"):
        export_submission_bundle(
            tmp_path / "drifted-bundle.pkl",
            selection=selection,
            gate=gate,
            router=five_way_router,
            text=text,
            provenance={"router_action_order": ["primary"]},
        )


def test_bundle_roundtrip_applies_optional_whisper_override(tmp_path: Path, monkeypatch, split_bundle) -> None:
    import xh202615.r12_calibrated_gate as gate_module
    from xh202615.model_export import (
        export_submission_bundle,
        load_submission_bundle,
        predict_texts,
    )
    from xh202615.r12_calibrated_gate import (
        predict_with_selection,
        select_on_validation,
    )
    from xh202615.r12_candidate_router import (
        R14_ROUTER_ACTIONS,
        fit_train_candidate_router,
        predict_router_actions,
    )
    from xh202615.r15_whisper_override import fit_train_whisper_override
    from xh202615.r12_text_presence import predict_text_presence

    _patch_feasible_finite(gate_module, monkeypatch)
    gate, _, text = _fit_stack(split_bundle)
    train_rows = [replace(row, whisper_text="Whisper覆盖") for row in split_bundle["train_rows"]]
    val_rows = [replace(row, whisper_text="Whisper覆盖") for row in split_bundle["val_rows"]]
    router = fit_train_candidate_router(
        train_rows,
        split_bundle["joined_train"],
        split_bundle["train_labels"],
        seed=20260807,
        action_order=R14_ROUTER_ACTIONS,
    )
    train_actions = predict_router_actions(
        router, train_rows, split_bundle["joined_train"]
    )
    override = fit_train_whisper_override(
        train_rows,
        split_bundle["joined_train"],
        split_bundle["train_labels"],
        train_actions,
        seed=20260807,
    )
    selection = select_on_validation(
        gate,
        split_bundle["joined_val"],
        val_rows,
        split_bundle["val_labels"],
        n_boot=10,
        seed=20260807,
        accepted_actions=predict_router_actions(router, val_rows, split_bundle["joined_val"]),
        text_scores=predict_text_presence(text, val_rows),
    )
    path = tmp_path / "override-bundle.pkl"
    export_submission_bundle(
        path,
        selection=selection,
        gate=gate,
        router=router,
        text=text,
        provenance={"router_action_order": list(R14_ROUTER_ACTIONS)},
        whisper_override=override,
        whisper_override_margin=-1_000_000.0,
    )
    loaded = load_submission_bundle(path)
    outputs = predict_texts(loaded, val_rows, split_bundle["joined_val"])
    decisions = predict_with_selection(
        gate,
        selection,
        split_bundle["joined_val"],
        text_scores=predict_text_presence(text, val_rows),
    )
    assert outputs == ["Whisper覆盖" if decision else "" for decision in decisions]
