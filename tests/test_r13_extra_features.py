"""Contract tests for the R13 extra feature family and its cache."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from tests.test_r11_pvad_oracle import _fixture, _full_cpu_manifest
from xh202615.asr_confidence import (
    CONFIDENCE_PROFILE_FIELDS,
    EXTRA_CONFIDENCE_FIELDS,
)
from xh202615.r11_pvad_oracle import JoinedPvadRow, join_pvad_e0_rows
from xh202615.r12_calibrated_gate import (
    FITTING_FEATURE_SCHEMA,
    _build_matrix,
    fit_train_calibrated_gate,
)
from xh202615.r13_extra_features import (
    EXTRA_FITTING_FEATURE_SCHEMA,
    EXTRA_MANIFEST,
    EXTRA_RAW_FIELDS,
    EXTRA_SCHEMA_VERSION,
    V3_FITTING_FEATURE_SCHEMA,
    attach_extra_rows,
    extra_fitting_values,
    extra_identity_payload,
    load_extra_cache,
    schema_digest,
)
from xh202615.speaker_sequence import SPEAKER_SEQ_FIELDS


SEED = 20260812


def test_extra_raw_fields_cover_both_families():
    expected_conf = {
        f"{source}_{name}"
        for source in ("primary", "energy", "tse")
        for name in CONFIDENCE_PROFILE_FIELDS
    }
    assert set(EXTRA_CONFIDENCE_FIELDS) == expected_conf
    assert set(EXTRA_RAW_FIELDS) == expected_conf | {f"spk_{name}" for name in SPEAKER_SEQ_FIELDS}


def test_fitting_schema_interleaves_missing_flags():
    for index, name in enumerate(EXTRA_RAW_FIELDS):
        assert EXTRA_FITTING_FEATURE_SCHEMA[2 * index] == name
        assert EXTRA_FITTING_FEATURE_SCHEMA[2 * index + 1] == f"{name}_missing"
    assert V3_FITTING_FEATURE_SCHEMA == (*FITTING_FEATURE_SCHEMA, *EXTRA_FITTING_FEATURE_SCHEMA)
    # v3 and v2 digests must differ so artifacts stay mutually fail-closed.
    assert schema_digest(V3_FITTING_FEATURE_SCHEMA) != schema_digest(FITTING_FEATURE_SCHEMA)


def test_extra_fitting_values_missing_flags():
    values = extra_fitting_values({"primary_top1_mean": 0.9, "spk_wake_command_sim": float("nan")})
    assert values["primary_top1_mean"] == 0.9
    assert values["primary_top1_mean_missing"] == 0.0
    assert values["spk_wake_command_sim"] == 0.0
    assert values["spk_wake_command_sim_missing"] == 1.0
    absent = extra_fitting_values({})
    assert absent["tse_entropy_mean"] == 0.0
    assert absent["tse_entropy_mean_missing"] == 1.0
    assert set(values) == set(EXTRA_FITTING_FEATURE_SCHEMA)


# ---------------------------------------------------------------------------
# Cache package contract
# ---------------------------------------------------------------------------

def _write_cache(root, records: list[dict], *, ids: list[str] | None = None):
    from xh202615.r13_extra_features import EXTRA_FEATURES, EXTRA_ARTIFACT_KIND

    lines = []
    per_id = {}
    for record in records:
        line = json.dumps(
            {"id": record["id"], "features": record["features"]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        lines.append(line)
        per_id[record["id"]] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    (root / EXTRA_FEATURES).write_text(
        "\n".join(lines) + "\n" if lines else "", encoding="utf-8"
    )
    selected_ids = ids if ids is not None else [record["id"] for record in records]
    manifest = {
        "artifact_kind": EXTRA_ARTIFACT_KIND,
        "schema_version": EXTRA_SCHEMA_VERSION,
        "feature_schema": list(EXTRA_RAW_FIELDS),
        "feature_schema_sha256": schema_digest(EXTRA_RAW_FIELDS),
        "identity": extra_identity_payload("test-model", chunk_sec=1.0, max_chunks=8),
        "coverage": {
            "selected": {
                "ids": selected_ids,
                "count": len(selected_ids),
                "id_sha256": hashlib.sha256(("\n".join(selected_ids) + "\n").encode("utf-8")).hexdigest(),
            }
        },
        "records_sha256": hashlib.sha256(
            (("\n".join(lines) + "\n") if lines else "").encode("utf-8")
        ).hexdigest(),
        "per_id_record_sha256": per_id,
    }
    (root / EXTRA_MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return manifest


def _sample_features() -> dict[str, float]:
    return {
        "primary_top1_mean": 0.91,
        "tse_entropy_mean": 1.2,
        "spk_wake_command_sim": 0.55,
    }


def test_cache_roundtrip_and_tamper_detection(tmp_path):
    records = [
        {"id": "1", "features": _sample_features()},
        {"id": "2", "features": {}},
    ]
    _write_cache(tmp_path / "cache", records)
    loaded, manifest = load_extra_cache(tmp_path / "cache")
    assert set(loaded) == {"1", "2"}
    assert loaded["1"]["primary_top1_mean"] == pytest.approx(0.91)
    assert loaded["2"] == {}

    # Tampering the records file AFTER signing must break the records digest.
    import copy

    _write_cache(tmp_path / "tampered", copy.deepcopy(records))
    tampered_path = tmp_path / "tampered" / "extra_features.jsonl"
    tampered_path.write_text(
        tampered_path.read_text(encoding="utf-8").replace("0.91", "0.5"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="records digest"):
        load_extra_cache(tmp_path / "tampered")

    # Coverage drift (manifest ids disagree with records) must fail.
    _write_cache(tmp_path / "drift", records, ids=["1", "2", "3"])
    with pytest.raises(ValueError, match="coverage"):
        load_extra_cache(tmp_path / "drift")

    # Unknown field names are rejected (schema drift fail-closed).
    bad = [{"id": "1", "features": {"not_a_field": 1.0}}]
    _write_cache(tmp_path / "unknown", bad)
    with pytest.raises(ValueError, match="unknown fields"):
        load_extra_cache(tmp_path / "unknown")


def test_attach_extra_rows_requires_exact_coverage(tmp_path):
    rows, labels, groups, cache, _ = _fixture()
    manifest = _full_cpu_manifest(cache)
    joined = join_pvad_e0_rows(rows, labels, groups, cache, manifest)

    records = {row.id: _sample_features() for row in joined}
    records["404"] = {}
    with pytest.raises(ValueError, match="coverage mismatch"):
        attach_extra_rows(joined, records)

    records.pop("404")
    attached = attach_extra_rows(joined, records)
    assert len(attached) == len(joined)
    first = attached[0]
    assert first.extra["primary_top1_mean"] == pytest.approx(0.91)
    assert first.extra["primary_top1_mean_missing"] == 0.0
    assert first.extra["spk_wake_command_sim_missing"] == 0.0
    assert first.extra["tse_entropy_mean"] == pytest.approx(1.2)
    # Fields absent from the record become explicit missing flags.
    assert first.extra["spk_chunk_sim_mean"] == 0.0
    assert first.extra["spk_chunk_sim_mean_missing"] == 1.0
    # Original rows untouched (immutable join).
    assert joined[0].extra == {}


# ---------------------------------------------------------------------------
# Gate integration: extra schema changes the digest and the matrix source
# ---------------------------------------------------------------------------

def _extra_schema_small() -> tuple[str, ...]:
    return ("primary_top1_mean", "primary_top1_mean_missing", "spk_wake_command_sim", "spk_wake_command_sim_missing")


def test_gate_extra_schema_changes_digest_and_matrix():
    rows, labels, groups, cache, _ = _fixture()
    manifest = _full_cpu_manifest(cache)
    joined = join_pvad_e0_rows(rows, labels, groups, cache, manifest)
    extra_schema = _extra_schema_small()
    attached = []
    for row in joined:
        extra = {
            "primary_top1_mean": 0.8,
            "primary_top1_mean_missing": 0.0,
            "spk_wake_command_sim": 0.4,
            "spk_wake_command_sim_missing": 0.0,
        }
        attached.append(JoinedPvadRow(row.id, row.group, row.target_present, row.pvad, row.e0, row.source_digest, extra))

    trained_v2 = fit_train_calibrated_gate(joined, seed=SEED)
    trained_v3 = fit_train_calibrated_gate(attached, seed=SEED, extra_schema=extra_schema)
    assert trained_v3.feature_schema == (*FITTING_FEATURE_SCHEMA, *extra_schema)
    assert trained_v3.feature_schema_digest != trained_v2.feature_schema_digest

    X = _build_matrix(attached, trained_v3.feature_schema)
    assert X.shape == (len(attached), len(trained_v3.feature_schema))
    extra_columns = [trained_v3.feature_schema.index(name) for name in extra_schema]
    assert np.allclose(X[:, extra_columns[0]], 0.8)
    assert np.allclose(X[:, extra_columns[2]], 0.4)

    # A schema name absent from pvad/e0/extra is a contract violation.
    with pytest.raises(ValueError, match="missing from pvad/e0/extra"):
        _build_matrix(attached, (*trained_v3.feature_schema, "nonexistent_column"))

    # Overlapping extra schema is rejected up front.
    with pytest.raises(ValueError, match="overlaps"):
        fit_train_calibrated_gate(
            attached, seed=SEED, extra_schema=("cmd_duration_sec", "cmd_duration_sec_missing")
        )
    with pytest.raises(ValueError, match="non-empty"):
        fit_train_calibrated_gate(attached, seed=SEED, extra_schema=())
