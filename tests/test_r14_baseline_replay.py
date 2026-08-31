"""Contracts for R14-0 baseline replay and the router diagnostics helper."""

from __future__ import annotations

import json

import numpy as np
import pytest

from xh202615.r10_selector import CandidateRow
from xh202615.r11_pvad_oracle import JoinedPvadRow


class _EqualRegressor:
    def predict(self, matrix):
        return np.zeros(matrix.shape[0], dtype=np.float64)


def _candidate(sample_id: str, group: str, texts: dict[str, str]) -> CandidateRow:
    return CandidateRow(
        id=sample_id, split="validation", label=None,
        r3_text=texts.get("r3", ""),
        primary_text=texts.get("primary", ""),
        energy_text=texts.get("energy", ""),
        tse_text=texts.get("tse", ""),
        sensevoice_text=texts.get("sensevoice", ""),
        audio_features={}, original_command_audio=None,
        source_digest="diag", dedup_sources={},
    )


def _joined(sample_id: str, group: str) -> JoinedPvadRow:
    return JoinedPvadRow(
        id=sample_id, group=group, target_present=1,
        pvad={"pv": 0.5}, e0={"e0": 0.5}, source_digest="diag",
    )


def _equal_score_router(rows: list[CandidateRow], joined: list[JoinedPvadRow]):
    from xh202615.r12_candidate_router import TrainCandidateRouter, build_router_matrix

    _, _, schema = build_router_matrix(rows[:1], joined[:1])
    return TrainCandidateRouter(
        feature_schema=schema, model=_EqualRegressor(),
        fit_row_count=0, fit_group_count=0, seed=20260812,
    )


def _diag_rows() -> tuple[list[CandidateRow], list[JoinedPvadRow], dict[str, str | None]]:
    rows: list[CandidateRow] = []
    joined: list[JoinedPvadRow] = []
    labels: dict[str, str | None] = {}
    # Six positives whose primary transcription is exact; two negatives.
    for index in range(6):
        sample_id = f"p{index}"
        rows.append(_candidate(sample_id, "g0", {"primary": "甲", "r3": "乙", "tse": "乙", "energy": "乙"}))
        joined.append(_joined(sample_id, "g0"))
        labels[sample_id] = "甲"
    for index in range(2):
        sample_id = f"n{index}"
        rows.append(_candidate(sample_id, "g0", {"primary": "", "r3": "", "tse": "", "energy": ""}))
        joined.append(_joined(sample_id, "g0"))
        labels[sample_id] = None
    return rows, joined, labels


def test_router_diagnostics_constant_router_hits_oracle_with_zero_regret() -> None:
    from xh202615.r12_candidate_router import ROUTER_ACTIONS, compute_router_diagnostics

    rows, joined, labels = _diag_rows()
    router = _equal_score_router(rows, joined)
    diagnostics = compute_router_diagnostics(router, rows, joined, labels)

    assert diagnostics["router_action_order"] == list(ROUTER_ACTIONS)
    assert diagnostics["row_count"] == 8
    assert diagnostics["positive_count"] == 6
    assert diagnostics["action_counts"][ROUTER_ACTIONS[0]] == 8
    assert sum(diagnostics["action_counts"].values()) == 8
    assert diagnostics["action_counts_positives"][ROUTER_ACTIONS[0]] == 6
    # Every candidate transcription of the oracle is exact for the primary slot,
    # so a constant router that always picks the first action is oracle-perfect.
    assert diagnostics["router_oracle_hit_rate"] == 1.0
    assert diagnostics["mean_router_regret"] == 0.0
    assert diagnostics["per_action_mean_cer_positives"][ROUTER_ACTIONS[0]] == 0.0
    sensevoice = diagnostics["sensevoice"]
    assert sensevoice["in_action_order"] == ("sensevoice" in ROUTER_ACTIONS)
    assert sensevoice["selected_count"] == 0
    assert sensevoice["unique_best_recovered"] == 0


def test_router_diagnostics_counts_unique_best_and_regret() -> None:
    from xh202615.r12_candidate_router import ROUTER_ACTIONS, compute_router_diagnostics

    rows, joined, labels = _diag_rows()
    # Break the primary slot so the exact oracle moves to another action;
    # the constant router keeps picking the first action and must regret.
    broken = [
        _candidate(
            row.id, "g0",
            {"primary": "丙", "r3": "丙", "tse": ("甲" if row.id.startswith("p") else ""),
             "energy": "丙"},
        )
        if row.id.startswith("p") else row
        for row in rows
    ]
    router = _equal_score_router(broken, joined)
    diagnostics = compute_router_diagnostics(router, broken, joined, labels)

    tse_index = ROUTER_ACTIONS.index("tse")
    assert tse_index != 0
    assert diagnostics["router_oracle_hit_rate"] == 0.0
    assert diagnostics["mean_router_regret"] == 1.0
    assert diagnostics["per_action_mean_cer_positives"]["tse"] == 0.0
    assert diagnostics["per_action_mean_cer_positives"][ROUTER_ACTIONS[0]] == 1.0
    assert diagnostics["sensevoice"]["in_action_order"] == ("sensevoice" in ROUTER_ACTIONS)


def test_router_diagnostics_requires_matching_rows_and_labels() -> None:
    from xh202615.r12_candidate_router import compute_router_diagnostics

    rows, joined, labels = _diag_rows()
    router = _equal_score_router(rows, joined)
    with pytest.raises(ValueError, match="matching ordered IDs"):
        compute_router_diagnostics(router, rows, joined[:2], labels)
    with pytest.raises(ValueError, match="exactly cover"):
        compute_router_diagnostics(router, rows, joined, labels | {"extra": None})


def test_baseline_replay_publishes_consistent_report(tmp_path) -> None:
    from scripts.r12_dataa_internal_eval import main as internal_main
    from scripts.r14_baseline_replay import main as replay_main
    from tests.test_r12_dataa_internal_eval import _full_protocol_fixture

    paths = _full_protocol_fixture(tmp_path)
    common = [
        "--canonical-input-jsonl", str(paths["canonical"]),
        "--lineage", str(paths["lineage"]),
        "--split-manifest", str(paths["split"]),
        "--cache-root", str(paths["cache"]),
        "--train-labels", str(paths["train"]),
        "--validation-labels", str(paths["validation"]),
        "--bootstrap-count", "5",
    ]
    assert internal_main(["select", *common, "--selection-output", str(paths["selection"])]) == 0

    output_root = tmp_path / "baseline_replay"
    assert replay_main(["--selection-input", str(paths["selection"]), "--output-root", str(output_root), *common]) == 0
    assert {path.name for path in output_root.iterdir()} == {
        "baseline_summary.json",
        "baseline_predictions.jsonl",
        "baseline_metrics.json",
        "baseline_artifact_digest.txt",
    }
    selection = json.loads(paths["selection"].read_text(encoding="utf-8"))
    summary = json.loads((output_root / "baseline_summary.json").read_text(encoding="utf-8"))
    frozen_raw = selection["selection"]["validation_raw_metrics"]
    assert summary["validation_overall"] == pytest.approx(frozen_raw["overall"])
    assert summary["cer"] == pytest.approx(frozen_raw["cer"])
    assert summary["rr"] == pytest.approx(frozen_raw["rr"])
    assert summary["router_actions"] == selection["selection"]["router"]["action_order"]
    assert summary["false_reject_count"] + summary["positive_count"] >= summary["positive_count"]
    predictions = [
        json.loads(line)
        for line in (output_root / "baseline_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(predictions) == summary["positive_count"] + summary["negative_count"]
    assert all("reference" not in row and "label" not in row for row in predictions)

    with pytest.raises(FileExistsError):
        replay_main(["--selection-input", str(paths["selection"]), "--output-root", str(output_root), *common])


def test_baseline_replay_rejects_foreign_router_action_order(tmp_path) -> None:
    from scripts.r12_dataa_internal_eval import main as internal_main
    from scripts.r14_baseline_replay import main as replay_main
    from tests.test_r12_dataa_internal_eval import _full_protocol_fixture

    paths = _full_protocol_fixture(tmp_path)
    common = [
        "--canonical-input-jsonl", str(paths["canonical"]),
        "--lineage", str(paths["lineage"]),
        "--split-manifest", str(paths["split"]),
        "--cache-root", str(paths["cache"]),
        "--train-labels", str(paths["train"]),
        "--validation-labels", str(paths["validation"]),
        "--bootstrap-count", "5",
    ]
    assert internal_main(["select", *common, "--selection-output", str(paths["selection"])]) == 0

    artifact = json.loads(paths["selection"].read_text(encoding="utf-8"))
    artifact["selection"]["router"]["action_order"] = ["not", "the", "frozen", "order"]
    # Re-sign the payload digest so the tamper reaches the action-order check
    # instead of being caught earlier by the artifact-level digest gate.
    from scripts.r12_dataa_internal_eval import _json_sha

    artifact["selection_sha256"] = _json_sha(artifact["selection"])
    tampered = tmp_path / "tampered_selection.json"
    tampered.write_text(json.dumps(artifact, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="action order"):
        replay_main([
            "--selection-input", str(tampered), "--output-root", str(tmp_path / "out"), *common,
        ])
