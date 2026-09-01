#!/usr/bin/env python3
"""Independently validate and summarize the one-shot AliMeeting evaluation."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.himia_metadata_free import apply_metadata_free_gate
from xh202615.himia_sv_full import gate_decision


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _assert_close(actual: object, expected: object, context: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"mapping mismatch: {context}")
        for key, value in expected.items():
            _assert_close(actual[key], value, f"{context}.{key}")
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            float(actual), expected, rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError(f"numeric mismatch: {context}")
    elif actual != expected:
        raise ValueError(f"value mismatch: {context}: {actual!r} != {expected!r}")


def _eer(scores: np.ndarray, labels: np.ndarray) -> float | None:
    if not np.any(labels == 1) or not np.any(labels == 0):
        return None
    best = None
    for threshold in np.r_[np.inf, np.unique(scores)[::-1], -np.inf]:
        accepted = scores >= threshold
        far = float(np.mean(accepted[labels == 0]))
        frr = float(np.mean(~accepted[labels == 1]))
        candidate = (abs(far - frr), 0.5 * (far + frr))
        if best is None or candidate < best:
            best = candidate
    return best[1]


def _metrics(rows: list[dict[str, str]]) -> dict[str, object]:
    labels = np.asarray([1 if row["label"] == "target" else 0 for row in rows])
    scores = np.asarray([float(row["score"]) for row in rows])
    low = np.asarray([float(row["low_threshold"]) for row in rows])
    high = np.asarray([float(row["high_threshold"]) for row in rows])
    positive = labels == 1
    negative = ~positive
    accepted = scores >= high
    rejected = scores <= low
    binary_accept = scores >= 0.5 * (low + high)
    decided = accepted | rejected
    return {
        "count": len(rows),
        "target_n": int(np.sum(positive)),
        "impostor_n": int(np.sum(negative)),
        "far": float(np.mean(binary_accept[negative])) if np.any(negative) else None,
        "frr": float(np.mean(~binary_accept[positive])) if np.any(positive) else None,
        "cfar": float(np.mean(accepted[negative])) if np.any(negative) else None,
        "cfrr": float(np.mean(rejected[positive])) if np.any(positive) else None,
        "coverage": float(np.mean(decided)),
        "route_rate": float(np.mean(~decided)),
        "eer": _eer(scores, labels),
    }


def _quantiles(rows: list[dict[str, str]], label: str) -> dict[str, float]:
    values = np.asarray([float(row["score"]) for row in rows if row["label"] == label])
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
    }


def main() -> int:
    config = json.loads((REPO_ROOT / "configs/alimeeting_fresh_holdout_v1.json").read_text())
    output_dir = REPO_ROOT / config["output_dir"]
    evaluation_dir = output_dir / "evaluation"
    manifest_dir = REPO_ROOT / config["manifest_dir"]
    pre = json.loads((output_dir / "pre_evaluation_validation.json").read_text())
    seal_path = output_dir / "freeze/freeze_seal.json"
    if pre["status"] != "PRE_EVALUATION_PASS" or pre["freeze_seal_sha256"] != sha256_file(seal_path):
        raise ValueError("evaluation is not bound to the validated freeze")
    seal = json.loads(seal_path.read_text())
    for relative, expected in seal["sealed_files"].items():
        path = Path(relative)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"sealed input changed after evaluation: {relative}")

    target_manifest = _rows(manifest_dir / "target_trials.csv")
    impostor_manifest = _rows(manifest_dir / "impostor_trials.csv")
    manifest = {row["trial_id"]: row for row in target_manifest + impostor_manifest}
    scores = _rows(evaluation_dir / "score_distribution.csv")
    systems = ("CURRENT_OFFICIAL_GATE", "diverse5_mean_raw")
    if len(scores) != 26560 or Counter(row["system"] for row in scores) != Counter({name: 13280 for name in systems}):
        raise ValueError("evaluation score row count mismatch")
    for system in systems:
        if {row["trial_id"] for row in scores if row["system"] == system} != set(manifest):
            raise ValueError(f"{system} does not cover the exact frozen trials")

    official_gate = json.loads((REPO_ROOT / config["systems"]["CURRENT_OFFICIAL_GATE"]["locked_gate"]).read_text())
    challenger = json.loads((REPO_ROOT / config["systems"]["diverse5_mean_raw"]["locked_candidate"]).read_text())
    challenger_low = float(challenger["calibration"]["low_reject_threshold"])
    challenger_high = float(challenger["calibration"]["high_accept_threshold"])
    by_trial: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in scores:
        frozen = manifest[row["trial_id"]]
        for field in (
            "owner_id", "test_id", "source_group_id", "test_speaker_id", "label",
            "meeting_id", "channel", "duration",
        ):
            if row[field] != frozen[field]:
                raise ValueError(f"score/manifest mismatch: {row['trial_id']}:{field}")
        if row["system"] == "CURRENT_OFFICIAL_GATE":
            low, high = apply_metadata_free_gate(official_gate, [{
                "rms_dbfs": float(row["rms_dbfs"]),
                "dynamic_range_db": float(row["dynamic_range_db"]),
            }])
            expected_low, expected_high = float(low[0]), float(high[0])
        else:
            expected_low, expected_high = challenger_low, challenger_high
        if not math.isclose(float(row["low_threshold"]), expected_low) or not math.isclose(
            float(row["high_threshold"]), expected_high
        ):
            raise ValueError(f"threshold changed: {row['trial_id']}:{row['system']}")
        if row["decision"] != gate_decision(float(row["score"]), low=expected_low, high=expected_high):
            raise ValueError(f"decision mismatch: {row['trial_id']}:{row['system']}")
        by_trial[row["trial_id"]][row["system"]] = row
    for trial, values in by_trial.items():
        if not math.isclose(
            float(values[systems[0]]["score"]), float(values[systems[1]]["score"]),
            rel_tol=0.0, abs_tol=1e-12,
        ):
            raise ValueError(f"systems unexpectedly use different raw scores: {trial}")

    metrics = json.loads((evaluation_dir / "metrics.json").read_text())
    recomputed_overall = {
        system: _metrics([row for row in scores if row["system"] == system]) for system in systems
    }
    _assert_close(metrics["overall"], recomputed_overall, "overall")
    recomputed_channels = {
        system: {
            str(channel): _metrics([
                row for row in scores if row["system"] == system and row["channel"] == str(channel)
            ])
            for channel in range(8)
        }
        for system in systems
    }
    _assert_close(metrics["by_channel"], recomputed_channels, "by_channel")
    meetings = sorted({row["meeting_id"] for row in scores})
    recomputed_meetings = {
        system: {
            meeting: _metrics([
                row for row in scores if row["system"] == system and row["meeting_id"] == meeting
            ])
            for meeting in meetings
        }
        for system in systems
    }
    _assert_close(metrics["by_meeting"], recomputed_meetings, "by_meeting")
    if metrics["status"] != {"CURRENT_OFFICIAL_GATE": "FAIL", "diverse5_mean_raw": "FAIL"}:
        raise ValueError("frozen decision mismatch")
    if metrics["fresh_holdout_used_for_tuning"] is not False or metrics["main_inference_modified"] is not False:
        raise ValueError("evaluation policy boundary changed")
    if metrics["secondary_resolver_unlock_allowed"] is not False:
        raise ValueError("failed evaluation illegally unlocks the resolver")

    errors = _rows(evaluation_dir / "errors.csv")
    expected_errors = {
        (row["system"], row["trial_id"])
        for row in scores
        if (row["label"] == "impostor" and row["decision"] == "accept")
        or (row["label"] == "target" and row["decision"] == "reject")
    }
    if {(row["system"], row["trial_id"]) for row in errors} != expected_errors:
        raise ValueError("error table is not the exact confident-error subset")

    score_distributions = {
        "target": _quantiles([row for row in scores if row["system"] == systems[0]], "target"),
        "impostor": _quantiles([row for row in scores if row["system"] == systems[0]], "impostor"),
    }
    official_errors = [row for row in errors if row["system"] == systems[0]]
    challenger_errors = [row for row in errors if row["system"] == systems[1]]
    attribution = {
        "official": {
            "confident_false_accepts": sum(row["label"] == "impostor" for row in official_errors),
            "confident_false_rejects": sum(row["label"] == "target" for row in official_errors),
            "top_false_accept_speakers": Counter(
                row["test_speaker_id"] for row in official_errors if row["label"] == "impostor"
            ).most_common(5),
            "top_false_reject_speakers": Counter(
                row["test_speaker_id"] for row in official_errors if row["label"] == "target"
            ).most_common(5),
        },
        "challenger": {
            "confident_false_accepts": sum(row["label"] == "impostor" for row in challenger_errors),
            "confident_false_rejects": sum(row["label"] == "target" for row in challenger_errors),
            "top_false_reject_speakers": Counter(
                row["test_speaker_id"] for row in challenger_errors if row["label"] == "target"
            ).most_common(5),
        },
    }
    artifact_names = (
        "metrics.json", "condition_metrics.csv", "speaker_metrics.csv", "meeting_metrics.csv",
        "channel_metrics.csv", "score_distribution.csv", "errors.csv",
    )
    validation = {
        "schema_version": "alimeeting_locked_evaluation_validation_v1",
        "artifact_validation": "PASS",
        "status": metrics["status"],
        "overall": recomputed_overall,
        "score_distributions": score_distributions,
        "error_attribution": attribution,
        "artifacts": {
            name: {"sha256": sha256_file(evaluation_dir / name), "size_bytes": (evaluation_dir / name).stat().st_size}
            for name in artifact_names
        },
        "freeze_seal_sha256": sha256_file(seal_path),
        "same_raw_scores_for_both_systems": True,
        "fresh_holdout_used_for_tuning": False,
        "main_inference_modified": False,
        "secondary_resolver_unlock_allowed": False,
    }
    validation_path = evaluation_dir / "validation_report.json"
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    official = recomputed_overall[systems[0]]
    other = recomputed_overall[systems[1]]
    report = f"""# AliMeeting FINAL LOCKED EVALUATION REPORT

## Final decision

| System | Decision | FAR | FRR | cFAR | cFRR | Coverage | EER |
|---|---|---:|---:|---:|---:|---:|---:|
| CURRENT_OFFICIAL_GATE | **FAIL** | {official['far']:.2%} | {official['frr']:.2%} | {official['cfar']:.2%} | {official['cfrr']:.2%} | {official['coverage']:.2%} | {official['eer']:.2%} |
| diverse5_mean + raw | **FAIL** | {other['far']:.2%} | {other['frr']:.2%} | {other['cfar']:.2%} | {other['cfrr']:.2%} | {other['coverage']:.2%} | {other['eer']:.2%} |

Both systems fail the frozen cFAR <=1%, cFRR <=1%, coverage >=65% gates. This is a one-shot result from 1,600 target and 11,680 impostor trials. No holdout-side parameter was changed.

## Challenger comparison

The challenger reduces cFAR from {official['cfar']:.2%} to {other['cfar']:.2%} and binary FAR from {official['far']:.2%} to {other['far']:.2%}, but cFRR rises from {official['cfrr']:.2%} to {other['cfrr']:.2%} and binary FRR rises from {official['frr']:.2%} to {other['frr']:.2%}. It is not a general improvement.

Both systems use the same five model-independent near-field segments, the same centroid, and the same raw cosine scores on AliMeeting; their EER is therefore identical. The observed difference is caused by their already-frozen threshold policies, not improved AliMeeting embedding separability. AliMeeting contains no demonstrated cross-session diversity, so the development name `diverse5` must not be interpreted as cross-session evidence here.

## Score distribution

| Label | Mean | Std | p05 | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| target | {score_distributions['target']['mean']:.4f} | {score_distributions['target']['std']:.4f} | {score_distributions['target']['p05']:.4f} | {score_distributions['target']['p50']:.4f} | {score_distributions['target']['p95']:.4f} | {score_distributions['target']['p99']:.4f} |
| impostor | {score_distributions['impostor']['mean']:.4f} | {score_distributions['impostor']['std']:.4f} | {score_distributions['impostor']['p05']:.4f} | {score_distributions['impostor']['p50']:.4f} | {score_distributions['impostor']['p95']:.4f} | {score_distributions['impostor']['p99']:.4f} |

The impostor p99 is {score_distributions['impostor']['p99']:.4f}, inside the range of the official high-accept thresholds (approximately 0.321--0.405). The target p05 is {score_distributions['target']['p05']:.4f}, close to or below the challenger's low threshold 0.2862. This is a two-sided cross-domain tail problem rather than a clean threshold-only win.

## Error attribution

CURRENT_OFFICIAL_GATE has {attribution['official']['confident_false_accepts']} confident false accepts and {attribution['official']['confident_false_rejects']} confident false rejects.

- Hardest impostor speaker: SPK8069, cFAR 8.00% (64 errors), followed by SPK8003, cFAR 4.25% (34 errors).
- Hardest target speaker: SPK8049, cFRR 12.50% (20 errors), followed by SPK8054, cFRR 4.38% (7 errors).
- Hardest FAR meeting: R8007_M8011, cFAR 3.29%.
- Hardest FRR meeting: R8008_M8013, cFRR 12.50%.
- Channel 5 has the highest official cFAR at 1.51%; channel 4 has the highest official cFRR at 3.00%. All eight channels fail at least one gate.
- All 30 official confident false rejects occur in short-duration segments. Medium-duration speech carries most confident false accepts (81/132).

The challenger produces zero confident false accepts, but 61 confident false rejects. SPK8049 contributes 36 and SPK8054 contributes 16; short segments contribute 58/61. Every channel has challenger cFRR between 2% and 6%.

## Far-field interpretation

The protocol has no frozen near-field target-test arm, so it cannot quantify a direct near-vs-far degradation delta. It does establish that near-field enrollment to real far-field test is not stable enough at the frozen gates, with failures concentrated by speaker and meeting rather than one universally bad channel.

## Eligibility and limitations

- AliMeeting remains a `PUBLIC CROSS-DEVICE HOLDOUT`; pretraining exposure is `UNKNOWN` because a complete file-level CN-Celeb training manifest is unavailable.
- All speakers occur in only one meeting. This is same-meeting cross-device evidence, not cross-session/cross-date evidence.
- Eight synchronous channels are correlated and share source-group IDs.
- Meeting R8009_M8018 contains target trials but no impostor trials under the frozen owner/non-owner partition, so meeting-wise FAR is undefined there; this does not affect the already-failed overall decision.

## System decision

- Support secondary gray-zone resolver development: **NO** under the frozen promotion rule.
- Secondary resolver unlock: **NO**.
- Main inference, DatasetA flow, and Overall=0.81 baseline modified: **NO**.
- Fresh holdout calibration or threshold adjustment performed: **NO**.

Development-side follow-up may study hard-negative mining for SPK8069/SPK8003-like confusions and short/far-field target robustness for SPK8049/SPK8054-like failures, but AliMeeting labels and scores must not be reused for fitting or candidate selection.
"""
    (output_dir / "FINAL_LOCKED_EVALUATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "artifact_validation": "PASS",
        "status": metrics["status"],
        "official": official,
        "challenger": other,
        "secondary_resolver_unlock_allowed": False,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
