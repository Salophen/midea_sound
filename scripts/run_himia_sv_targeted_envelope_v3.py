#!/usr/bin/env python3
"""Apply cross-microphone dev envelopes to pre-identified high-risk microphones."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.himia_sv import conditioned_dual_threshold_metrics
from xh202615.himia_sv_full import gate_decision, sha256_file
from xh202615.himia_sv_robust import cross_microphone_envelope, effective_threshold

SCHEMA_VERSION = "himia_sv_targeted_envelope_v3"


def _writer(path: Path, fields: list[str]):
    temp = path.with_suffix(path.suffix + ".tmp")
    handle = temp.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer, temp


def _metrics(values: dict[str, list[float]]) -> dict[str, float]:
    return dict(
        conditioned_dual_threshold_metrics(
            values["scores"], values["labels"], values["low"], values["high"]
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs/himia_sv_targeted_envelope_v3.json"
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected targeted envelope schema")
    source_dir = (REPO_ROOT / config["source_robust_run"]).resolve(strict=True)
    baseline_dir = (REPO_ROOT / config["baseline_run"]).resolve(strict=True)
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))
    thresholds = json.loads((source_dir / "locked_thresholds.json").read_text())
    protocols = tuple(sorted(thresholds))
    mics = tuple(sorted(next(iter(thresholds.values()))))
    points = tuple(config["test_points"])
    target_protocol = config["target_protocol"]
    target_mics = tuple(config["target_mics"])
    envelopes = {
        target_protocol: cross_microphone_envelope(
            thresholds, protocol=target_protocol, points=points
        )
    }
    policy = {
        "schema_version": SCHEMA_VERSION,
        "source_threshold_sha256": sha256_file(source_dir / "locked_thresholds.json"),
        "target_protocol": target_protocol,
        "target_mics": list(target_mics),
        "test_points": list(points),
        "envelopes": envelopes,
        "fallback": "protocol_mic_distance_ucb",
    }
    policy_path = output_dir / "locked_policy.json"
    policy_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    route_fields = [
        "trial_id", "protocol", "mic", "test_point", "enroll_ref", "test_ref",
        "enroll_speaker", "test_speaker", "official_label", "cosine_score",
        "low_threshold", "high_threshold", "decision", "threshold_source", "route_reason",
    ]
    override_fields = route_fields[:-1] + ["previous_decision", "override_reason"]
    routes_path = output_dir / "gray_zone_routes.csv"
    overrides_path = output_dir / "decision_overrides.csv"
    route_handle, route_writer, route_temp = _writer(routes_path, route_fields)
    override_handle, override_writer, override_temp = _writer(overrides_path, override_fields)
    accumulators = defaultdict(lambda: {"scores": [], "labels": [], "low": [], "high": []})
    decision_counts = {"accept": 0, "reject": 0, "route": 0}
    override_count = 0
    source_scores = source_dir / "test_scores.csv"
    with source_scores.open(encoding="utf-8", newline="") as source_handle:
        for row in csv.DictReader(source_handle):
            protocol, mic, point = row["protocol"], row["mic"], row["test_point"]
            low, high, threshold_source = effective_threshold(
                thresholds,
                envelopes,
                protocol=protocol,
                mic=mic,
                point=point,
                target_protocol=target_protocol,
                target_mics=target_mics,
            )
            score = float(row["cosine_score"])
            decision = gate_decision(score, low=low, high=high)
            common = {
                "trial_id": row["trial_id"],
                "protocol": protocol,
                "mic": mic,
                "test_point": point,
                "enroll_ref": row["enroll_ref"],
                "test_ref": row["test_ref"],
                "enroll_speaker": row["enroll_speaker"],
                "test_speaker": row["test_speaker"],
                "official_label": row["official_label"],
                "cosine_score": score,
                "low_threshold": low,
                "high_threshold": high,
                "decision": decision,
                "threshold_source": threshold_source,
            }
            if decision == "route":
                route_writer.writerow(
                    {**common, "route_reason": "score_between_effective_robust_thresholds"}
                )
            if decision != row["decision"]:
                override_writer.writerow(
                    {
                        **common,
                        "previous_decision": row["decision"],
                        "override_reason": "preidentified_high_risk_mic_uses_cross_mic_dev_envelope",
                    }
                )
                override_count += 1
            decision_counts[decision] += 1
            label = 1 if row["official_label"] == "target" else 0
            for key in (("combined",), (protocol,), (protocol, mic)):
                values = accumulators[key]
                values["scores"].append(score)
                values["labels"].append(label)
                values["low"].append(low)
                values["high"].append(high)
    route_handle.close()
    override_handle.close()
    route_temp.replace(routes_path)
    override_temp.replace(overrides_path)

    test = {
        "combined": _metrics(accumulators[("combined",)]),
        "by_protocol": {protocol: _metrics(accumulators[(protocol,)]) for protocol in protocols},
        "by_protocol_mic": {
            protocol: {mic: _metrics(accumulators[(protocol, mic)]) for mic in mics}
            for protocol in protocols
        },
    }
    baseline = json.loads((baseline_dir / "summary.json").read_text())["test"]["combined"]["dual"]
    robust_v2 = json.loads((source_dir / "summary.json").read_text())["test"]["combined"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "config": config,
        "policy": {
            "thresholds_computed_from_dev_only": True,
            "target_mics_preidentified_from_baseline_test": True,
            "current_test_reused_for_iterative_evaluation": True,
            "promotion_requires_fresh_holdout": bool(config["promotion_requires_fresh_holdout"]),
            "downloads_performed": False,
            "competition_data_used": False,
            "main_inference_changed": False,
        },
        "counts": {
            "test_trials": sum(decision_counts.values()),
            "decision_counts": decision_counts,
            "decision_overrides": override_count,
        },
        "test": test,
        "comparison": {
            "v1_baseline": baseline,
            "v2_distance_ucb": robust_v2,
            "v3_targeted_envelope": test["combined"],
        },
        "artifacts": {
            "locked_policy.json": {"sha256": sha256_file(policy_path)},
            "gray_zone_routes.csv": {"sha256": sha256_file(routes_path)},
            "decision_overrides.csv": {"sha256": sha256_file(overrides_path)},
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), "counts": summary["counts"], "test": test}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
