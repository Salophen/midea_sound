"""Cryptographically freeze R89 and its one-shot validation protocol.

This command never opens validation labels or validation audio.  It only reads
the already-existing opaque R23 validation-freeze metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


ARTIFACTS = (
    "scripts/r91_freeze_r89_one_shot.py",
    "scripts/r16_overall_policy.py",
    "scripts/r32_qwen_rescue_oof.py",
    "scripts/r50_eight_candidate_ranker_oof.py",
    "scripts/r61_firered_ctc_probe.py",
    "scripts/r65_firered_unique_rescue_oof.py",
    "scripts/r68_two_stage_rescue_merge.py",
    "scripts/r72_funasr_nano_probe.py",
    "scripts/r75_funasr_unique_rescue_oof.py",
    "scripts/r83_funasr_score_union_merge.py",
    "scripts/r84_funasr_cap25_stacker_oof.py",
    "scripts/r85_funasr_cap25_score_search.py",
    "scripts/r89_funasr_cap25_rank_merge.py",
    "xh202615/metrics.py",
    "xh202615/text.py",
    "output/r41_combined_development/combined_dev_manifest.json",
    "output/r41_combined_development/private/combined_labels.json",
    "output/r47_strict_oof_error_atlas/rows.jsonl",
    "output/r68_two_stage_rescue_merge/oof_result.json",
    "output/r68_two_stage_rescue_merge/decisions.jsonl",
    "output/r80_funasr_gain_regressor_oof/oof_result.json",
    "output/r80_funasr_gain_regressor_oof/decisions.jsonl",
    "output/r83_funasr_score_union_merge/oof_result.json",
    "output/r83_funasr_score_union_merge/decisions.jsonl",
    "output/r87_funasr_cap25_paired_oof/oof_result.json",
    "output/r87_funasr_cap25_paired_oof/decisions.jsonl",
    "output/r88_funasr_cap25_paired_score_search/result.json",
    "output/r89_funasr_cap25_rank_merge/oof_result.json",
    "output/r89_funasr_cap25_rank_merge/decisions.jsonl",
    "output/r90_r89_replay_audit/oof_result.json",
    "output/r90_r89_replay_audit/decisions.jsonl",
    "output/r12_dataa_augmented_internal_mac1/canonical_input_v3.jsonl",
    "output/r42_combined_qwen_fold_oof/decode.jsonl",
    "output/r49_qwen_no_hotword_full/decode.jsonl",
    "output/r55_combined_qwen_cap25_oof/decode.jsonl",
    "output/r62_firered_full/decode.jsonl",
    "output/r71_whisper_confusion_corrector_oof/candidates.jsonl",
    "output/r74_funasr_nano_fold_hotwords_full/decode.jsonl",
    "output/r82_funasr_nano_cap25_full/decode.jsonl",
    "output/r42_combined_qwen_fold_inputs/manifest.json",
    "output/r54_combined_qwen_fold_inputs_cap25/manifest.json",
    "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30/encoder_adaptor.int8.onnx",
    "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30/llm.int8.onnx",
    "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30/embedding.int8.onnx",
    "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30/Qwen3-0.6B/tokenizer.json",
    "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30/Qwen3-0.6B/merges.txt",
    "dataset/sherpa-onnx-funasr-nano-int8-2025-12-30/Qwen3-0.6B/vocab.json",
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(payload: object) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    if root != REPO_ROOT.resolve():
        raise ValueError("R91 must run from the project root")
    for path in (args.validation_freeze, args.output):
        if not path.resolve().is_relative_to(root):
            raise ValueError("all R91 paths must remain inside the current project")
    if args.output.exists():
        raise FileExistsError("R91 never overwrites a freeze manifest")

    validation_freeze = json.loads(args.validation_freeze.read_text(encoding="utf-8"))
    if validation_freeze.get("status") != "LOCKED":
        raise ValueError("upstream validation is not locked")
    if int(validation_freeze["unlock_policy"]["maximum_final_validation_runs"]) != 1:
        raise ValueError("upstream validation policy is not one-shot")

    champion = json.loads((root / "output/r89_funasr_cap25_rank_merge/oof_result.json").read_text(encoding="utf-8"))
    replay_result = root / "output/r90_r89_replay_audit/oof_result.json"
    replay_decisions = root / "output/r90_r89_replay_audit/decisions.jsonl"
    if _sha(root / "output/r89_funasr_cap25_rank_merge/oof_result.json") != _sha(replay_result):
        raise ValueError("R89 replay result is not byte-identical")
    if _sha(root / "output/r89_funasr_cap25_rank_merge/decisions.jsonl") != _sha(replay_decisions):
        raise ValueError("R89 replay decisions are not byte-identical")
    if champion.get("decision") != "TARGET_0_84_REACHED" or float(champion["threshold"]) != 0.81:
        raise ValueError("unexpected R89 champion or threshold")

    immutable = []
    for relative in ARTIFACTS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        immutable.append({"path": relative, "bytes": path.stat().st_size, "sha256": _sha(path)})

    payload = {
        "artifact_kind": "r91_r89_one_shot_validation_freeze",
        "schema_version": "v2",
        "status": "LOCKED_PENDING_EXPLICIT_AUTHORIZATION",
        "created_without_validation_label_or_audio_access": True,
        "champion": {
            "name": "R89",
            "decision": champion["decision"],
            "development_protocol": "five-fold group-disjoint combined development OOF",
            "overall": champion["report"]["overall"],
            "cer": champion["report"]["cer"],
            "rr": champion["report"]["rr"],
            "errors": champion["report"]["errors"],
            "false_accepts": champion["report"]["false_accepts"],
            "rank_threshold": 0.81,
            "rr_floor": 0.94,
            "target_overall": 0.84,
        },
        "frozen_rules": {
            "r83_hot50": "config0 classifier >= 0.35 OR config6 hist regressor >= -0.1",
            "r89_cap25": "normalized text differs and median of seven calibrated score percentiles >= 0.81",
            "rank_eligibility": "accepted by frozen base gate and normalized cap25 text differs from current text",
            "no_validation_threshold_selection": True,
        },
        "deployment_aggregation": {
            "model_policy": "retain and replay the five fold-specific models; do not refit or tune after authorization",
            "score_calibration": "for each fold model and each score config, map validation score through the empirical CDF of that model's held-fold eligible OOF scores",
            "r83_aggregation": "majority vote of five fold-specific frozen hot50 gates",
            "r89_aggregation": "within each fold model take the median of seven calibrated percentiles; select cap25 by majority vote of the five results at threshold 0.81",
            "tie_policy": "retain the current text",
        },
        "one_shot_protocol": {
            "required_authorization_phrase": "授权运行冻结 validation",
            "authorization_recorded": False,
            "maximum_label_evaluations": 1,
            "evaluations_used": 0,
            "predictions_must_be_materialized_and_sha256_frozen_before_label_access": True,
            "no_model_threshold_hotword_feature_or_aggregation_changes_after_this_manifest": True,
            "no_retry_after_validation_labels_are_opened": True,
            "infrastructure_failures_before_label_access_do_not_consume_the_run": True,
            "post_evaluation_validation_tuning_forbidden": True,
        },
        "validation_reference": {
            "opaque_freeze_manifest_path": str(args.validation_freeze),
            "opaque_freeze_manifest_sha256": _sha(args.validation_freeze),
            "status": validation_freeze["status"],
            "row_count": validation_freeze["validation_row_count"],
            "group_count": validation_freeze["validation_group_count"],
            "labels_sha256_from_prior_opaque_freeze": validation_freeze["validation_labels_sha256"],
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: _package_version(name) for name in ("numpy", "scikit-learn", "rapidfuzz", "sherpa-onnx")},
            "resource_policy": "CPU only; ASR num_threads=1; sklearn n_jobs=1; one fold model resident at a time",
        },
        "immutable_artifacts": immutable,
    }
    payload["manifest_sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(_canonical(payload) + b"\n")
    print(json.dumps({
        "status": payload["status"], "champion": payload["champion"],
        "immutable_artifacts": len(immutable), "manifest_sha256": payload["manifest_sha256"],
        "validation_evaluations_used": 0,
    }, ensure_ascii=False, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
