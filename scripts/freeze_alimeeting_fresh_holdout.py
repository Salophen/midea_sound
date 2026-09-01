#!/usr/bin/env python3
"""Freeze AliMeeting data, manifests, models, thresholds, and evaluation code."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _metadata(path: Path) -> dict[str, object]:
    return {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def _relative(path: Path) -> str:
    resolved = path.resolve(strict=True)
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve(strict=True)))
    except ValueError:
        return str(resolved)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/alimeeting_fresh_holdout_v1.json")
    args = parser.parse_args(argv)
    config_path = args.config.resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = (REPO_ROOT / config["output_dir"]).resolve(strict=True)
    manifest_dir = (REPO_ROOT / config["manifest_dir"]).resolve(strict=True)
    freeze_dir = output_dir / "freeze"
    freeze_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "evaluation/metrics.json").exists():
        raise ValueError("cannot freeze after performance evaluation")

    inventory = json.loads((output_dir / "audit/inventory.json").read_text(encoding="utf-8"))
    protocol = json.loads((manifest_dir / "protocol.json").read_text(encoding="utf-8"))
    if inventory.get("stage") != "PRE_EVALUATION_INVENTORY_NO_SCORES":
        raise ValueError("inventory is not pre-evaluation only")
    if protocol.get("status") != "PRE_EVALUATION_PROTOCOL_READY" or protocol.get("performance_evaluated") is not False:
        raise ValueError("protocol is not ready for a pre-evaluation freeze")

    audio_rows = _rows(output_dir / "audit/audio_audit.csv")
    enrollment = _rows(manifest_dir / "enrollment_manifest.csv")
    trials = _rows(manifest_dir / "target_trials.csv") + _rows(manifest_dir / "impostor_trials.csv")
    raw_paths = sorted({
        REPO_ROOT / row["path"] for row in audio_rows
    } | {
        REPO_ROOT / row["annotation_path"] for row in audio_rows
    })
    raw_hashes = {_relative(path): _metadata(path) for path in raw_paths}
    segment_lines = sorted({
        f"enroll:{row['enrollment_id']}:{row['near_path']}:{row['start']}:{row['end']}"
        for row in enrollment
    } | {
        f"test:{row['source_group_id']}:{row['far_path']}:{row['start']}:{row['end']}"
        for row in trials
    })
    data_hashes = {
        "schema_version": "alimeeting_fresh_holdout_data_hashes_v1",
        "raw_files": raw_hashes,
        "raw_file_count": len(raw_hashes),
        "selected_segment_source_list_count": len(segment_lines),
        "selected_segment_source_list_sha256": hashlib.sha256("\n".join(segment_lines).encode()).hexdigest(),
    }
    _write_json(freeze_dir / "data_hashes.json", data_hashes)

    manifest_names = (
        "inventory.json", "speaker_manifest.csv", "enrollment_manifest.csv",
        "target_trials.csv", "impostor_trials.csv", "protocol.json", "hashes.json",
    )
    manifest_hashes = {
        "schema_version": "alimeeting_fresh_holdout_frozen_manifest_hashes_v1",
        "artifacts": {
            str((manifest_dir / name).relative_to(REPO_ROOT)): _metadata(manifest_dir / name)
            for name in manifest_names
        },
    }
    _write_json(freeze_dir / "manifest_hashes.json", manifest_hashes)

    model_paths = [
        Path(config["model"]["checkpoint"]),
        Path(config["model"]["model_config"]),
        Path(config["model"]["checkpoint"]).with_name("cnceleb_resnet34.tar.gz"),
        REPO_ROOT / config["systems"]["CURRENT_OFFICIAL_GATE"]["locked_gate"],
        REPO_ROOT / config["systems"]["diverse5_mean_raw"]["locked_candidate"],
        REPO_ROOT / "xh202615/speaker_score.py",
        REPO_ROOT / "xh202615/himia_metadata_free.py",
    ]
    model_hashes = {
        "schema_version": "alimeeting_fresh_holdout_model_hashes_v1",
        "speaker_encoder": config["model"],
        "systems": config["systems"],
        "artifacts": {_relative(path): _metadata(path) for path in model_paths},
    }
    _write_json(freeze_dir / "model_hashes.json", model_hashes)

    snapshot = {
        "schema_version": "alimeeting_fresh_holdout_config_snapshot_v1",
        "config": config,
        "frozen_protocol": protocol,
        "preprocessing": config["model"]["preprocessing"],
        "vad_enabled": config["model"]["vad_enabled"],
        "embedding_aggregation": config["model"]["enrollment_aggregation"],
        "score_normalization": config["model"]["score_normalization"],
        "thresholds": {
            "CURRENT_OFFICIAL_GATE": json.loads(
                (REPO_ROOT / config["systems"]["CURRENT_OFFICIAL_GATE"]["locked_gate"]).read_text()
            ),
            "diverse5_mean_raw": json.loads(
                (REPO_ROOT / config["systems"]["diverse5_mean_raw"]["locked_candidate"]).read_text()
            )["calibration"],
        },
    }
    snapshot_path = freeze_dir / "config_snapshot.yaml"
    snapshot_path.write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=True), encoding="utf-8")

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    ).stdout
    diff = subprocess.run(
        ["git", "diff", "--binary", "--", "configs", "scripts", "tests", "xh202615"],
        cwd=REPO_ROOT, check=True, capture_output=True,
    ).stdout
    source_version = (
        f"git_commit={commit}\n"
        f"git_status_sha256={hashlib.sha256(status.encode()).hexdigest()}\n"
        f"git_diff_sha256={hashlib.sha256(diff).hexdigest()}\n"
        "working_tree_clean=false\n"
        "status_begin\n"
        f"{status}"
        "status_end\n"
    )
    (freeze_dir / "source_version.txt").write_text(source_version, encoding="utf-8")

    report = f"""# AliMeeting pre-evaluation freeze

- Status: `FROZEN_PRE_EVALUATION`
- Performance evaluated: `NO`
- Raw files sealed: {len(raw_hashes)}
- Manifest files sealed: {len(manifest_names)}
- Speaker encoder: `{config['model']['encoder']}`
- VAD: `{config['model']['vad_enabled']}`
- Enrollment aggregation: `{config['model']['enrollment_aggregation']}`
- Score normalization: `{config['model']['score_normalization']}`
- Channel policy: all eight channels, fixed before scoring
- Git commit: `{commit}` with recorded dirty-tree hashes

The protocol may not be edited after this freeze. A failed locked evaluation may reject the candidate but may not trigger holdout-side threshold, segment, speaker, channel, VAD, or calibration changes.
"""
    (freeze_dir / "freeze_report.md").write_text(report, encoding="utf-8")

    source_files = [
        config_path,
        REPO_ROOT / "xh202615/alimeeting_holdout.py",
        REPO_ROOT / "scripts/prepare_alimeeting_fresh_holdout.py",
        REPO_ROOT / "scripts/freeze_alimeeting_fresh_holdout.py",
        REPO_ROOT / "scripts/run_alimeeting_locked_evaluation.py",
    ]
    freeze_files = [
        freeze_dir / "data_hashes.json", freeze_dir / "manifest_hashes.json",
        freeze_dir / "model_hashes.json", freeze_dir / "config_snapshot.yaml",
        freeze_dir / "source_version.txt", freeze_dir / "freeze_report.md",
    ]
    sealed_paths = raw_paths + [manifest_dir / name for name in manifest_names] + model_paths + source_files + freeze_files
    sealed = {_relative(path): _metadata(path) for path in sorted(set(sealed_paths))}
    seal = {
        "schema_version": "alimeeting_fresh_holdout_freeze_seal_v1",
        "status": "FROZEN_PRE_EVALUATION",
        "performance_evaluated": False,
        "sealed_files": sealed,
        "sealed_file_count": len(sealed),
    }
    _write_json(freeze_dir / "freeze_seal.json", seal)
    print(json.dumps({
        "status": seal["status"],
        "sealed_file_count": len(sealed),
        "freeze_seal": str(freeze_dir / "freeze_seal.json"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
