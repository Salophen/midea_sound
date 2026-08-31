#!/usr/bin/env python3
"""Audit whether local data can form a four-way independent fresh SV holdout."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    magic_path = REPO_ROOT / "data/manifests/magicdata_manifest.csv"
    rir_path = REPO_ROOT / "data/manifests/rirs_manifest.csv"
    used_conditions_path = REPO_ROOT / "data/manifests/magicdata_sv_conditions_v1.csv"
    himia_path = REPO_ROOT / "data/manifests/himia_manifest.csv"
    magic = _rows(magic_path)
    rirs = _rows(rir_path)
    used = _rows(used_conditions_path)
    himia = _rows(himia_path)

    magic_speakers = {row["speaker_id"] for row in magic if row["header_valid"].lower() == "true"}
    used_magic_speakers = {
        value for row in used for value in (row["owner_speaker_id"], row["test_speaker_id"])
    }
    used_utterances = {row["test_utterance_id"] for row in used}
    used_noise = {row["noise_path"] for row in used if row["noise_path"]}
    used_rir = {row["rir_path"] for row in used if row["rir_path"]}
    eligible_noise = {
        row["path"] for row in rirs
        if row["asset_subtype"] == "point_source_noise"
        and row["noise_class"] == "background"
        and row["direct_augmentation_ok"].lower() == "true"
    }
    eligible_real_rir = {
        row["path"] for row in rirs
        if row["asset_subtype"] == "real_rir"
        and row["direct_augmentation_ok"].lower() == "true"
    }
    eligible_sim_rir = {
        row["path"] for row in rirs
        if row["asset_subtype"] == "simulated_rir"
        and row["direct_augmentation_ok"].lower() == "true"
    }
    aishell_audio = sorted((REPO_ROOT / "data/raw_public/aishell_1").rglob("*.wav"))
    himia_speakers = {
        split: {row["speaker_id"] for row in himia if row["official_split"] == split}
        for split in ("dev", "test")
    }

    report = {
        "schema_version": "sv_fresh_holdout_audit_v1",
        "status": "BLOCKED_FRESH_HOLDOUT_DATA_INSUFFICIENT",
        "required_independence": {
            "speaker_independent": False,
            "utterance_independent": False,
            "noise_independent": True,
            "rir_independent": True,
        },
        "required_conditions": [
            "clean", "noise_10db", "noise_5db", "real_rir",
            "real_rir_noise_5db", "simulated_rir",
        ],
        "candidate_sources": {
            "magicdata": {
                "local_audio_speakers": len(magic_speakers),
                "speakers_already_observed": len(used_magic_speakers),
                "unobserved_speakers": len(magic_speakers - used_magic_speakers),
                "test_utterances_already_observed": len(used_utterances),
                "usable_as_fresh_speech": False,
            },
            "hi_mia": {
                "dev_speakers": len(himia_speakers["dev"]),
                "test_speakers": len(himia_speakers["test"]),
                "dev_consumed_for_training": True,
                "test_consumed_for_error_analysis_and_candidate_iteration": True,
                "usable_as_fresh_speech": False,
            },
            "aishell_1": {
                "local_wav_files": len(aishell_audio),
                "usable_as_fresh_speech": bool(aishell_audio),
            },
            "rirs_noises": {
                "eligible_background_noise": len(eligible_noise),
                "used_background_noise": len(used_noise),
                "unused_background_noise": len(eligible_noise - used_noise),
                "eligible_real_rir": len(eligible_real_rir),
                "used_real_rir": len(used_rir & eligible_real_rir),
                "unused_real_rir": len(eligible_real_rir - used_rir),
                "eligible_simulated_rir": len(eligible_sim_rir),
                "used_simulated_rir": len(used_rir & eligible_sim_rir),
                "unused_simulated_rir": len(eligible_sim_rir - used_rir),
                "can_supply_independent_augmentation_assets": True,
            },
        },
        "missing": [
            "unobserved speaker audio",
            "unobserved original utterances from those speakers",
            "independent enrollment sessions for the unobserved speakers",
        ],
        "policy": {
            "fresh_manifest_generated": False,
            "competition_datasetA_excluded": True,
            "raw_data_modified": False,
            "downloads_performed": False,
            "existing_promotion_thresholds_changed": False,
        },
        "source_hashes": {
            path.relative_to(REPO_ROOT).as_posix(): sha256_file(path)
            for path in (magic_path, rir_path, used_conditions_path, himia_path)
        },
    }
    output_dir = REPO_ROOT / "output/sv_fresh_holdout_audit_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "audit_report.json"
    temporary = destination.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
