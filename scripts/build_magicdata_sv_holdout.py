#!/usr/bin/env python3
"""Build and seal the MAGICDATA + RIRS speaker-verification holdout manifests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.magicdata_sv_holdout import (
    SCHEMA_VERSION,
    condition_rows,
    load_manifest,
    select_rirs_assets,
    select_speaker_protocol,
)


def _write_csv(path: Path, rows: tuple[dict[str, object], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/magicdata_sv_holdout_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected MAGICDATA SV holdout schema")
    magic_path = (REPO_ROOT / config["magicdata_manifest"]).resolve(strict=True)
    rirs_path = (REPO_ROOT / config["rirs_manifest"]).resolve(strict=True)
    pairs_path = (REPO_ROOT / config["pairs_manifest"]).resolve()
    conditions_path = (REPO_ROOT / config["conditions_manifest"]).resolve()
    summary_path = (REPO_ROOT / config["summary"]).resolve()
    for destination in (pairs_path, conditions_path, summary_path):
        destination.parent.resolve(strict=True).relative_to((REPO_ROOT / "data/manifests").resolve(strict=True))
    salt = config["selection_salt"]
    pairs = select_speaker_protocol(
        load_manifest(magic_path),
        enroll_per_speaker=int(config["enroll_per_speaker"]),
        tests_per_speaker=int(config["tests_per_speaker_per_label"]),
        salt=salt,
    )
    assets = select_rirs_assets(load_manifest(rirs_path), salt=salt)
    conditioned = condition_rows(
        pairs, assets=assets, conditions=tuple(config["conditions"]), salt=salt
    )
    _write_csv(pairs_path, pairs)
    _write_csv(conditions_path, conditioned)
    labels = Counter(str(row["label"]) for row in pairs)
    speakers = sorted({str(row["owner_speaker_id"]) for row in pairs})
    test_speakers = sorted({str(row["test_speaker_id"]) for row in pairs})
    if speakers != test_speakers or labels["target"] != labels["nontarget"]:
        raise ValueError("holdout is not speaker-complete and label-balanced")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": config["status"],
        "selection_salt": salt,
        "policy": {
            "speaker_overlap_with_himia": False,
            "used_for_threshold_training": False,
            "used_for_candidate_selection": False,
            "single_locked_evaluation_only": True,
            "raw_data_modified": False,
        },
        "counts": {
            "speakers": len(speakers),
            "pairs": len(pairs),
            "target_pairs": labels["target"],
            "nontarget_pairs": labels["nontarget"],
            "condition_rows": len(conditioned),
            "conditions": len(config["conditions"]),
            "unique_clean_test_audio": len({str(row["test_path"]) for row in pairs}),
            "unique_enrollment_audio": len({path for row in pairs for path in str(row["enrollment_paths"]).split("|")}),
        },
        "conditions": config["conditions"],
        "assets": assets,
        "artifacts": {
            config["pairs_manifest"]: {"sha256": sha256_file(pairs_path)},
            config["conditions_manifest"]: {"sha256": sha256_file(conditions_path)},
            config["magicdata_manifest"]: {"sha256": sha256_file(magic_path)},
            config["rirs_manifest"]: {"sha256": sha256_file(rirs_path)},
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), **summary["counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
