#!/usr/bin/env python3
"""Build and evaluate the isolated MAGICDATA + RIRS ASR pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.magicdata_rirs_pilot import (
    SCHEMA_VERSION,
    build_synthetic_pilot,
    decode_rows,
    select_magicdata_rows,
    select_rirs_assets,
    summarize_decodes,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/magicdata_rirs_asr_pilot_v1.json")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected pilot schema")
    os.environ.setdefault("MODELSCOPE_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    magic_manifest = (REPO_ROOT / config["magicdata_manifest"]).resolve(strict=True)
    rirs_manifest = (REPO_ROOT / config["rirs_manifest"]).resolve(strict=True)
    model_dir = (REPO_ROOT / config["model_dir"]).resolve(strict=True)
    synthetic_root = (REPO_ROOT / config["synthetic_root"]).resolve()
    allowed_synthetic = (REPO_ROOT / "data/synthetic").resolve()
    synthetic_root.relative_to(allowed_synthetic)
    allowed_synthetic.mkdir(parents=True, exist_ok=True)
    pilot_manifest = (REPO_ROOT / config["pilot_manifest"]).resolve()
    pilot_manifest.parent.resolve(strict=True).relative_to((REPO_ROOT / "data/manifests").resolve(strict=True))
    output_dir = (REPO_ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.relative_to((REPO_ROOT / "output").resolve(strict=True))

    selected = select_magicdata_rows(magic_manifest, per_speaker=int(config["per_speaker"]))
    assets = select_rirs_assets(rirs_manifest, repo_root=REPO_ROOT)
    pilot_rows = build_synthetic_pilot(
        selected,
        repo_root=REPO_ROOT,
        assets=assets,
        synthetic_root=synthetic_root,
        manifest_path=pilot_manifest,
        snr_db=float(config["snr_db"]),
    )
    decoded = decode_rows(pilot_rows, repo_root=REPO_ROOT, model_dir=model_dir)
    decode_path = output_dir / "decodes.jsonl"
    temp = decode_path.with_suffix(".jsonl.tmp")
    temp.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decoded),
        encoding="utf-8",
    )
    temp.replace(decode_path)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "config": config,
        "policy": {
            "competition_data_used": False,
            "downloads_performed": False,
            "model_frozen": True,
            "model_path_unchanged": True,
            "source_split": "MAGICDATA derived public_test only",
            "reserved_eval_assets": {
                "rirs": [path.relative_to(REPO_ROOT).as_posix() for path in assets["rirs"]],
                "noises": [path.relative_to(REPO_ROOT).as_posix() for path in assets["noises"]],
            },
            "future_training_rule": "exclude reserved_eval_assets from augmentation training",
        },
        "counts": {
            "source_utterances": len(selected),
            "conditions": 4,
            "decode_rows": len(decoded),
            "speakers": len({row["speaker_id"] for row in selected}),
        },
        "metrics": summarize_decodes(decoded),
        "artifacts": {
            "pilot_manifest": str(pilot_manifest.relative_to(REPO_ROOT)),
            "pilot_manifest_sha256": _sha256(pilot_manifest),
            "decodes": str(decode_path.relative_to(REPO_ROOT)),
            "decodes_sha256": _sha256(decode_path),
        },
    }
    summary_path = output_dir / "summary.json"
    temp_summary = summary_path.with_suffix(".json.tmp")
    temp_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp_summary.replace(summary_path)
    print(json.dumps({"summary": str(summary_path), **summary["metrics"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
