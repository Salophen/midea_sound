#!/usr/bin/env python3
"""Materialize the locked MAGICDATA SV conditions under data/synthetic."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.magicdata_rirs_pilot import add_noise, apply_rir, load_mono_16k, peak_limit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=REPO_ROOT / "data/manifests/magicdata_sv_conditions_v1.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "output/magicdata_sv_conditions_materialized_v1"
    )
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve(strict=True)
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    tasks = {}
    for row in rows:
        if row["condition"] == "clean":
            continue
        key = row["conditioned_test_path"]
        spec = tuple(row[name] for name in ("condition", "test_path", "rir_path", "noise_path", "snr_db"))
        if key in tasks and tasks[key] != spec:
            raise ValueError(f"conflicting transform specification for {key}")
        tasks[key] = spec
    completed = 0
    for destination_name, (condition, source_name, rir_name, noise_name, snr_name) in sorted(tasks.items()):
        destination = (REPO_ROOT / destination_name).resolve()
        destination.relative_to((REPO_ROOT / "data/synthetic").resolve(strict=True))
        if destination.is_file():
            completed += 1
            continue
        source = load_mono_16k((REPO_ROOT / source_name).resolve(strict=True))
        audio = source
        if rir_name:
            audio = apply_rir(audio, load_mono_16k((REPO_ROOT / rir_name).resolve(strict=True)))
        if noise_name:
            noise = load_mono_16k((REPO_ROOT / noise_name).resolve(strict=True))
            offset = int.from_bytes(destination_name.encode("utf-8")[:4].ljust(4, b"0"), "little") % noise.size
            audio = add_noise(audio, noise, snr_db=float(snr_name), offset=offset)
        audio = peak_limit(audio)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(".tmp.wav")
        sf.write(str(temp), audio, 16000, subtype="PCM_16")
        temp.replace(destination)
        completed += 1
        if completed == 1 or completed % 200 == 0 or completed == len(tasks):
            print(f"materialized {completed}/{len(tasks)}", flush=True)
    index_lines = []
    total_bytes = 0
    for destination_name in sorted(tasks):
        path = (REPO_ROOT / destination_name).resolve(strict=True)
        total_bytes += path.stat().st_size
        index_lines.append(f"{destination_name}:{path.stat().st_size}:{sha256_file(path)}")
    index_path = output_dir / "synthetic_index.txt"
    index_path.write_text("\n".join(index_lines) + "\n")
    summary = {
        "schema_version": "magicdata_sv_conditions_materialized_v1",
        "source_manifest": manifest.relative_to(REPO_ROOT).as_posix(),
        "source_manifest_sha256": sha256_file(manifest),
        "synthetic_files": len(tasks),
        "size_bytes": total_bytes,
        "index_sha256": sha256_file(index_path),
        "raw_public_modified": False,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": str(summary_path), **summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
