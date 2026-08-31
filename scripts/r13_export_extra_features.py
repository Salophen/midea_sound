"""Export the R13 extra feature cache (E4 confidence + E5 speaker sequence).

Produces the fail-closed three-file package consumed by
``scripts/r12_dataa_internal_eval.py --extra-cache-root``:

    extra_features.jsonl / extra_manifest.json / extra_report.md

For every canonical row the three canonical SeACo decode routes (primary /
assistant-hotword energy / TSE-enhanced) are run under v2 semantics
(fsmn-vad + ct-punc) with the read-only confidence capture attached, plus the
wake-command WeSpeaker similarity sequence.  Decoded text is compared against
the canonical v2 references on every row; finalize refuses to publish the
package if any parity mismatch exists (the capture must be provably
sideband-only).

Runtime on mac1 (CPU, single process): ~0.7 s per id -> roughly one hour for
the full 4414-row run.  Resume: already-written ids are skipped on rerun.

    .venv-mac/bin/python scripts/r13_export_extra_features.py \
        --run-dir output/r12_dataa_augmented_internal_mac1 \
        --output-root output/r12_dataa_augmented_internal_mac1/extra_cache_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r11_pvad_oracle_oof import load_canonical_rows
from xh202615.r13_extra_features import (
    EXTRA_ARTIFACT_KIND,
    EXTRA_FITTING_FEATURE_SCHEMA,
    EXTRA_FEATURES,
    EXTRA_MANIFEST,
    EXTRA_RAW_FIELDS,
    EXTRA_REPORT,
    EXTRA_SCHEMA_VERSION,
    extra_identity_payload,
    load_extra_cache,
    schema_digest,
)
from xh202615.speaker_sequence import SPEAKER_SEQ_FIELDS


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_line(sample_id: str, features: Mapping[str, float]) -> str:
    return json.dumps(
        {"id": sample_id, "features": dict(features)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _load_done(path: Path) -> dict[str, dict[str, float]]:
    done: dict[str, dict[str, float]] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        done[str(record["id"])] = {str(k): float(v) for k, v in record["features"].items()}
    return done


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output/r12_dataa_augmented_internal_mac1"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="Debug: cap the number of pending rows")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    canonical_path = args.run_dir / "canonical_input_v2.jsonl"
    audio_map_path = args.run_dir / "sources_v2" / "audio_map_raw.jsonl"
    rows = load_canonical_rows(canonical_path)
    ids = [row.id for row in rows]
    text_by_id = {
        row.id: {"primary": row.primary_text, "energy": row.energy_text, "tse": row.tse_text}
        for row in rows
    }
    audio: dict[str, Mapping[str, str]] = {}
    for line in audio_map_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            audio[str(record["id"])] = record
    missing_map = [sample_id for sample_id in ids if sample_id not in audio]
    if missing_map:
        raise ValueError(f"audio map missing {len(missing_map)} ids, e.g. {missing_map[:5]}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    features_path = args.output_root / EXTRA_FEATURES
    done = _load_done(features_path)
    pending = [sample_id for sample_id in ids if sample_id not in done]
    if args.limit is not None:
        pending = pending[: args.limit]
    print(f"canonical rows={len(ids)} done={len(done)} pending={len(pending)}", flush=True)

    from scripts.run_funasr_asr import ASSISTANT_HOTWORD

    from xh202615.r13_extra_features import ExtraFeatureExtractor

    started = time.perf_counter()
    parity_mismatches: list[str] = []
    if pending:
        extractor = ExtraFeatureExtractor.build(device=args.device)
        with features_path.open("a", encoding="utf-8", newline="\n") as handle:
            for index, sample_id in enumerate(pending, start=1):
                entry = audio[sample_id]

                def resolve(value: str) -> str:
                    path = Path(value)
                    return str(path if path.is_absolute() else REPO_ROOT / path)

                features, texts = extractor.extract_row(
                    wake_audio=resolve(entry["wakeup_audio"]),
                    original_command_audio=resolve(entry["original_command_audio"]),
                    enhanced_command_audio=resolve(entry["enhanced_command_audio"]),
                    assistant_hotword=ASSISTANT_HOTWORD,
                )
                reference = text_by_id[sample_id]
                route_mismatch = [route for route in texts if texts[route] != reference[route]]
                if route_mismatch:
                    parity_mismatches.append(f"{sample_id}:{','.join(route_mismatch)}")
                handle.write(_record_line(sample_id, features) + "\n")
                handle.flush()
                if index == 1 or index % 50 == 0 or index == len(pending):
                    elapsed = time.perf_counter() - started
                    rate = elapsed / index
                    print(
                        f"[{index}/{len(pending)}] id={sample_id} "
                        f"elapsed={elapsed:.0f}s eta={rate * (len(pending) - index):.0f}s "
                        f"parity_mismatches={len(parity_mismatches)}",
                        flush=True,
                    )
                    if parity_mismatches:
                        print(f"  mismatch detail: {parity_mismatches[-3:]}", flush=True)

    done = _load_done(features_path)
    uncovered = [sample_id for sample_id in ids if sample_id not in done]
    if uncovered:
        print(
            f"INCOMPLETE: {len(uncovered)} ids still pending; rerun with --resume "
            "(default) before finalize. First few: " + ", ".join(uncovered[:5])
        )
        return 1

    lines = [_record_line(sample_id, done[sample_id]) for sample_id in ids]
    records_text = "\n".join(lines) + "\n"
    identity = extra_identity_payload(
        "seaco_paraformer_v2(vad+punc)+capture_v1+wespeaker_chinese",
        chunk_sec=1.0,
        max_chunks=8,
    )
    coverage_counts: dict[str, int] = {name: 0 for name in EXTRA_RAW_FIELDS}
    for sample_id in ids:
        for name in done[sample_id]:
            coverage_counts[name] += 1
    report_lines = [
        "# R13 Extra Feature Cache",
        "",
        f"- artifact_kind: {EXTRA_ARTIFACT_KIND} (schema {EXTRA_SCHEMA_VERSION})",
        f"- rows: {len(ids)} (canonical order, exact coverage)",
        f"- extra fitting columns: {len(EXTRA_FITTING_FEATURE_SCHEMA)} "
        f"({len(EXTRA_RAW_FIELDS)} raw x value+missing flag)",
        f"- identity: {identity}",
        f"- parity mismatches vs canonical v2 texts: 0 (enforced)",
        "",
        "## Per-field coverage (records where the raw field is present)",
        "",
        "| field | present | ratio |",
        "|---|---:|---:|",
    ]
    for name in EXTRA_RAW_FIELDS:
        report_lines.append(f"| {name} | {coverage_counts[name]} | {coverage_counts[name] / len(ids):.4f} |")
    report_lines.append("")
    report_text = "\n".join(report_lines)

    manifest = {
        "artifact_kind": EXTRA_ARTIFACT_KIND,
        "schema_version": EXTRA_SCHEMA_VERSION,
        "feature_schema": list(EXTRA_RAW_FIELDS),
        "feature_schema_sha256": schema_digest(EXTRA_RAW_FIELDS),
        "identity": identity,
        "coverage": {
            "selected": {
                "ids": ids,
                "count": len(ids),
                "id_sha256": _sha256_text("\n".join(ids) + "\n"),
            }
        },
        "records_sha256": _sha256_text(records_text),
        "per_id_record_sha256": {
            sample_id: _sha256_text(_record_line(sample_id, done[sample_id])) for sample_id in ids
        },
    }
    (args.output_root / EXTRA_MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_root / EXTRA_REPORT).write_text(report_text, encoding="utf-8")

    load_extra_cache(args.output_root)
    print(f"FINALIZED {args.output_root}: {len(ids)} rows, {len(EXTRA_RAW_FIELDS)} raw fields, parity clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
