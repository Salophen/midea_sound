"""Low-resource hard-core probe for the spectral gate supplied in sound-main.

The supplied implementation is a deterministic spectral denoiser, not a
multi-speaker separator.  This probe keeps it isolated from the production
pipeline and promotes it only when it adds measurable oracle headroom over all
six existing ASR candidates on the frozen train-core hard set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.data import load_dataset
from xh202615.metrics import cer_stats


ACTIONS = ("r3", "primary", "energy", "tse", "sensevoice", "whisper")
MIN_ORACLE_GAIN_CHARS = 8
MIN_IMPROVED_ROWS = 4
# SHA-256 of the supplied sound-main/xh202615/r12_bss.py at import time.  The
# implementation above is now self-contained so sound-main may be removed.
UPSTREAM_SOURCE_SHA256 = "1ca6eea0d4aac67baa1ff82042df357fe2776f0a3a1a625669ec8d5badb7b7e0"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spectral_gate(audio: np.ndarray, *, strength: float) -> np.ndarray:
    """Reproduce sound-main/xh202615/r12_bss.py without importing its package."""

    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim != 1:
        signal = np.mean(signal, axis=1, dtype=np.float32)
    if signal.size == 0:
        return signal
    frame = 256
    if signal.size < frame:
        return np.clip(signal, -1.0, 1.0)
    pad = np.pad(signal, (0, (-signal.size) % frame), mode="constant")
    windows = pad.reshape(-1, frame)
    spectrum = np.fft.rfft(windows, axis=1)
    magnitudes = np.abs(spectrum)
    noise_floor = np.percentile(magnitudes, 25, axis=0)
    gated_magnitude = np.maximum(
        magnitudes - noise_floor * (1.0 + strength), 0.0
    )
    restored = np.fft.irfft(
        gated_magnitude * np.exp(1j * np.angle(spectrum)), n=frame, axis=1
    ).reshape(-1)[: signal.size]
    mixed = signal + 0.35 * restored
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.0:
        mixed = mixed / peak
    return np.asarray(np.clip(mixed, -1.0, 1.0), dtype=np.float32)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]


def prepare(args: argparse.Namespace) -> int:
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    ids = tuple(str(value) for value in selection["hard_ids"])
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("hard IDs must be nonempty and unique")
    samples = {
        str(sample.id): sample
        for sample in load_dataset(args.dataset_root, ("pos", "neg"))
    }
    missing = sorted(set(ids) - set(samples))
    if missing:
        raise ValueError(f"probe IDs missing from dataset: {missing}")

    audio_root = args.output_root / "audio"
    audio_root.mkdir(parents=True)
    maps: list[dict[str, object]] = []
    for sample_id in ids:
        sample = samples[sample_id]
        waveform, rate = sf.read(
            str(sample.command_audio), dtype="float32", always_2d=False
        )
        enhanced = spectral_gate(waveform, strength=args.strength)
        destination = audio_root / f"{sample_id}.wav"
        sf.write(str(destination), enhanced, rate, subtype="PCM_16")
        maps.append(
            {
                "id": sample_id,
                "enhanced_command_audio": str(destination.resolve()),
                "input_sha256": _sha(sample.command_audio),
                "output_sha256": _sha(destination),
                "sample_rate": int(rate),
            }
        )

    (args.output_root / "probe_ids.txt").write_text(
        "\n".join(ids) + "\n", encoding="utf-8", newline="\n"
    )
    (args.output_root / "audio_map.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in maps),
        encoding="utf-8",
        newline="\n",
    )
    metadata = {
        "artifact_kind": "r27_spectral_bss_probe_input",
        "schema_version": "v1",
        "method": "sound_main_spectral_gating",
        "strength": args.strength,
        "row_count": len(ids),
        "selection_sha256": _sha(args.selection),
        "upstream_source_sha256": UPSTREAM_SOURCE_SHA256,
        "note": "lightweight spectral denoising; not blind source separation",
    }
    (args.output_root / "prepare.json").write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    return 0


def evaluate(args: argparse.Namespace) -> int:
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    ids = tuple(str(value) for value in selection["hard_ids"])
    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    canonical = {
        str(row["id"]): row for row in _read_jsonl(args.canonical_input_jsonl)
    }
    decoded_rows = _read_jsonl(args.decode_output)
    decoded = {str(row["id"]): str(row.get("text", "")) for row in decoded_rows}
    if len(decoded) != len(decoded_rows) or set(decoded) != set(ids):
        raise ValueError("BSS decode must exactly cover unique hard IDs")
    if any(sample_id not in labels or labels[sample_id] is None for sample_id in ids):
        raise ValueError("probe IDs must be positive train-core rows")

    existing_errors = bss_errors = combined_errors = refs = 0
    improved = equal = worse = 0
    details = []
    for sample_id in ids:
        label = str(labels[sample_id])
        row = canonical[sample_id]
        old = min(
            cer_stats(label, str(row.get(f"{action}_text", ""))).errors
            for action in ACTIONS
        )
        new = cer_stats(label, decoded[sample_id]).errors
        ref_chars = cer_stats(label, "").ref_chars
        existing_errors += old
        bss_errors += new
        combined_errors += min(old, new)
        refs += ref_chars
        improved += int(new < old)
        equal += int(new == old)
        worse += int(new > old)
        details.append(
            {
                "id": sample_id,
                "existing_oracle_errors": old,
                "bss_errors": new,
                "oracle_gain": max(0, old - new),
            }
        )
    gain = existing_errors - combined_errors
    proceed = gain >= MIN_ORACLE_GAIN_CHARS and improved >= MIN_IMPROVED_ROWS
    payload = {
        "artifact_kind": "r27_spectral_bss_probe_evaluation",
        "schema_version": "v1",
        "decision": "PROCEED" if proceed else "REJECT",
        "promotion_gate": {
            "min_oracle_gain_chars": MIN_ORACLE_GAIN_CHARS,
            "min_improved_rows": MIN_IMPROVED_ROWS,
        },
        "row_count": len(ids),
        "ref_chars": refs,
        "existing_oracle_errors": existing_errors,
        "bss_errors": bss_errors,
        "combined_oracle_errors": combined_errors,
        "oracle_gain_chars": gain,
        "improved_rows": improved,
        "equal_rows": equal,
        "worse_rows": worse,
        "details": details,
        "provenance": {
            "selection_sha256": _sha(args.selection),
            "train_core_labels_sha256": _sha(args.train_core_labels),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "decode_sha256": _sha(args.decode_output),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {key: payload[key] for key in ("decision", "oracle_gain_chars", "improved_rows", "equal_rows", "worse_rows")},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--selection", type=Path, required=True)
    prep.add_argument("--dataset-root", type=Path, required=True)
    prep.add_argument("--output-root", type=Path, required=True)
    prep.add_argument("--strength", type=float, default=0.7)
    prep.set_defaults(func=prepare)
    score = sub.add_parser("evaluate")
    score.add_argument("--selection", type=Path, required=True)
    score.add_argument("--train-core-labels", type=Path, required=True)
    score.add_argument("--canonical-input-jsonl", type=Path, required=True)
    score.add_argument("--decode-output", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(func=evaluate)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
