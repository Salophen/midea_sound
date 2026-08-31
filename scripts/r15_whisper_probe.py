"""R15: whisper-large-v3 as a prospective sixth ASR route — decode and evaluate.

``decode`` transcribes the probe rows (64 five-route-hard positives + 50
control rows) with a fixed, generic decode recipe: ``language="zh"``,
``condition_on_previous_text=False`` (short-command anti-hallucination), an
initial prompt that only biases Simplified-Chinese output, greedy search.
Append-and-resume, one JSONL line per row; no labels are consulted.

``evaluate`` merges the whisper texts into the frozen five-way candidates
(reference labels are read here, in memory only) and reports:

* per-row: whisper CER vs best-of-five CER;
* ``six_way_oracle_cer`` against the five-way oracle 0.3115 (probe.json);
* hard-row recoveries and control-row regressions.

ADOPT-to-full-decode criterion (fixed before the run): the six-way oracle must
drop by at least 0.005 absolute; anything less is a REJECT and no full decode
is scheduled.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.metrics import cer_stats
from xh202615.r10_selector import CandidateRow
from xh202615.r12_candidate_router import ROUTER_ACTIONS

SIMPLIFIED_PROMPT = "以下是普通话的简体中文句子。"


def _load_wav_16k_mono(path: Path):
    """Read a 16 kHz mono 16-bit PCM wav as float32 (whisper's expected input).

    Avoids the ffmpeg dependency of ``whisper.load_audio``; the canonical
    derived audio is uniformly 16 kHz mono PCM, and anything else must fail
    loudly instead of being silently resampled.
    """

    import wave

    with wave.open(str(path)) as handle:
        if handle.getframerate() != 16000 or handle.getnchannels() != 1:
            raise ValueError(f"unexpected wav layout in {path}")
        if handle.getsampwidth() != 2:
            raise ValueError(f"unexpected wav sample width in {path}")
        frames = handle.readframes(handle.getnframes())
    import numpy as np

    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _load_audio_map(dataset_root: Path) -> dict[str, dict[str, str]]:
    audio: dict[str, dict[str, str]] = {}
    for split_file in ("pos.jsonl", "neg.jsonl"):
        path = dataset_root / split_file
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line:
                continue
            record = json.loads(line)
            audio[str(record["id"])] = {
                "split": str(record["split"]),
                "command_audio": str(dataset_root / record["command_audio"]),
                "command_audio_rel": str(record["command_audio"]),
            }
    return audio


def command_decode(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--threads", type=int, default=None,
                        help="torch.set_num_threads cap for parallel sharding")
    args = parser.parse_args(argv)

    import torch

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    import whisper

    import time

    audio_map = _load_audio_map(args.dataset_root)
    ids = [
        line.strip()
        for line in args.ids_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    missing = [sample_id for sample_id in ids if sample_id not in audio_map]
    if missing:
        raise ValueError(f"ids missing from dataset root: {missing[:5]}")
    done: set[str] = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(str(json.loads(line)["id"]))
    model = whisper.load_model(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        for sample_id in ids:
            if sample_id in done:
                continue
            entry = audio_map[sample_id]
            started = time.perf_counter()
            result = model.transcribe(
                _load_wav_16k_mono(Path(entry["command_audio"])),
                language=args.language,
                task="transcribe",
                condition_on_previous_text=False,
                initial_prompt=SIMPLIFIED_PROMPT,
                fp16=False,
                verbose=False,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            handle.write(
                json.dumps(
                    {
                        "id": sample_id,
                        "text": str(result.get("text", "")).strip(),
                        "split": entry["split"],
                        "command_audio": entry["command_audio"],
                        "original_command_audio": entry["command_audio"],
                        "asr_backend": f"whisper-{args.model}",
                        "latency_ms": latency_ms,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            handle.flush()
    print(json.dumps({"decoded": len(ids) - len(done), "output": str(args.output)}, ensure_ascii=False))
    return 0


def command_evaluate(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--probe-output", type=Path, required=True)
    parser.add_argument("--hard-ids", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)

    from zhconv import convert as zh_convert

    # The frozen five canonical routes, pinned by name: ROUTER_ACTIONS may
    # already contain "whisper" (six-way schema), and best_five must stay a
    # five-route statistic for the probe comparison to mean anything.
    FIVE_ROUTES = ("primary", "r3", "tse", "energy", "sensevoice")
    labels_raw = json.loads(args.validation_labels.read_text(encoding="utf-8-sig"))
    whisper_text: dict[str, str] = {}
    for line in args.probe_output.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        whisper_text[str(record["id"])] = str(record["text"])
    hard_ids = {
        line.strip()
        for line in args.hard_ids.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    rows: list[tuple[str, str, CandidateRow]] = []
    for line in args.canonical_input_jsonl.read_text(encoding="utf-8-sig").splitlines():
        if not line:
            continue
        record = json.loads(line)
        sample_id = str(record["id"])
        if record["split"] != "validation" or sample_id not in whisper_text:
            continue
        row = CandidateRow(
            id=sample_id, split="validation", label=None,
            r3_text=record["r3_text"], primary_text=record["primary_text"],
            energy_text=record["energy_text"], tse_text=record["tse_text"],
            sensevoice_text=record.get("sensevoice_text", ""),
            audio_features=dict(record["audio_features"]),
            original_command_audio=None,
            source_digest=str(record["source_digest"]), dedup_sources={},
        )
        label = labels_raw[sample_id]
        if label is None:
            continue
        rows.append((sample_id, str(label), row))

    actions = (*FIVE_ROUTES, "whisper")
    per_row = []
    hard_recovered = hard_improved = control_improved = 0
    five_errors_total = six_errors_total = 0
    for sample_id, label, row in rows:
        texts = dict(row.texts)
        raw = whisper_text[sample_id]
        texts["whisper"] = zh_convert(raw, "zh-cn")
        row_errors = {}
        for action in actions:
            stat = cer_stats(label, texts[action])
            row_errors[action] = stat.substitutions + stat.insertions + stat.deletions
        ref_chars = cer_stats(label, " ").ref_chars
        best_five = min(row_errors[action] for action in FIVE_ROUTES)
        best_six = min(best_five, row_errors["whisper"])
        five_errors_total += best_five
        six_errors_total += best_six
        improved = row_errors["whisper"] < best_five
        if sample_id in hard_ids:
            if best_five > 0 and best_six < best_five:
                hard_recovered += 1
            if improved:
                hard_improved += 1
        elif improved:
            control_improved += 1
        per_row.append({
            "id": sample_id,
            "hard": sample_id in hard_ids,
            "ref_chars": ref_chars,
            "best_five_errors": best_five,
            "whisper_errors": row_errors["whisper"],
            "best_six_errors": best_six,
            "whisper_text": texts["whisper"],
        })

    total_ref = sum(item["ref_chars"] for item in per_row)
    five_oracle = five_errors_total / total_ref if total_ref else 0.0
    six_oracle = six_errors_total / total_ref if total_ref else 0.0
    payload = {
        "artifact_kind": "r15_whisper_probe_evaluation",
        "schema_version": "v1",
        "model": "whisper-large-v3",
        "row_count": len(per_row),
        "five_way_oracle_cer": float(five_oracle),
        "six_way_oracle_cer": float(six_oracle),
        "oracle_gain": float(five_oracle - six_oracle),
        "hard_recovered": hard_recovered,
        "hard_improved": hard_improved,
        "control_improved": control_improved,
        "per_row": per_row,
        "decision": "PROCEED_TO_FULL_DECODE" if (five_oracle - six_oracle) >= 0.005 else "REJECT",
        "criterion": "six-way oracle must drop >= 0.005 absolute vs the five-way 0.3115",
    }
    output_root = args.output_root
    if output_root.exists():
        raise FileExistsError(f"probe evaluation output already exists: {output_root}")
    output_root.mkdir(parents=True)
    (output_root / "probe_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: payload[k] for k in ("five_way_oracle_cer", "six_way_oracle_cer", "oracle_gain", "hard_recovered", "control_improved", "decision")}, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "decode":
        return command_decode(argv[1:])
    if argv and argv[0] == "evaluate":
        return command_evaluate(argv[1:])
    raise SystemExit("usage: r15_whisper_probe.py decode|evaluate [args...]")


if __name__ == "__main__":
    raise SystemExit(main())
