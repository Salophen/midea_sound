"""Prepare, decode, and evaluate a low-resource domain-biased Whisper probe."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r11_pvad_oracle_oof import load_canonical_rows
from scripts.r15_whisper_probe import _load_audio_map, _load_wav_16k_mono
from xh202615.metrics import cer_stats
from xh202615.r12_candidate_router import ROUTER_ACTIONS
from xh202615.r23_dev_protocol import load_r23_dev_manifest


DOMAIN_PROMPT = (
    "以下是普通话智能家居语音指令：打开关闭空调，调节温度风速风量风向，"
    "窗帘灯光烟机洗衣机洗碗机，制冷制热除湿睡眠省电模式，百分之。"
)
HARD_COUNT = 32
CONTROL_COUNT = 16


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"R26 output already exists: {path}")
    path.write_bytes(payload)


def command_prepare(args: argparse.Namespace) -> int:
    manifest = load_r23_dev_manifest(args.dev_manifest)
    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    rows = {row.id: row for row in load_canonical_rows(args.canonical_input_jsonl)}
    if not isinstance(labels, dict):
        raise ValueError("R26 core labels are invalid")
    scored = []
    for sample_id, label in labels.items():
        if label is None:
            continue
        if manifest.roles_by_id.get(sample_id) != "train_core":
            raise ValueError("R26 core label lies outside train_core")
        row = rows[sample_id]
        ref = cer_stats(str(label), "").ref_chars
        best = min(cer_stats(str(label), row.texts[action]).errors for action in ROUTER_ACTIONS)
        scored.append((best / max(ref, 1), best, sample_id))
    hard = [sample_id for _cer, _errors, sample_id in sorted(scored, reverse=True)[:HARD_COUNT]]
    hard_set = set(hard)
    easy = [sample_id for cer, _errors, sample_id in sorted(scored) if cer == 0.0 and sample_id not in hard_set]
    medium = [
        sample_id
        for cer, _errors, sample_id in sorted(scored)
        if 0.0 < cer < 0.5 and sample_id not in hard_set
    ]
    control = easy[: CONTROL_COUNT // 2] + medium[: CONTROL_COUNT // 2]
    ids = hard + control
    if len(ids) != HARD_COUNT + CONTROL_COUNT or len(ids) != len(set(ids)):
        raise ValueError("R26 probe selection is incomplete or duplicated")
    ids_path = args.output_root / "probe_ids.txt"
    _write_new(ids_path, ("\n".join(ids) + "\n").encode("utf-8"))
    payload = {
        "artifact_kind": "r26_whisper_domain_probe_selection",
        "schema_version": "v1",
        "hard_count": len(hard),
        "control_count": len(control),
        "ids_sha256": _sha_bytes(ids_path.read_bytes()),
        "hard_ids": hard,
        "control_ids": control,
        "selection_note": "hard rows use core labels for candidate-family probing only; controls guard regressions",
        "domain_prompt_sha256": _sha_bytes(DOMAIN_PROMPT.encode("utf-8")),
    }
    _write_new(
        args.output_root / "selection.json",
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n",
    )
    print(json.dumps({"hard": len(hard), "control": len(control), "ids": str(ids_path)}, ensure_ascii=False))
    return 0


def command_decode(args: argparse.Namespace) -> int:
    import torch

    torch.set_num_threads(args.threads)
    import whisper

    audio = _load_audio_map(args.dataset_root)
    ids = [line for line in args.ids_file.read_text(encoding="utf-8").splitlines() if line]
    if missing := [sample_id for sample_id in ids if sample_id not in audio]:
        raise ValueError(f"R26 probe IDs missing audio: {missing[:5]}")
    done = set()
    if args.output.exists():
        done = {
            str(json.loads(line)["id"])
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line
        }
    model = whisper.load_model(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        for position, sample_id in enumerate(ids):
            if sample_id in done:
                continue
            source = Path(audio[sample_id]["command_audio"])
            started = time.perf_counter()
            result = model.transcribe(
                _load_wav_16k_mono(source),
                language="zh",
                task="transcribe",
                condition_on_previous_text=False,
                initial_prompt=DOMAIN_PROMPT,
                temperature=0.0,
                beam_size=5,
                patience=1.0,
                fp16=False,
                verbose=False,
            )
            record = {
                "id": sample_id,
                "text": str(result.get("text", "")).strip(),
                "audio_sha256": _sha_bytes(source.read_bytes()),
                "recipe": "whisper_turbo_domain_prompt_beam5_v1",
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if (position + 1) % 8 == 0:
                print(json.dumps({"completed": position + 1, "total": len(ids)}))
    print(json.dumps({"complete": len(ids), "output": str(args.output)}, ensure_ascii=False))
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    from zhconv import convert as zh_convert

    labels = json.loads(args.train_core_labels.read_text(encoding="utf-8-sig"))
    rows = {row.id: row for row in load_canonical_rows(args.canonical_input_jsonl)}
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    hard = set(selection["hard_ids"])
    decoded = {
        str(item["id"]): item
        for item in (
            json.loads(line)
            for line in args.decode_output.read_text(encoding="utf-8").splitlines()
            if line
        )
    }
    expected = set(selection["hard_ids"]) | set(selection["control_ids"])
    if set(decoded) != expected:
        raise ValueError("R26 decode output does not exactly cover the probe")
    existing_errors = domain_errors = oracle_before = oracle_after = ref_chars = 0
    improved = hard_improved = control_improved = 0
    per_row = []
    for sample_id in sorted(expected):
        label = str(labels[sample_id])
        row = rows[sample_id]
        domain_text = zh_convert(str(decoded[sample_id]["text"]), "zh-cn")
        current_whisper = cer_stats(label, row.whisper_text).errors
        domain = cer_stats(label, domain_text).errors
        best = min(cer_stats(label, row.texts[action]).errors for action in ROUTER_ACTIONS)
        ref = cer_stats(label, "").ref_chars
        existing_errors += current_whisper
        domain_errors += domain
        oracle_before += best
        oracle_after += min(best, domain)
        ref_chars += ref
        is_improved = domain < best
        improved += int(is_improved)
        hard_improved += int(is_improved and sample_id in hard)
        control_improved += int(is_improved and sample_id not in hard)
        per_row.append(
            {
                "id": sample_id,
                "hard": sample_id in hard,
                "ref_chars": ref,
                "current_whisper_errors": current_whisper,
                "domain_whisper_errors": domain,
                "existing_oracle_errors": best,
                "expanded_oracle_errors": min(best, domain),
            }
        )
    gain = oracle_before - oracle_after
    proceed = gain >= 8 and improved >= 4
    payload = {
        "artifact_kind": "r26_whisper_domain_probe_evaluation",
        "schema_version": "v1",
        "decision": "PROCEED_TO_CORE_DECODE" if proceed else "REJECT",
        "criterion": {"oracle_gain_chars": 8, "improved_rows": 4},
        "rows": len(expected),
        "ref_chars": ref_chars,
        "current_whisper_errors": existing_errors,
        "domain_whisper_errors": domain_errors,
        "oracle_before_errors": oracle_before,
        "oracle_after_errors": oracle_after,
        "oracle_gain_chars": gain,
        "improved_rows": improved,
        "hard_improved": hard_improved,
        "control_improved": control_improved,
        "per_row": per_row,
    }
    _write_new(
        args.output,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n",
    )
    print(json.dumps({key: payload[key] for key in ("decision", "oracle_gain_chars", "improved_rows", "hard_improved", "control_improved")}, ensure_ascii=False))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--canonical-input-jsonl", type=Path, required=True)
    prepare.add_argument("--dev-manifest", type=Path, required=True)
    prepare.add_argument("--train-core-labels", type=Path, required=True)
    prepare.add_argument("--output-root", type=Path, required=True)
    decode = sub.add_parser("decode")
    decode.add_argument("--dataset-root", type=Path, required=True)
    decode.add_argument("--ids-file", type=Path, required=True)
    decode.add_argument("--model", default="turbo")
    decode.add_argument("--threads", type=int, default=4)
    decode.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--canonical-input-jsonl", type=Path, required=True)
    evaluate.add_argument("--train-core-labels", type=Path, required=True)
    evaluate.add_argument("--selection", type=Path, required=True)
    evaluate.add_argument("--decode-output", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        return command_prepare(args)
    if args.command == "decode":
        if not 1 <= args.threads <= 4:
            raise ValueError("R26 decode thread cap must be between 1 and 4")
        return command_decode(args)
    return command_evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
