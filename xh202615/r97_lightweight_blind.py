"""Generate, decode and open the single-use zero-download L0-B blind holdout."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .r97_lightweight_decode import _firered_decoder, _nano_decoder, _seaco_decoder
from .r97_lightweight_l0b import _sha_file, evaluate_rows
from .r97_lightweight_pilot import PilotSpec, _read_pcm16, _synthesize, _write_pcm16, apply_condition


_CONDITIONS = ("clean", "white_snr15", "pink_snr10", "echo", "overlap_sir5")
_VOICES = (
    "Rocko (中文（中国大陆）)",
    "Sandy (中文（中国大陆）)",
    "Shelley (中文（中国大陆）)",
)
_ROOMS = ("客厅", "卧室", "书房", "厨房", "阳台")


@dataclass(frozen=True)
class BlindGenerationResult:
    root: Path
    manifest_path: Path
    labels_path: Path
    seal_path: Path
    row_count: int


@dataclass(frozen=True)
class BlindDecodeResult:
    output_path: Path
    backend: str
    row_count: int
    empty_count: int
    output_sha256: str


@dataclass(frozen=True)
class BlindEvaluationResult:
    report_path: Path
    decision: str
    saved_chars: int
    relative_cer_reduction: float
    improved_rows: int
    bootstrap_p05: float


def build_blind_specs() -> tuple[PilotSpec, ...]:
    rows: list[tuple[str, str]] = []
    rows.extend(
        ("blind_can_toggle", f"现在可以把{room}{device}{action}吗")
        for room, device, action in itertools.product(_ROOMS, ("灯光", "电视"), ("开启", "关闭"))
    )
    rows.extend(
        ("blind_switch_state", f"请将{room}的{device}切换为{state}状态")
        for room, device, state in itertools.product(_ROOMS, ("窗帘", "新风"), ("运行", "停止"))
    )
    rows.extend(
        ("blind_change_temperature", f"把{room}空调温度改为{value}就好")
        for room, value in itertools.product(_ROOMS[:4], ("十六度", "十九度", "二十三度", "二十六度", "百分之五十"))
    )
    rows.extend(
        ("blind_move_curtain", f"请让{room}窗帘往{direction}移动一些")
        for room, direction in itertools.product(_ROOMS, ("上方", "下方", "左边", "右边"))
    )
    if len(rows) != 80 or len({text for _, text in rows}) != 80:
        raise AssertionError("blind holdout must contain 80 unique texts")
    rates = (180, 210, 240)
    return tuple(
        PilotSpec(
            key=f"r97-blind-{index:04d}",
            split="blind",
            voice=_VOICES[index % len(_VOICES)],
            template_group=family,
            target=target,
            condition=_CONDITIONS[index % len(_CONDITIONS)],
            tts_rate=rates[index % len(rates)],
        )
        for index, (family, target) in enumerate(rows)
    )


def generate_blind_holdout(
    old_metadata_path: Path,
    config_path: Path,
    frozen_root: Path,
    output_root: Path,
) -> BlindGenerationResult:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    frozen_root = Path(frozen_root)
    protocol_seal_path = frozen_root / "protocol_seal.json"
    protocol = json.loads(protocol_seal_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_BLIND_GENERATION":
        raise ValueError("L0-B protocol was not frozen before blind generation")
    if protocol.get("config_sha256") != _sha_file(config_path):
        raise ValueError("frozen config digest mismatch")
    if protocol.get("model_sha256") != _sha_file(frozen_root / "model.json"):
        raise ValueError("frozen model digest mismatch")
    if config["policy"].get("network_downloads") != "forbidden":
        raise ValueError("network policy changed")
    specs = build_blind_specs()
    if len(specs) != int(config["blind_holdout"]["row_count"]):
        raise ValueError("blind row count differs from frozen gate")
    old_rows = [json.loads(line) for line in Path(old_metadata_path).read_text(encoding="utf-8").splitlines()]
    old_voices = {row["speaker_id"] for row in old_rows}
    old_templates = {row["template_group"] for row in old_rows}
    if {f"macos-{spec.voice}" for spec in specs} & old_voices:
        raise ValueError("blind voices overlap old development voices")
    if {spec.template_group for spec in specs} & old_templates:
        raise ValueError("blind templates overlap old development templates")

    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}-stage-", dir=output_root.parent))
    try:
        clean_root, audio_root = stage / "clean", stage / "audio"
        clean_root.mkdir()
        audio_root.mkdir()
        clean_samples: dict[str, np.ndarray] = {}
        for spec in specs:
            aiff_path = clean_root / f"{spec.key}.aiff"
            wav_path = clean_root / f"{spec.key}.wav"
            _synthesize(spec, aiff_path, wav_path)
            clean_samples[spec.key], _ = _read_pcm16(wav_path)
            aiff_path.unlink()
        manifest_rows: list[dict[str, Any]] = []
        label_rows: list[dict[str, Any]] = []
        for index, spec in enumerate(specs):
            distractor = specs[(index + 1) % len(specs)]
            seed = int.from_bytes(hashlib.sha256(f"20260831\0{spec.key}".encode()).digest()[:8], "big")
            output = apply_condition(
                clean_samples[spec.key], spec.condition,
                rng=np.random.default_rng(seed),
                distractor=clean_samples[distractor.key],
            )
            wav_path = audio_root / f"{spec.key}.wav"
            _write_pcm16(wav_path, output)
            verified, sample_rate = _read_pcm16(wav_path)
            manifest_rows.append({
                "key": spec.key,
                "split": "blind",
                "source": str((output_root / "audio" / wav_path.name).resolve(strict=False)),
                "source_sha256": _sha_file(wav_path),
                "parent_id": spec.key,
                "augmentation_id": spec.condition,
                "source_len": max(1, int(verified.size * 100 / sample_rate)),
            })
            label_rows.append({
                "key": spec.key,
                "target": unicodedata.normalize("NFKC", spec.target).strip(),
                "speaker_id": f"macos-{spec.voice}",
                "template_group": spec.template_group,
            })
        manifest_path, labels_path = stage / "manifest.jsonl", stage / "labels.jsonl"
        manifest_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in manifest_rows),
            encoding="utf-8", newline="\n",
        )
        labels_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in label_rows),
            encoding="utf-8", newline="\n",
        )
        generation_seal = {
            "schema_version": "r97_lightweight_l0b_blind_generation_seal_v1",
            "status": "BLIND_GENERATED_NOT_EVALUATED",
            "row_count": len(specs),
            "manifest_sha256": _sha_file(manifest_path),
            "labels_sha256": _sha_file(labels_path),
            "protocol_seal_sha256": _sha_file(protocol_seal_path),
            "frozen_model_sha256": protocol["model_sha256"],
            "voice_count": len({spec.voice for spec in specs}),
            "template_family_count": len({spec.template_group for spec in specs}),
            "condition_counts": {
                condition: sum(spec.condition == condition for spec in specs) for condition in _CONDITIONS
            },
            "voice_overlap_with_development": 0,
            "template_overlap_with_development": 0,
            "network_downloads": False,
        }
        seal_path = stage / "generation_seal.json"
        seal_path.write_text(
            json.dumps(generation_seal, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        report_path = stage / "report.json"
        report_path.write_text(
            json.dumps({
                "row_count": len(specs),
                "hours": sum(row["source_len"] for row in manifest_rows) / 100 / 3600,
                "manifest_sha256": generation_seal["manifest_sha256"],
                "labels_sha256": generation_seal["labels_sha256"],
                "network_downloads": False,
            }, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        shutil.rmtree(clean_root)
        os.replace(stage, output_root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return BlindGenerationResult(
        root=output_root,
        manifest_path=output_root / "manifest.jsonl",
        labels_path=output_root / "labels.jsonl",
        seal_path=output_root / "generation_seal.json",
        row_count=len(specs),
    )


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != 80 or len({row["key"] for row in rows}) != 80:
        raise ValueError("blind manifest coverage mismatch")
    for row in rows:
        source = Path(row["source"])
        if not source.is_file() or _sha_file(source) != row["source_sha256"]:
            raise ValueError(f"blind audio digest mismatch: {row['key']}")
    return rows


def decode_blind(manifest_path: Path, output_path: Path, *, backend: str, model_dir: Path) -> BlindDecodeResult:
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    rows = _load_manifest(manifest_path)
    factories = {"seaco": _seaco_decoder, "firered": _firered_decoder, "nano": _nano_decoder}
    if backend not in factories:
        raise ValueError(f"unsupported blind backend: {backend}")
    decode, recipe = factories[backend](Path(model_dir))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, Any]] = []
    for position, row in enumerate(rows, start=1):
        output_rows.append({
            "key": row["key"],
            "text": decode(Path(row["source"])),
            "audio_sha256": row["source_sha256"],
            "recipe": recipe,
        })
        if position % 20 == 0:
            print(json.dumps({"backend": backend, "completed": position, "total": 80}), flush=True)
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8", newline="\n",
    )
    return BlindDecodeResult(
        output_path=output_path,
        backend=backend,
        row_count=len(output_rows),
        empty_count=sum(not row["text"] for row in output_rows),
        output_sha256=_sha_file(output_path),
    )


def _bootstrap_p05(details: Sequence[Mapping[str, Any]], *, seed: int, replicates: int = 2000) -> float:
    values = np.asarray([int(row["saved_chars"]) for row in details], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(replicates, len(values)), replace=True).sum(axis=1)
    return float(np.quantile(samples, 0.05))


def evaluate_blind_once(
    blind_root: Path,
    frozen_root: Path,
    config_path: Path,
    decode_paths: Mapping[str, Path],
    report_path: Path,
) -> BlindEvaluationResult:
    report_path = Path(report_path)
    if report_path.exists():
        raise FileExistsError("blind holdout has already been opened")
    blind_root, frozen_root = Path(blind_root), Path(frozen_root)
    generation = json.loads((blind_root / "generation_seal.json").read_text(encoding="utf-8"))
    protocol = json.loads((frozen_root / "protocol_seal.json").read_text(encoding="utf-8"))
    if generation.get("status") != "BLIND_GENERATED_NOT_EVALUATED":
        raise ValueError("invalid blind generation status")
    if generation["protocol_seal_sha256"] != _sha_file(frozen_root / "protocol_seal.json"):
        raise ValueError("blind generation is not linked to this frozen protocol")
    if generation["manifest_sha256"] != _sha_file(blind_root / "manifest.jsonl"):
        raise ValueError("blind manifest changed after generation")
    if generation["labels_sha256"] != _sha_file(blind_root / "labels.jsonl"):
        raise ValueError("blind labels changed after generation")
    if protocol["config_sha256"] != _sha_file(config_path):
        raise ValueError("blind config differs from frozen config")
    if protocol["model_sha256"] != _sha_file(frozen_root / "model.json"):
        raise ValueError("blind model differs from frozen model")
    expected_backends = {"seaco", "firered", "nano"}
    if set(decode_paths) != expected_backends:
        raise ValueError("blind evaluation requires all three frozen local backends")

    manifest = {row["key"]: row for row in _load_manifest(blind_root / "manifest.jsonl")}
    labels = {
        row["key"]: row for row in _read_jsonl(blind_root / "labels.jsonl")
    }
    if set(labels) != set(manifest):
        raise ValueError("blind label coverage mismatch")
    metadata = {
        key: {**manifest[key], **labels[key]} for key in manifest
    }
    decodes: dict[str, dict[str, str]] = {}
    for backend, path in decode_paths.items():
        rows = _read_jsonl(path)
        values = {row["key"]: str(row.get("text", "")) for row in rows}
        if set(values) != set(manifest):
            raise ValueError(f"{backend} blind decode coverage mismatch")
        decodes[backend] = values
    model = json.loads((frozen_root / "model.json").read_text(encoding="utf-8"))
    hyperparameters = dict(protocol["selected_hyperparameters"])
    metrics, details = evaluate_rows(
        list(manifest), metadata, decodes, model, **hyperparameters
    )
    p05 = _bootstrap_p05(details, seed=20260831)
    gates = protocol["blind_holdout_gates"]
    passed = (
        metrics["saved_chars"] >= gates["oracle_saved_chars_min"]
        and metrics["relative_cer_reduction"] >= gates["relative_cer_reduction_min"]
        and metrics["improved_rows"] >= gates["improved_rows_min"]
        and p05 > gates["bootstrap_p05_min_exclusive"]
        and metrics["empty_candidate_rows"] <= gates["empty_candidate_count_max"]
    )
    decision = "PROCEED_TO_SELECTOR_INTEGRATION" if passed else "STOP_LIGHTWEIGHT_CHANNEL"
    condition_metrics: dict[str, Any] = {}
    for condition in _CONDITIONS:
        rows = [row for row in details if row["condition"] == condition]
        condition_metrics[condition] = {
            "rows": len(rows),
            "saved_chars": sum(int(row["saved_chars"]) for row in rows),
            "improved_rows": sum(int(row["saved_chars"]) > 0 for row in rows),
        }
    payload = {
        "schema_version": "r97_lightweight_l0b_blind_report_v1",
        "decision": decision,
        "opened_once": True,
        "sealed_validation_accessed": False,
        "network_downloads": False,
        "protocol_seal_sha256": _sha_file(frozen_root / "protocol_seal.json"),
        "generation_seal_sha256": _sha_file(blind_root / "generation_seal.json"),
        "decode_sha256": {backend: _sha_file(path) for backend, path in sorted(decode_paths.items())},
        "selected_hyperparameters": hyperparameters,
        "metrics": {**metrics, "group_bootstrap_saved_chars_p05": p05},
        "condition_metrics": condition_metrics,
        "gates": gates,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return BlindEvaluationResult(
        report_path=report_path,
        decision=decision,
        saved_chars=metrics["saved_chars"],
        relative_cer_reduction=metrics["relative_cer_reduction"],
        improved_rows=metrics["improved_rows"],
        bootstrap_p05=p05,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
