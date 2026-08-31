"""Audited FunASR launcher for public-only R97 ASR fine-tuning."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence


TrainMode = Literal["lora", "freeze_encoder"]
Precision = Literal["fp16", "bf16", "fp32"]
_FUNASR_KEYS = frozenset({"key", "source", "target", "source_len", "target_len"})
_AUDIT_KEYS = frozenset(
    {
        "key",
        "split",
        "dataset",
        "speaker_id",
        "template_group",
        "parent_id",
        "augmentation_id",
        "sampling_class",
        "sampling_repeat",
        "source_sha256",
    }
)


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"JSON object required: {path}")
    return raw


@dataclass(frozen=True)
class TrainingConfig:
    plan_path: Path
    bundle_summary: Path
    output_dir: Path
    model: str
    device: str
    mode: TrainMode
    seed: int = 20260831
    learning_rate: float = 1e-4
    max_epochs: int = 10
    batch_size: int = 1
    accum_grad: int = 8
    early_stopping_patience: int = 2
    warmup_steps: int = 2000
    num_workers: int = 2
    precision: Precision = "fp16"


@dataclass(frozen=True)
class TrainingResult:
    argv: tuple[str, ...]
    executed: bool
    return_code: int | None
    plan_sha256: str
    bundle_summary_sha256: str


def _validate_number(name: str, value: object, *, minimum: float, maximum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not minimum <= float(value) <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")


def _load_plan(path: Path) -> dict[str, Any]:
    plan = _read_json(path)
    if plan.get("schema_version") != "r97_public_asr_plan_v1":
        raise ValueError("unsupported R97 plan schema")
    policy = plan.get("policy")
    if not isinstance(policy, dict):
        raise ValueError("R97 plan policy is missing")
    if policy.get("training_scope") != "public_and_independent_only":
        raise ValueError("R97 training scope must remain public-only")
    if policy.get("dataset_a_b_usage") != "evaluation_only":
        raise ValueError("Dataset-A/B must remain evaluation-only")
    if policy.get("sealed_validation_usage") != "forbidden":
        raise ValueError("sealed validation must remain forbidden")
    if not isinstance(plan.get("allowed_datasets"), list) or not plan["allowed_datasets"]:
        raise ValueError("approved dataset list is empty")
    if not isinstance(plan.get("forbidden_source_fragments"), list):
        raise ValueError("forbidden source fragment list is missing")
    return plan


def _validate_summary(path: Path, plan: Mapping[str, Any]) -> tuple[dict[str, Any], Path, Path]:
    summary = _read_json(path)
    supplied_digest = summary.get("summary_sha256")
    payload = {key: value for key, value in summary.items() if key != "summary_sha256"}
    if not isinstance(supplied_digest, str) or supplied_digest != _digest(payload):
        raise ValueError("bundle summary digest mismatch")
    if summary.get("schema_version") != "r97_public_asr_bundle_v1":
        raise ValueError("unsupported R97 bundle schema")
    if summary.get("policy") != "public_and_independent_only":
        raise ValueError("training bundle is not public-only")
    if set(summary.get("allowed_datasets", ())) - set(plan["allowed_datasets"]):
        raise ValueError("bundle contains a dataset outside the approved plan")
    manifest_digests = summary.get("manifest_sha256")
    if not isinstance(manifest_digests, dict) or set(manifest_digests) != {"train", "valid", "test"}:
        raise ValueError("bundle manifest digests are incomplete")
    root = Path(path).parent
    train_manifest = root / "train.jsonl"
    valid_manifest = root / "valid.jsonl"
    for split, manifest in (("train", train_manifest), ("valid", valid_manifest), ("test", root / "test.jsonl")):
        if not manifest.is_file() or _sha_file(manifest) != manifest_digests[split]:
            raise ValueError(f"{split} manifest digest mismatch")
    audit_path = root / "audit.jsonl"
    if not audit_path.is_file() or _sha_file(audit_path) != summary.get("audit_sha256"):
        raise ValueError("audit manifest digest mismatch")
    return summary, train_manifest, valid_manifest


def _load_audit(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        raw = json.loads(line)
        if not isinstance(raw, dict) or frozenset(raw) != _AUDIT_KEYS:
            raise ValueError(f"invalid audit row at {path}:{line_number}")
        key = raw["key"]
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError(f"invalid or duplicate audit key at {path}:{line_number}")
        rows[key] = raw
    if not rows:
        raise ValueError("audit manifest is empty")
    for identity in ("speaker_id", "parent_id", "template_group"):
        split_by_identity: dict[str, str] = {}
        for row in rows.values():
            if identity == "template_group" and row["sampling_class"] == "general":
                continue
            previous = split_by_identity.setdefault(row[identity], row["split"])
            if previous != row["split"]:
                raise ValueError(f"{identity} crosses data splits")
    return rows


def _validate_funasr_manifest(
    path: Path,
    *,
    expected_split: str,
    audit_rows: Mapping[str, Mapping[str, Any]],
    public_root: Path,
    forbidden_fragments: Sequence[str],
) -> None:
    root = public_root.resolve(strict=True)
    forbidden = tuple(item.casefold().replace("\\", "/") for item in forbidden_fragments)
    seen_keys: set[str] = set()
    base_keys: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        raw = json.loads(line)
        if not isinstance(raw, dict) or frozenset(raw) != _FUNASR_KEYS:
            raise ValueError(f"invalid FunASR row at {path}:{line_number}")
        key = raw["key"]
        if not isinstance(key, str) or not key or key in seen_keys:
            raise ValueError(f"invalid or duplicate FunASR key at {path}:{line_number}")
        seen_keys.add(key)
        base_key = key.split("__repeat", 1)[0]
        audit = audit_rows.get(base_key)
        if audit is None or audit["split"] != expected_split:
            raise ValueError(f"FunASR row has no matching {expected_split} audit record")
        base_keys.add(base_key)
        source = Path(raw["source"]).resolve(strict=True)
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError("FunASR audio source escapes public root") from exc
        if any(fragment in source.as_posix().casefold() for fragment in forbidden):
            raise ValueError("FunASR manifest contains a forbidden source")
        if not isinstance(raw["target"], str) or not raw["target"].strip():
            raise ValueError("FunASR target must be nonempty")
        if raw["target_len"] != len(raw["target"]):
            raise ValueError("FunASR target_len mismatch")
    expected_keys = {key for key, row in audit_rows.items() if row["split"] == expected_split}
    if base_keys != expected_keys:
        raise ValueError(f"{expected_split} manifest coverage mismatch")


def validate_training_config(config: TrainingConfig) -> tuple[str, str, Path, Path]:
    if config.mode not in {"lora", "freeze_encoder"}:
        raise ValueError(f"unsupported training mode: {config.mode!r}")
    if config.precision not in {"fp16", "bf16", "fp32"}:
        raise ValueError(f"unsupported precision: {config.precision!r}")
    if not config.model.strip():
        raise ValueError("model must be nonempty")
    if not config.device.startswith("cuda:"):
        raise ValueError("R97 training requires an explicit cuda:N device")
    if isinstance(config.seed, bool) or not isinstance(config.seed, int) or config.seed < 0:
        raise ValueError("seed must be a non-negative integer")
    _validate_number("learning_rate", config.learning_rate, minimum=1e-7, maximum=1e-2)
    _validate_number("max_epochs", config.max_epochs, minimum=1, maximum=50)
    _validate_number("batch_size", config.batch_size, minimum=1, maximum=256)
    _validate_number("accum_grad", config.accum_grad, minimum=1, maximum=256)
    _validate_number("early_stopping_patience", config.early_stopping_patience, minimum=1, maximum=20)
    _validate_number("warmup_steps", config.warmup_steps, minimum=0, maximum=1_000_000)
    _validate_number("num_workers", config.num_workers, minimum=0, maximum=64)
    if config.output_dir.exists():
        raise ValueError(f"output directory already exists: {config.output_dir}")

    plan = _load_plan(config.plan_path)
    summary, train_manifest, valid_manifest = _validate_summary(config.bundle_summary, plan)
    public_root = Path(summary["public_root"])
    audit_rows = _load_audit(Path(config.bundle_summary).parent / "audit.jsonl")
    for split, manifest in (("train", train_manifest), ("valid", valid_manifest)):
        _validate_funasr_manifest(
            manifest,
            expected_split=split,
            audit_rows=audit_rows,
            public_root=public_root,
            forbidden_fragments=plan["forbidden_source_fragments"],
        )
    return _sha_file(config.plan_path), _sha_file(config.bundle_summary), train_manifest, valid_manifest


def build_train_argv(config: TrainingConfig) -> tuple[str, ...]:
    """Build the exact FunASR 1.4.1 command after all audit checks pass."""
    _, _, train_manifest, valid_manifest = validate_training_config(config)
    argv = [
        sys.executable,
        "-m",
        "funasr.bin.train_ds",
        f"model={config.model}",
        f"device={config.device}",
        f"output_dir={config.output_dir}",
        f"seed={config.seed}",
        f"train_data_set_list={train_manifest}",
        f"valid_data_set_list={valid_manifest}",
        f"optim_conf.lr={config.learning_rate}",
        f"train_conf.max_epoch={config.max_epochs}",
        f"train_conf.accum_grad={config.accum_grad}",
        f"train_conf.early_stopping_patience={config.early_stopping_patience}",
        f"scheduler_conf.warmup_steps={config.warmup_steps}",
        f"dataset_conf.batch_size={config.batch_size}",
        f"dataset_conf.num_workers={config.num_workers}",
    ]
    if config.precision == "fp16":
        argv.append("use_fp16=true")
    elif config.precision == "bf16":
        argv.append("use_bf16=true")
    if config.mode == "lora":
        argv.extend(("lora_only=true", "decoder_conf.lora_list=[q,k,v,o]"))
    else:
        argv.append("freeze_param=encoder")
    return tuple(argv)


def _subprocess_runner(argv: Sequence[str]) -> int:
    return subprocess.run(tuple(argv), check=False).returncode


def run_training(
    config: TrainingConfig,
    *,
    dry_run: bool = False,
    runner: Callable[[Sequence[str]], int] | None = None,
) -> TrainingResult:
    plan_sha256, bundle_sha256, _, _ = validate_training_config(config)
    argv = build_train_argv(config)
    if dry_run:
        return TrainingResult(argv, False, None, plan_sha256, bundle_sha256)
    code = (runner or _subprocess_runner)(argv)
    return TrainingResult(argv, True, code, plan_sha256, bundle_sha256)
