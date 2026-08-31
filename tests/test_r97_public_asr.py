from __future__ import annotations

import json
from pathlib import Path

import pytest

from xh202615.r97_asr_train import TrainingConfig, build_train_argv, run_training
from xh202615.r97_public_data import build_public_asr_bundle


REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = REPO_ROOT / "configs/r97_public_asr_plan.json"


def _metadata(tmp_path: Path, *, row_count: int = 9) -> tuple[Path, Path]:
    public_root = tmp_path / "public"
    public_root.mkdir(parents=True)
    rows = []
    classes = ("general", "command", "hard")
    for index in range(row_count):
        source = public_root / f"audio-{index}.wav"
        source.write_bytes(f"audio-{index}".encode())
        target = f"开灯{index}"
        rows.append(
            {
                "key": f"sample-{index}",
                "source": str(source),
                "target": target,
                "dataset": "aishell_1",
                "speaker_id": f"speaker-{index}",
                "template_group": f"template-{index}",
                "parent_id": f"parent-{index}",
                "augmentation_id": "original",
                "sampling_class": classes[index % len(classes)],
                "source_len": 100 + index,
                "target_len": len(target),
            }
        )
    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return metadata, public_root


def _bundle(tmp_path: Path):
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    metadata, public_root = _metadata(tmp_path)
    return build_public_asr_bundle(
        metadata,
        public_root,
        tmp_path / "bundle",
        seed=plan["seed"],
        split_ratios=plan["split_ratios"],
        allowed_datasets=plan["allowed_datasets"],
        forbidden_source_fragments=plan["forbidden_source_fragments"],
        sampling_repeats=plan["sampling_repeats"],
    )


def _training_config(tmp_path: Path, **overrides: object) -> TrainingConfig:
    bundle = _bundle(tmp_path)
    values: dict[str, object] = {
        "plan_path": PLAN_PATH,
        "bundle_summary": bundle.summary_path,
        "output_dir": tmp_path / "train-output",
        "model": "paraformer-zh",
        "device": "cuda:0",
        "mode": "lora",
    }
    values.update(overrides)
    return TrainingConfig(**values)


def test_bundle_is_reproducible_and_identity_disjoint(tmp_path: Path) -> None:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    metadata, public_root = _metadata(tmp_path)
    first = build_public_asr_bundle(
        metadata,
        public_root,
        tmp_path / "first",
        seed=plan["seed"],
        split_ratios=plan["split_ratios"],
        allowed_datasets=plan["allowed_datasets"],
        forbidden_source_fragments=plan["forbidden_source_fragments"],
        sampling_repeats=plan["sampling_repeats"],
    )
    second = build_public_asr_bundle(
        metadata,
        public_root,
        tmp_path / "second",
        seed=plan["seed"],
        split_ratios=plan["split_ratios"],
        allowed_datasets=plan["allowed_datasets"],
        forbidden_source_fragments=plan["forbidden_source_fragments"],
        sampling_repeats=plan["sampling_repeats"],
    )
    first_summary = json.loads(first.summary_path.read_text())
    second_summary = json.loads(second.summary_path.read_text())
    assert first_summary["assignment_sha256"] == second_summary["assignment_sha256"]
    assert all(first_summary["unique_row_counts"][split] > 0 for split in ("train", "valid", "test"))

    audit = [json.loads(line) for line in first.audit_manifest.read_text().splitlines()]
    for identity in ("speaker_id", "parent_id", "template_group"):
        seen: dict[str, str] = {}
        for row in audit:
            previous = seen.setdefault(row[identity], row["split"])
            assert previous == row["split"]


def test_train_repetitions_are_explicit_and_validation_is_not_repeated(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    train_rows = [json.loads(line) for line in bundle.train_manifest.read_text().splitlines()]
    valid_rows = [json.loads(line) for line in bundle.valid_manifest.read_text().splitlines()]
    assert any("__repeat" in row["key"] for row in train_rows)
    assert all("__repeat" not in row["key"] for row in valid_rows)


def test_unapproved_dataset_and_source_escape_are_rejected(tmp_path: Path) -> None:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    metadata, public_root = _metadata(tmp_path)
    rows = [json.loads(line) for line in metadata.read_text().splitlines()]
    rows[0]["dataset"] = "dataset_a"
    metadata.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="not approved"):
        build_public_asr_bundle(
            metadata,
            public_root,
            tmp_path / "bad-dataset",
            seed=plan["seed"],
            split_ratios=plan["split_ratios"],
            allowed_datasets=plan["allowed_datasets"],
            forbidden_source_fragments=plan["forbidden_source_fragments"],
            sampling_repeats=plan["sampling_repeats"],
        )

    metadata, public_root = _metadata(tmp_path / "escape")
    rows = [json.loads(line) for line in metadata.read_text().splitlines()]
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"outside")
    rows[0]["source"] = str(outside)
    metadata.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="escapes public root"):
        build_public_asr_bundle(
            metadata,
            public_root,
            tmp_path / "bad-source",
            seed=plan["seed"],
            split_ratios=plan["split_ratios"],
            allowed_datasets=plan["allowed_datasets"],
            forbidden_source_fragments=plan["forbidden_source_fragments"],
            sampling_repeats=plan["sampling_repeats"],
        )


def test_r97_command_uses_real_funasr_14_dataset_arguments(tmp_path: Path) -> None:
    argv = build_train_argv(_training_config(tmp_path))
    rendered = " ".join(argv)
    assert "train_data_set_list=" in rendered
    assert "valid_data_set_list=" in rendered
    assert "dataset_conf.data_list=" not in rendered
    assert "train_conf.max_epoch=10" in argv
    assert "train_conf.early_stopping_patience=2" in argv
    assert "optim_conf.lr=0.0001" in argv
    assert "lora_only=true" in argv
    assert "use_fp16=true" in argv


def test_dry_run_is_non_executing_and_bundle_tampering_fails_closed(tmp_path: Path) -> None:
    config = _training_config(tmp_path)
    result = run_training(config, dry_run=True)
    assert result.executed is False
    assert result.return_code is None
    config.bundle_summary.with_name("train.jsonl").write_text("tampered\n")
    with pytest.raises(ValueError, match="train manifest digest mismatch"):
        run_training(config, dry_run=True)


def test_cpu_and_existing_output_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cuda:N"):
        run_training(_training_config(tmp_path, device="cpu"), dry_run=True)

    separate = tmp_path / "existing-case"
    separate.mkdir()
    config = _training_config(separate)
    config.output_dir.mkdir()
    with pytest.raises(ValueError, match="output directory already exists"):
        run_training(config, dry_run=True)
