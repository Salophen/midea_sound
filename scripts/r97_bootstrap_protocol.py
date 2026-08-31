"""Seal the R97 public-only training protocol and inventory local readiness."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".m4a", ".ogg"})


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*args: str) -> str | None:
    result = subprocess.run(
        ("git", *args), cwd=REPO_ROOT, check=False, text=True, capture_output=True
    )
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


def _torch_state() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"installed": False, "version": None, "cuda_available": False, "cuda_device_count": 0}
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
    }


def build_protocol_seal(plan_path: Path, public_root: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("schema_version") != "r97_public_asr_plan_v1":
        raise ValueError("unsupported R97 plan schema")
    if plan.get("policy", {}).get("sealed_validation_usage") != "forbidden":
        raise ValueError("sealed validation policy is not fail-closed")
    installed: dict[str, dict[str, Any]] = {}
    for dataset in plan["allowed_datasets"]:
        path = public_root / dataset
        files = tuple(item for item in path.rglob("*") if item.is_file()) if path.is_dir() else ()
        audio_files = tuple(item for item in files if item.suffix.casefold() in _AUDIO_SUFFIXES)
        installed[dataset] = {
            "present": bool(files),
            "file_count": len(files),
            "bytes": sum(item.stat().st_size for item in files),
            "audio_present": bool(audio_files),
            "audio_file_count": len(audio_files),
            "audio_bytes": sum(item.stat().st_size for item in audio_files),
        }
    torch_state = _torch_state()
    disk = shutil.disk_usage(REPO_ROOT)
    public_audio_ready = any(item["audio_present"] for item in installed.values())
    return {
        "schema_version": "r97_protocol_seal_v1",
        "run_id": plan["run_id"],
        "plan_path": str(plan_path.resolve(strict=True)),
        "plan_sha256": _sha_file(plan_path),
        "git_head": _git_value("rev-parse", "HEAD"),
        "git_worktree_clean": subprocess.run(
            ("git", "diff", "--quiet"), cwd=REPO_ROOT, check=False
        ).returncode == 0,
        "policy": plan["policy"],
        "sealed_validation_guard": {
            "usage": "forbidden",
            "labels_read": False,
            "predictions_generated": False,
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch_state,
            "workspace_disk_free_bytes": disk.free,
        },
        "public_data": {
            "root": str(public_root.resolve(strict=False)),
            "datasets": installed,
            "any_dataset_present": any(item["present"] for item in installed.values()),
            "any_audio_present": public_audio_ready,
        },
        "readiness": {
            "p0_protocol_frozen": True,
            "p1_cuda_train_ready": torch_state["cuda_available"],
            "p2_public_data_present": public_audio_ready,
            "p3_training_authorized": False,
            "next_action": "prepare_public_data" if not public_audio_ready else "build_and_audit_public_bundle",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=REPO_ROOT / "configs/r97_public_asr_plan.json")
    parser.add_argument("--public-root", type=Path, default=REPO_ROOT / "data/raw_public")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "output/r97_public_asr_bootstrap")
    args = parser.parse_args(argv)
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    seal = build_protocol_seal(args.plan, args.public_root)
    args.output_root.mkdir(parents=True, exist_ok=False)
    output = args.output_root / "protocol_seal.json"
    output.write_text(
        json.dumps(seal, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"output": str(output), "readiness": seal["readiness"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
