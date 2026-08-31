"""Dry-run or explicitly execute one audited R97 FunASR training job."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.r97_asr_train import TrainingConfig, run_training


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=REPO_ROOT / "configs/r97_public_asr_plan.json")
    parser.add_argument("--model", default=str(REPO_ROOT / "dataset/asr_seaco_paraformer"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("lora", "freeze_encoder"), default="lora")
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accum-grad", type=int, default=8)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    config = TrainingConfig(
        plan_path=args.plan,
        bundle_summary=args.bundle_summary,
        output_dir=args.output_dir,
        model=args.model,
        device=args.device,
        mode=args.mode,
        seed=args.seed,
        learning_rate=args.learning_rate,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        accum_grad=args.accum_grad,
        early_stopping_patience=args.early_stopping_patience,
        warmup_steps=args.warmup_steps,
        num_workers=args.num_workers,
        precision=args.precision,
    )
    result = run_training(config, dry_run=not args.execute)
    print(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True, default=str))
    return 0 if result.return_code in (None, 0) else result.return_code


if __name__ == "__main__":
    raise SystemExit(main())
