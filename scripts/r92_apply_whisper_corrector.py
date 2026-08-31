"""Fit the frozen R71 correction recipe on development and apply it label-free."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r71_whisper_confusion_corrector_oof import _apply, _counts, _rules


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R92 paths must remain inside the current project")
    if args.output.exists() or args.manifest_output.exists():
        raise FileExistsError("R92 never overwrites artifacts")
    labels = json.loads(args.development_labels.read_text(encoding="utf-8-sig"))
    rows = sorted(_read_jsonl(args.development_atlas), key=lambda row: (len(str(row["id"])), str(row["id"])))
    canonical = {str(row["id"]): row for row in _read_jsonl(args.canonical_input)}
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    validation_ids = tuple(str(value) for value in selection["ids"])
    frozen = json.loads(args.frozen_result.read_text(encoding="utf-8"))
    config = dict(frozen["best"]["config"])
    if config != {"max_phrase": 4, "min_count": 2, "min_margin": 1, "purity": 0.7}:
        raise ValueError(f"unexpected frozen R71 config: {config}")
    development_whisper = {sample_id: str(canonical[sample_id]["whisper_text"]) for sample_id in labels}
    train_indexes = [index for index, row in enumerate(rows) if labels[str(row["id"])] is not None]
    counts = _counts(train_indexes, rows, labels, development_whisper, int(config["max_phrase"]))
    rules = _rules(counts, config)
    if not rules:
        raise ValueError("frozen Whisper corrector produced no rules")
    output_rows = [
        {"id": sample_id, "text": _apply(str(canonical[sample_id]["whisper_text"]), rules),
         "recipe": {"family": "full-development-whisper-confusion-corrector", **config}}
        for sample_id in validation_ids
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows), encoding="utf-8", newline="\n")
    payload = {
        "artifact_kind": "r92_whisper_corrector_inference", "schema_version": "v1",
        "validation_rows": len(output_rows), "rule_count": len(rules), "config": config,
        "validation_labels_opened": False,
        "rules": dict(sorted(rules.items())),
        "provenance": {
            "development_labels_sha256": _sha(args.development_labels),
            "development_atlas_sha256": _sha(args.development_atlas),
            "canonical_input_sha256": _sha(args.canonical_input),
            "selection_sha256": _sha(args.selection), "frozen_result_sha256": _sha(args.frozen_result),
            "output_sha256": _sha(args.output),
        },
    }
    args.manifest_output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"validation_rows": len(output_rows), "rule_count": len(rules), "validation_labels_opened": False}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-labels", type=Path, required=True)
    parser.add_argument("--development-atlas", type=Path, required=True)
    parser.add_argument("--canonical-input", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--frozen-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
