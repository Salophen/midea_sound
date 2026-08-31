"""Measure incremental oracle capacity of Nano decoding views after hot50."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r61_firered_ctc_probe import BASE_SOURCES
from scripts.r72_funasr_nano_probe import _read_jsonl, _selection_ids
from xh202615.metrics import cer_stats


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, str]:
    return {str(row["id"]): str(row.get("text", "")) for row in _read_jsonl(path)}


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve()
    paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths):
        raise ValueError("all R81 paths must remain inside the current project")
    if args.output.exists():
        raise FileExistsError("R81 never overwrites artifacts")

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    ids = set(_selection_ids(selection))
    hard_ids = {str(value) for value in selection.get("hard_ids", selection["ids"])}
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    canonical = {str(row["id"]): row for row in _read_jsonl(args.canonical_input)}
    fixed_views = {
        name: _load(path)
        for name, path in (
            ("qwen_hot", args.qwen_hot),
            ("qwen_nohot", args.qwen_nohot),
            ("qwen_cap25", args.qwen_cap25),
            ("firered", args.firered),
            ("whisper_corrected", args.whisper_corrected),
            ("nano_hot50", args.nano_hot50),
        )
    }
    probes = {"nano_cap25": _load(args.nano_cap25)}
    if args.nano_nohot is not None:
        probes["nano_nohot"] = _load(args.nano_nohot)
    if not hard_ids <= ids:
        raise ValueError("hard IDs are not a subset of selected IDs")
    if any(set(values) != ids for values in probes.values()):
        raise ValueError("each probe must exactly cover the selected IDs")

    reports = {}
    for probe_name, probe in probes.items():
        old_total = new_total = improved = equal = worse = 0
        details = []
        for sample_id in sorted(hard_ids, key=lambda value: (len(value), value)):
            ref = str(labels[sample_id])
            texts = [str(canonical[sample_id][f"{source}_text"]) for source in BASE_SOURCES]
            texts.extend(view[sample_id] for view in fixed_views.values())
            old = min(cer_stats(ref, text).errors for text in texts)
            candidate = cer_stats(ref, probe[sample_id]).errors
            expanded = min(old, candidate)
            old_total += old
            new_total += expanded
            improved += candidate < old
            equal += candidate == old
            worse += candidate > old
            if candidate < old:
                details.append({"id": sample_id, "previous_oracle_errors": old, "probe_errors": candidate, "gain": old - candidate})
        reports[probe_name] = {
            "incremental_oracle_gain_chars": old_total - new_total,
            "improved_rows": improved,
            "equal_rows": equal,
            "worse_rows": worse,
            "previous_oracle_errors": old_total,
            "expanded_oracle_errors": new_total,
            "improvements": details,
        }

    payload = {
        "artifact_kind": "r81_funasr_view_incremental_probe",
        "schema_version": "v1",
        "decision": {
            name: "PROCEED_TO_FULL" if report["incremental_oracle_gain_chars"] >= 4 and report["improved_rows"] >= 3 else "REJECT"
            for name, report in reports.items()
        },
        "hard_rows": len(hard_ids),
        "reports": reports,
        "provenance": {name: _sha(path) for name, path in (
            ("selection", args.selection), ("labels", args.labels),
            ("nano_hot50", args.nano_hot50), ("nano_cap25", args.nano_cap25),
        )},
    }
    if args.nano_nohot is not None:
        payload["provenance"]["nano_nohot"] = _sha(args.nano_nohot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"decision": payload["decision"], "reports": {
        name: {key: report[key] for key in ("incremental_oracle_gain_chars", "improved_rows", "equal_rows", "worse_rows")}
        for name, report in reports.items()
    }}, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--canonical-input", type=Path, required=True)
    parser.add_argument("--qwen-hot", type=Path, required=True)
    parser.add_argument("--qwen-nohot", type=Path, required=True)
    parser.add_argument("--qwen-cap25", type=Path, required=True)
    parser.add_argument("--firered", type=Path, required=True)
    parser.add_argument("--whisper-corrected", type=Path, required=True)
    parser.add_argument("--nano-hot50", type=Path, required=True)
    parser.add_argument("--nano-nohot", type=Path)
    parser.add_argument("--nano-cap25", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
