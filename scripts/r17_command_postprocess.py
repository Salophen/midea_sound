"""OOF-select and validate a conservative command-text postprocessor.

The phrase inventory predates R17 and is label-free at inference.  Train OOF
labels select only one fixed similarity configuration.  Validation labels are
opened by ``validate`` after that configuration and every output text are
frozen; RR is invariant because accept/reject decisions never change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import _common, _load_labels, expand_train_labels
from scripts.r11_pvad_oracle_oof import load_canonical_rows
from xh202615.command_corrector import correct_command_text
from xh202615.metrics import cer_stats


SEED = 20260812
BOOTSTRAP_COUNT = 2000
CONFIGS = tuple(
    {"enabled": True, "min_similarity": value, "max_phrase_changes": 1}
    for value in (0.80, 0.84, 0.88, 0.92, 0.95)
)
_OOF_KIND = "r17_command_postprocess_oof"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _predictions(path: Path) -> list[dict[str, object]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("base predictions contain duplicate IDs")
    return rows


def _bootstrap_p05(gain_by_group: dict[str, int]) -> float:
    names = sorted(gain_by_group)
    rng = np.random.default_rng(SEED)
    draws = np.asarray(
        [
            sum(gain_by_group[str(group)] for group in rng.choice(names, size=len(names), replace=True))
            for _ in range(BOOTSTRAP_COUNT)
        ],
        dtype=np.float64,
    )
    return float(np.quantile(draws, 0.05))


def run_oof(args) -> int:
    rows, lineage, split, roles, groups, *_ = _common(args)
    by_id = {row.id: row for row in rows}
    parents = [sid for sid, role in split.roles_by_id.items() if role == "train"]
    labels = expand_train_labels(
        _load_labels(args.train_labels, parents, "train"),
        {sid: (item.parent_id, item.augmentation_id, item.role) for sid, item in lineage.items()},
    )
    predictions = _predictions(args.base_predictions)
    if {str(item["id"]) for item in predictions} != set(labels):
        raise ValueError("R17 OOF predictions must exactly cover train rows")
    candidates = []
    for config in CONFIGS:
        changed = helpful = harmful = ties = net = 0
        gain_by_group = {groups[str(item["id"])]: 0 for item in predictions}
        for item in predictions:
            sample_id = str(item["id"])
            if not bool(item["accepted"]) or labels[sample_id] is None:
                continue
            row = by_id[sample_id]
            before = row.texts[str(item["router_action"])]
            after = correct_command_text(before, config).text
            if after == before:
                continue
            gain = cer_stats(str(labels[sample_id]), before).errors - cer_stats(
                str(labels[sample_id]), after
            ).errors
            changed += 1
            helpful += int(gain > 0)
            harmful += int(gain < 0)
            ties += int(gain == 0)
            net += gain
            gain_by_group[groups[sample_id]] += gain
        candidates.append(
            {
                "config": config,
                "changed": changed,
                "helpful": helpful,
                "harmful": harmful,
                "ties": ties,
                "net_character_gain": net,
                "group_bootstrap_net_gain_p05": _bootstrap_p05(gain_by_group),
            }
        )
    selected = max(
        candidates,
        key=lambda item: (
            int(item["net_character_gain"]),
            float(item["group_bootstrap_net_gain_p05"]),
            -int(item["changed"]),
            float(item["config"]["min_similarity"]),
        ),
    )
    proceed = (
        int(selected["net_character_gain"]) > 0
        and float(selected["group_bootstrap_net_gain_p05"]) >= 0.0
        and int(selected["helpful"]) > int(selected["harmful"])
    )
    payload = {
        "artifact_kind": _OOF_KIND,
        "schema_version": "v1",
        "decision": "PROCEED_TO_VALIDATION" if proceed else "REJECT",
        "candidates": candidates,
        "selected": selected,
        "provenance": {
            "canonical_sha256": _sha(args.canonical_input_jsonl),
            "lineage_sha256": _sha(args.lineage),
            "split_sha256": _sha(args.split_manifest),
            "train_labels_sha256": _sha(args.train_labels),
            "base_predictions_sha256": _sha(args.base_predictions),
        },
    }
    _write_new(args.output, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"decision": payload["decision"], "selected": selected}, ensure_ascii=False))
    return 0


def _metrics(rows, labels, predictions) -> dict[str, float]:
    errors = refs = negatives = rejected = 0
    for item in predictions:
        sample_id = str(item["id"])
        label = labels[sample_id]
        if label is None:
            negatives += 1
            rejected += int(not bool(item["accepted"]))
            continue
        stat = cer_stats(str(label), str(item["recognition_text"]) if bool(item["accepted"]) else "")
        errors += stat.errors
        refs += stat.ref_chars
    cer = errors / refs
    rr = rejected / negatives
    return {"cer": cer, "rr": rr, "overall": ((1.0 - cer) + rr) / 2.0, "errors": errors, "ref_chars": refs}


def run_validate(args) -> int:
    oof = json.loads(args.oof_input.read_text(encoding="utf-8"))
    if oof.get("artifact_kind") != _OOF_KIND or oof.get("decision") != "PROCEED_TO_VALIDATION":
        raise ValueError("R17 OOF did not authorize validation")
    for key, path in (
        ("canonical_sha256", args.canonical_input_jsonl),
        ("lineage_sha256", args.lineage),
        ("split_sha256", args.split_manifest),
    ):
        if oof.get("provenance", {}).get(key) != _sha(path):
            raise ValueError(f"R17 OOF provenance mismatch for {key}")
    config = dict(oof["selected"]["config"])
    rows = {row.id: row for row in load_canonical_rows(args.canonical_input_jsonl)}
    base = _predictions(args.base_predictions)
    final = []
    for item in base:
        updated = dict(item)
        if bool(item["accepted"]):
            updated["recognition_text"] = correct_command_text(
                str(item["recognition_text"]), config
            ).text
        final.append(updated)
    # All output texts and decisions are frozen before labels are opened.
    labels = json.loads(args.validation_labels.read_text(encoding="utf-8-sig"))
    if {str(item["id"]) for item in base} != set(labels):
        raise ValueError("R17 validation predictions do not exactly cover labels")
    baseline = _metrics(rows, labels, base)
    metrics = _metrics(rows, labels, final)
    changed = sum(
        left["recognition_text"] != right["recognition_text"]
        for left, right in zip(base, final)
    )
    payload = {
        "artifact_kind": "r17_command_postprocess_validation",
        "schema_version": "v1",
        "decision": "ADOPT" if metrics["overall"] > baseline["overall"] else "REJECT",
        "config": config,
        "baseline_metrics": baseline,
        "final_metrics": metrics,
        "changed_count": changed,
        "net_character_gain": int(baseline["errors"] - metrics["errors"]),
        "provenance": {
            "oof_sha256": _sha(args.oof_input),
            "base_predictions_sha256": _sha(args.base_predictions),
            "canonical_sha256": _sha(args.canonical_input_jsonl),
        },
    }
    _write_new(args.output, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    if args.predictions_output is not None:
        _write_new(
            args.predictions_output,
            "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in final),
        )
    print(json.dumps({"decision": payload["decision"], "final_metrics": metrics, "net_character_gain": payload["net_character_gain"]}, ensure_ascii=False))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("oof", "validate"):
        item = sub.add_parser(command)
        item.add_argument("--canonical-input-jsonl", type=Path, required=True)
        item.add_argument("--lineage", type=Path, required=True)
        item.add_argument("--split-manifest", type=Path, required=True)
        item.add_argument("--cache-root", type=Path, required=True)
        item.add_argument("--base-predictions", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
    oof = sub.choices["oof"]
    oof.add_argument("--train-labels", type=Path, required=True)
    validate = sub.choices["validate"]
    validate.add_argument("--validation-labels", type=Path, required=True)
    validate.add_argument("--oof-input", type=Path, required=True)
    validate.add_argument("--predictions-output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_oof(args) if args.command == "oof" else run_validate(args)


if __name__ == "__main__":
    raise SystemExit(main())
