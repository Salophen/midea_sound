"""R14 oracle decomposition: how much headroom is left in gate vs router vs candidates?

Pure analysis over the frozen r14_fiveway_router champion: reads its per-row
validation predictions (accepted flag + routed action), recomputes the current
metrics against the frozen validation_raw_metrics (fail-closed), and evaluates
four counterfactual ceilings on identical validation rows:

* ``current``       — champion as frozen;
* ``gate_oracle``   — same router, but the gate accepts every positive and
  rejects every negative (answers: what is the gate still worth?);
* ``router_oracle`` — same gate accept set, but every accepted positive is
  re-routed to its five-way oracle-best transcript (answers: what is the
  router still worth?);
* ``joint_oracle``  — perfect gate plus oracle routing, i.e. the candidate-set
  ceiling of the current five candidates (answers: must we improve the
  candidates themselves?).

CER is micro (sum edit errors / sum reference chars over positives), identical
to the selection frontier; rejected positives contribute their full reference
length. Labels are read from the validation label file and never published.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) in ("",) or str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.metrics import cer_stats
from xh202615.r10_selector import CandidateRow
from xh202615.r12_candidate_router import ROUTER_ACTIONS


def _load_predictions(path: Path) -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        sample_id = str(record["id"])
        if sample_id in records:
            raise ValueError(f"duplicate prediction id {sample_id}")
        records[sample_id] = record
    return records


def _errors(label: str, text: str) -> tuple[int, int]:
    stat = cer_stats(label, text)
    return stat.substitutions + stat.insertions + stat.deletions, stat.ref_chars


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="per-row champion predictions (id/accepted/router_action jsonl)")
    parser.add_argument(
        "--selection-artifact", type=Path, required=True,
        help="champion selection artifact; current metrics are cross-checked against it",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)

    rows: list[CandidateRow] = []
    seen: set[str] = set()
    import json as _json

    for line in args.canonical_input_jsonl.read_text(encoding="utf-8-sig").splitlines():
        if not line:
            continue
        record = _json.loads(line)
        sample_id = str(record["id"])
        if record["split"] != "validation":
            continue
        if sample_id in seen:
            raise ValueError(f"duplicate validation id {sample_id}")
        seen.add(sample_id)
        rows.append(
            CandidateRow(
                id=sample_id, split="validation", label=None,
                r3_text=record["r3_text"], primary_text=record["primary_text"],
                energy_text=record["energy_text"], tse_text=record["tse_text"],
                sensevoice_text=record.get("sensevoice_text", ""),
                audio_features=dict(record["audio_features"]),
                original_command_audio=None,
                source_digest=str(record["source_digest"]), dedup_sources={},
            )
        )
    labels_raw = _json.loads(args.validation_labels.read_text(encoding="utf-8-sig"))
    if set(labels_raw) != seen:
        raise ValueError("validation labels must exactly cover canonical validation rows")
    predictions = _load_predictions(args.predictions)
    if set(predictions) != seen:
        raise ValueError("champion predictions must exactly cover canonical validation rows")
    routed = {row.id: str(predictions[row.id]["router_action"]) for row in rows}

    # Per-positive reference chars and per-action edit errors on identical rows.
    refs: dict[str, int] = {}
    routed_errors: dict[str, int] = {}
    best_errors: dict[str, int] = {}
    positive_count = 0
    negative_count = 0
    for row in rows:
        label = labels_raw[row.id]
        if label is None:
            negative_count += 1
            routed_errors[row.id] = 0
            best_errors[row.id] = 0
            continue
        positive_count += 1
        per_action: dict[str, int] = {}
        for action in ROUTER_ACTIONS:
            stat = cer_stats(label, row.texts[action])
            per_action[action] = stat.substitutions + stat.insertions + stat.deletions
            refs[row.id] = stat.ref_chars
        routed_errors[row.id] = per_action[routed[row.id]]
        best_errors[row.id] = min(per_action.values())

    total_ref = sum(refs.values())
    total_neg = negative_count
    accepted = {row.id: bool(predictions[row.id]["accepted"]) for row in rows}

    def metrics(rows_errors: dict[str, int], rows_accepted: dict[str, bool]) -> dict[str, float]:
        err_total = 0
        ref_total = 0
        correct_reject = 0
        for row in rows:
            label = labels_raw[row.id]
            if label is None:
                if not rows_accepted[row.id]:
                    correct_reject += 1
                continue
            ref_total += refs[row.id]
            err_total += rows_errors[row.id] if rows_accepted[row.id] else refs[row.id]
        cer = err_total / ref_total if ref_total else 0.0
        rr = correct_reject / total_neg if total_neg else 0.0
        return {"cer": cer, "rr": rr, "overall": ((1.0 - cer) + rr) / 2.0}

    perfect_gate = {row.id: (labels_raw[row.id] is not None) for row in rows}
    frozen_gate = dict(accepted)

    scenarios = {
        "current": metrics(routed_errors, frozen_gate),
        "gate_oracle": metrics(routed_errors, perfect_gate),
        "router_oracle": metrics(best_errors, frozen_gate),
        "joint_oracle": metrics(best_errors, perfect_gate),
    }

    selection = _json.loads(args.selection_artifact.read_text(encoding="utf-8-sig"))["selection"]
    frozen_raw = selection["validation_raw_metrics"]
    for key in ("cer", "rr", "overall"):
        if abs(scenarios["current"][key] - float(frozen_raw[key])) > 1e-9:
            raise ValueError(
                f"recomputed current {key} {scenarios['current'][key]!r} disagrees with "
                f"the frozen validation_raw_metrics {frozen_raw[key]!r}"
            )

    baseline_overall = scenarios["current"]["overall"]
    table = []
    for name, values in scenarios.items():
        table.append({
            "scenario": name,
            **{key: float(value) for key, value in values.items()},
            "overall_gain_vs_current": float(values["overall"] - baseline_overall),
        })

    accepted_positive_count = sum(1 for row in rows if labels_raw[row.id] is not None and accepted[row.id])
    payload = {
        "artifact_kind": "r14_oracle_decomposition",
        "schema_version": "v1",
        "champion_predictions": str(args.predictions),
        "positive_count": positive_count,
        "negative_count": total_neg,
        "accepted_positive_count": accepted_positive_count,
        "false_reject_count": positive_count - accepted_positive_count,
        "scenarios": table,
        "reading": {
            "gate_oracle": "same frozen router, perfect gate — the remaining gate headroom",
            "router_oracle": "same frozen gate, oracle routing on accepted positives — the remaining router headroom",
            "joint_oracle": "perfect gate + oracle routing — the five-way candidate-set ceiling",
        },
    }
    output_root = args.output_root
    if output_root.exists():
        raise FileExistsError(f"oracle decomposition output already exists: {output_root}")
    output_root.mkdir(parents=True)
    (output_root / "oracle_decomposition.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# R14 Oracle Decomposition (validation, r14_fiveway_router champion)",
        "",
        f"- positives {positive_count} / negatives {total_neg} / accepted positives {accepted_positive_count} (FR {positive_count - accepted_positive_count})",
        "",
        "| 情形 | CER | RR | Overall | 相对 champion 潜在增益 |",
        "|---|---:|---:|---:|---:|",
    ]
    names = {
        "current": "current",
        "gate_oracle": "gate oracle(保持 router,门控完美)",
        "router_oracle": "router oracle(保持 gate,接受集内最优选路)",
        "joint_oracle": "joint oracle(完美 gate + 五路 oracle = 候选集天花板)",
    }
    for item in table:
        lines.append(
            f"| {names[item['scenario']]} | {item['cer']:.4f} | {item['rr']:.4f} | "
            f"{item['overall']:.4f} | {item['overall_gain_vs_current']:+.4f} |"
        )
    lines += [
        "",
        "- gate oracle 回答:gate 还值多少分;router oracle 回答:router 还值多少分;",
        "- joint oracle 若仍低于目标(0.80/0.83),说明剩余瓶颈在候选本身(ASR/TSE/域适配),而非决策侧。",
        "",
        "数据:`oracle_decomposition.json`(current 指标已与冻结 validation_raw_metrics 逐位核对)。",
    ]
    (output_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(table, ensure_ascii=False, sort_keys=True)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
