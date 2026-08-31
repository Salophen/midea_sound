"""R15 candidate-quality probes: how much headroom is left inside the candidates?

Zero-decode analysis on validation positives over the frozen five-way canonical
candidates.  Three questions decide whether the next candidate-quality move is
a new ASR route, a fusion route, or neither:

1. ``combination_curve`` — oracle-best CER when the router may pick from the k
   best complementary routes (exhaustive over route subsets).  A flat margin
   beyond the current five means more of the same ASR buys nothing.
2. ``all_routes_wrong`` — positives where every route is at least 50% wrong,
   with reference lengths.  This bounds the value of ANY added ASR route: no
   sixth model can rescue a row all five already transcribe wrongly.
3. ``rover_fusion`` — reference-free character-level ROVER-style voting over
   the existing five texts (primary as the alignment spine, all routes one
   vote, spine wins ties).  If the fused text beats the best single route and
   lifts ``six_way_oracle_cer``, a sixth "free" route exists without any new
   model.

Labels are read from the validation label file for analysis only and are never
written into the published outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.metrics import cer_stats
from xh202615.r10_selector import CandidateRow
from xh202615.r12_candidate_router import ROUTER_ACTIONS


ALL_WRONG_THRESHOLD = 0.5


def _edit_align(
    spine: str, other: str
) -> tuple[list[list[tuple[int | None, int | None]]], list[tuple[int | None, int | None]]]:
    """Align ``other`` onto ``spine`` by edit distance.

    Returns per-spine-slot votes ``(spine_index | None, other_char | None)``
    plus the tail insertions after the last spine character.  Substitutions and
    deletions vote on their spine slot; insertions accumulate as trailing
    votes.
    """

    n, m = len(spine), len(other)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if spine[i - 1] == other[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    votes: list[list[tuple[int | None, int | None]]] = [[] for _ in range(n)]
    trailing: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if spine[i - 1] == other[j - 1] else 1):
            votes[i - 1].append((i - 1, other[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            votes[i - 1].append((i - 1, None))
            i -= 1
        else:
            trailing.append((None, other[j - 1]))
            j -= 1
    trailing.reverse()
    return [list(reversed(slot)) for slot in votes], trailing


def _majority_char(votes: list[str], spine_char: str) -> str:
    """Spine wins ties; a challenger must hold a strict majority to win."""

    top_char, top_count = Counter(votes).most_common(1)[0]
    if top_char == spine_char or top_count <= len(votes) / 2:
        return spine_char
    return top_char


def _rover_fuse(texts_by_action: dict[str, str], spine_action: str = "primary") -> str:
    """One-vote ROVER over candidate texts; no reference is consulted."""

    spine = texts_by_action[spine_action]
    if not spine:
        nonempty = [text for text in texts_by_action.values() if text]
        return max(nonempty, key=len) if nonempty else ""
    slot_votes: list[list[str]] = [[char] for char in spine]
    insert_after: list[list[str]] = [[] for _ in range(len(spine) + 1)]
    for action in ROUTER_ACTIONS:
        if action == spine_action:
            continue
        other = texts_by_action[action]
        if not other:
            continue
        votes, trailing = _edit_align(spine, other)
        for position, slot in enumerate(votes):
            for _, other_char in slot:
                if other_char is not None:
                    slot_votes[position].append(other_char)
        for _, other_char in trailing:
            insert_after[-1].append(other_char)

    fused: list[str] = []

    def flush_inserts(position: int) -> None:
        candidates = insert_after[position]
        nonempty = [char for char in candidates if char]
        if len(nonempty) > len(candidates) - len(nonempty):
            fused.append(Counter(nonempty).most_common(1)[0][0])

    for position in range(len(spine)):
        flush_inserts(position)
        fused.append(_majority_char(slot_votes[position], spine[position]))
    flush_inserts(len(spine))
    return "".join(fused)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input-jsonl", type=Path, required=True)
    parser.add_argument("--validation-labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)

    labels_raw = json.loads(args.validation_labels.read_text(encoding="utf-8-sig"))
    positives: list[tuple[str, str, CandidateRow]] = []
    for line in args.canonical_input_jsonl.read_text(encoding="utf-8-sig").splitlines():
        if not line:
            continue
        record = json.loads(line)
        if record["split"] != "validation":
            continue
        sample_id = str(record["id"])
        label = labels_raw[sample_id]
        if label is None:
            continue
        row = CandidateRow(
            id=sample_id, split="validation", label=None,
            r3_text=record["r3_text"], primary_text=record["primary_text"],
            energy_text=record["energy_text"], tse_text=record["tse_text"],
            sensevoice_text=record.get("sensevoice_text", ""),
            audio_features=dict(record["audio_features"]),
            original_command_audio=None,
            source_digest=str(record["source_digest"]), dedup_sources={},
        )
        positives.append((sample_id, str(label), row))

    # Exact integer edit errors and reference lengths per route.
    errors: dict[str, dict[str, int]] = {}
    refs: dict[str, int] = {}
    for sample_id, label, row in positives:
        per_action = {}
        for action in ROUTER_ACTIONS:
            stat = cer_stats(label, row.texts[action])
            per_action[action] = stat.substitutions + stat.insertions + stat.deletions
            refs[sample_id] = stat.ref_chars
        errors[sample_id] = per_action

    total_ref = sum(refs.values())

    def subset_oracle_cer(actions: Sequence[str]) -> float:
        total_errors = sum(min(errors[sample_id][action] for action in actions) for sample_id, _, _ in positives)
        return total_errors / total_ref if total_ref else 0.0

    single = {action: subset_oracle_cer([action]) for action in ROUTER_ACTIONS}
    combination_curve = []
    for size in range(1, len(ROUTER_ACTIONS) + 1):
        entries = sorted(
            (subset_oracle_cer(combo), combo) for combo in combinations(ROUTER_ACTIONS, size)
        )
        best_cer, best_combo = entries[0]
        combination_curve.append({
            "size": size,
            "best_oracle_cer": float(best_cer),
            "best_combo": list(best_combo),
        })

    all_wrong = []
    for sample_id, label, row in positives:
        best_errors = min(errors[sample_id].values())
        if refs[sample_id] and best_errors / refs[sample_id] >= ALL_WRONG_THRESHOLD:
            all_wrong.append({
                "id": sample_id,
                "ref_chars": refs[sample_id],
                "best_cer": float(best_errors / refs[sample_id]),
            })
    all_wrong_ref_total = sum(item["ref_chars"] for item in all_wrong)

    rover_by_id: dict[str, str] = {}
    rover_better = rover_equal = rover_worse = 0
    for sample_id, label, row in positives:
        fused = _rover_fuse(row.texts, spine_action="primary")
        rover_by_id[sample_id] = fused
        fused_errors = cer_stats(label, fused).errors
        best_single = min(errors[sample_id].values())
        if fused_errors < best_single:
            rover_better += 1
        elif fused_errors == best_single:
            rover_equal += 1
        else:
            rover_worse += 1
    rover_errors_total = sum(
        cer_stats(label, rover_by_id[sample_id]).errors for sample_id, label, _ in positives
    )
    rover_cer = rover_errors_total / total_ref if total_ref else 0.0
    six_way_errors = sum(
        min(min(errors[sample_id].values()), cer_stats(label, rover_by_id[sample_id]).errors)
        for sample_id, label, _ in positives
    )
    six_way_oracle_cer = six_way_errors / total_ref if total_ref else 0.0

    payload = {
        "artifact_kind": "r15_candidate_quality_probe",
        "schema_version": "v1",
        "positive_count": len(positives),
        "total_ref_chars": total_ref,
        "single_route_oracle_cer": {action: float(value) for action, value in single.items()},
        "combination_curve": combination_curve,
        "all_routes_wrong": {
            "threshold": ALL_WRONG_THRESHOLD,
            "row_count": len(all_wrong),
            "ref_char_share": float(all_wrong_ref_total / total_ref) if total_ref else 0.0,
            "rows": all_wrong,
        },
        "rover_fusion": {
            "spine": "primary",
            "cer": float(rover_cer),
            "rows_better_than_best_single": rover_better,
            "rows_equal": rover_equal,
            "rows_worse": rover_worse,
            "six_way_oracle_cer": float(six_way_oracle_cer),
        },
        "note": (
            "single_route_oracle_cer = micro-CER if the router always picked that route; "
            "combination_curve = exhaustive-subset oracle; six_way_oracle_cer adds the "
            "reference-free ROVER text as a sixth candidate"
        ),
    }
    output_root = args.output_root
    if output_root.exists():
        raise FileExistsError(f"probe output already exists: {output_root}")
    output_root.mkdir(parents=True)
    (output_root / "probe.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: payload[k] for k in ("combination_curve", "all_routes_wrong", "rover_fusion")}, ensure_ascii=False)[:900])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
