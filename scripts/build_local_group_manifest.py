"""Build a local Dataset-A group manifest when the frozen wake-component map is absent.

The published protocol consumes a frozen ``wake_component`` map produced on the
original data-owner machine (shared wake-recording components). When that file
is unavailable, this script derives a *deterministic* substitute from the raw
Dataset-A JSONL alone:

- positive rows are grouped by their normalized recognition text, so identical
  command sentences always land in the same split and cannot be memorized
  across train/validation/internal_test;
- negative rows become singleton groups keyed by sample id (they carry no
  text to memorize);
- each emitted row carries the raw label so ``r12_dataa_prepare_private_maps``
  can cross-check labels against the JSONL.

The resulting manifest replaces, not reproduces, the original grouping: any
comparison against numbers generated under the original wake-component map
must state that the split basis differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.data import FIELD_ALIASES


def _first_present(row: dict[str, object], canonical: str) -> object | None:
    for key in FIELD_ALIASES[canonical]:
        if key in row:
            return row[key]
    return None


def build_group_manifest_rows(dataset_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for split in ("pos", "neg"):
        path = dataset_root / f"{split}.jsonl"
        for number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            parsed = json.loads(line)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("id"), (str, int)):
                raise ValueError(f"{path}:{number} has invalid id")
            sample_id = str(parsed["id"])
            if sample_id in seen_ids:
                raise ValueError(f"{path}:{number} repeats id {sample_id!r}")
            seen_ids.add(sample_id)
            label = _first_present(parsed, "label")
            if split == "pos":
                if not isinstance(label, str) or not label.strip():
                    raise ValueError(f"{path}:{number} positive row lacks label text")
                component = "pos_text:" + "".join(label.split())
            else:
                if label is not None:
                    raise ValueError(f"{path}:{number} negative row carries a label")
                component = f"neg_singleton:{sample_id}"
            rows.append({"id": sample_id, "wake_component": component, "label": label})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasetA")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = build_group_manifest_rows(args.dataset_root)
    payload = {"rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    positives = sum(1 for row in rows if row["label"] is not None)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "positives": positives,
                "unique_components": len({row["wake_component"] for row in rows}),
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
