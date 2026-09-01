#!/usr/bin/env python3
"""Build a balanced, fold-bound training manifest from the expanded SV pool."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.experiment_freeze import sha256_file
from xh202615.sv_grouped_development import balanced_training_weights


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    config = json.loads(
        (REPO_ROOT / "configs/sv_expanded_public_dev_v1.json").read_text(encoding="utf-8")
    )
    expanded_dir = REPO_ROOT / config["output_dir"]
    expanded = json.loads((expanded_dir / "summary.json").read_text(encoding="utf-8"))
    source_path = REPO_ROOT / config["manifest_path"]
    if sha256_file(source_path) != expanded["artifacts"]["manifest"]["sha256"]:
        raise ValueError("expanded source manifest changed")
    rows = _rows(source_path)
    flattened = "\n".join(str(value).lower() for row in rows for value in row.values())
    if "alimeeting" in flattened or "dataset/dataseta" in flattened or "public_test" in flattened:
        raise ValueError("forbidden data reached balanced training manifest")
    fold_map = {key: int(value) for key, value in expanded["fold_map"].items()}
    weights = balanced_training_weights(rows)
    output_rows = []
    for row, weight in zip(rows, weights, strict=True):
        owner_fold = fold_map[row["owner_speaker_id"]]
        test_fold = fold_map[row["test_speaker_id"]]
        output_rows.append({
            **row,
            "owner_fold": owner_fold,
            "test_speaker_fold": test_fold,
            "strict_oof_evaluation_eligible": owner_fold == test_fold,
            **weight,
        })
    output_path = REPO_ROOT / "data/manifests/sv_metric_training_v1.csv"
    temporary = output_path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(output_path)

    by_dataset = defaultdict(float)
    by_label = defaultdict(float)
    by_condition = defaultdict(float)
    by_speaker = defaultdict(float)
    for row in output_rows:
        weight = float(row["sample_weight"])
        by_dataset[row["dataset"]] += weight
        by_label[row["label"]] += weight
        by_condition[f"{row['dataset']}:{row['condition']}"] += weight
        by_speaker[row["test_speaker_id"]] += weight
    report = {
        "schema_version": "sv_metric_training_manifest_v1",
        "status": "TRAINING_MANIFEST_READY_DEVELOPMENT_ONLY",
        "source_manifest": str(source_path.relative_to(REPO_ROOT)),
        "source_manifest_sha256": sha256_file(source_path),
        "training_manifest": str(output_path.relative_to(REPO_ROOT)),
        "training_manifest_sha256": sha256_file(output_path),
        "counts": {
            "rows": len(output_rows),
            "speakers": len(by_speaker),
            "source_groups": len({row["source_group_id"] for row in output_rows}),
            "strict_oof_rows": sum(row["strict_oof_evaluation_eligible"] for row in output_rows),
        },
        "weight_sums": {
            "total": sum(float(row["sample_weight"]) for row in output_rows),
            "by_dataset": dict(sorted(by_dataset.items())),
            "by_label": dict(sorted(by_label.items())),
            "by_condition": dict(sorted(by_condition.items())),
        },
        "speaker_weight_range": [min(by_speaker.values()), max(by_speaker.values())],
        "weight_contract": (
            "equal dataset mass; equal speaker mass within dataset; equal source-group mass "
            "within speaker; 50/50 target-nontarget mass; correlated views split mass"
        ),
        "source_provenance": {
            "expanded_config_sha256": sha256_file(
                REPO_ROOT / "configs/sv_expanded_public_dev_v1.json"
            ),
            "expanded_summary_sha256": sha256_file(expanded_dir / "summary.json"),
            "builder_sha256": sha256_file(Path(__file__)),
            "weight_implementation_sha256": sha256_file(
                REPO_ROOT / "xh202615/sv_grouped_development.py"
            ),
        },
        "policy": {
            "development_only": True,
            "alimeeting_used": False,
            "magicdata_public_test_used": False,
            "datasetA_used": False,
            "fresh_holdout_used": False,
            "secondary_resolver_unlock_allowed": False,
        },
    }
    report_path = REPO_ROOT / "output/sv_expanded_public_dev_v1/training_manifest_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"], "counts": report["counts"],
        "weight_sums": {"by_dataset": report["weight_sums"]["by_dataset"], "by_label": report["weight_sums"]["by_label"]},
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
