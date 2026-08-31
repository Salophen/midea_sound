"""Verify the frozen R92 prediction artifact before any label evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--attestation", type=Path, required=True)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    for value in vars(args).values():
        if not value.resolve().is_relative_to(root):
            raise ValueError("audit paths must remain inside the project")
    if args.output.exists():
        raise FileExistsError(args.output)

    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    authorization = json.loads(args.authorization.read_text(encoding="utf-8"))
    attestation = json.loads(args.attestation.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    immutable = []
    for item in freeze["immutable_artifacts"]:
        path = Path(str(item["path"]))
        actual = sha(path)
        immutable.append({"path": str(path), "expected_sha256": item["sha256"], "actual_sha256": actual, "ok": actual == item["sha256"]})

    ids = [str(row["id"]) for row in rows]
    prediction_hash = sha(args.predictions)
    predictor_text = args.predictor.read_text(encoding="utf-8")
    checks = {
        "authorization_phrase_exact": authorization.get("authorization_phrase") == "授权运行冻结 validation",
        "authorization_evaluations_unused": authorization.get("validation_evaluations_used") == 0,
        "authorization_labels_unopened": authorization.get("validation_labels_opened") is False,
        "freeze_status_locked": freeze.get("status") == "LOCKED_PENDING_EXPLICIT_AUTHORIZATION",
        "all_immutable_artifacts_match": all(item["ok"] for item in immutable),
        "prediction_rows_276": len(rows) == 276,
        "prediction_ids_unique": len(set(ids)) == 276,
        "prediction_hash_matches_attestation": prediction_hash == attestation.get("predictions_sha256"),
        "attestation_labels_unopened": attestation.get("validation_labels_opened") is False,
        "attestation_evaluations_unused": attestation.get("validation_evaluations_used") == 0,
        "predictor_has_no_validation_label_path": "validation_labels.json" not in predictor_text,
        "rejected_rows_have_empty_text": all(bool(row["accepted"]) or not str(row["recognition_text"]) for row in rows),
    }
    warnings = {
        "accepted_rows_with_empty_text": sum(
            bool(row["accepted"]) and not bool(str(row["recognition_text"]))
            for row in rows
        ),
    }
    payload = {
        "artifact_kind": "r92_r89_prelabel_audit",
        "schema_version": "v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "warnings": warnings,
        "predictions_sha256": prediction_hash,
        "predictor_sha256": sha(args.predictor),
        "immutable_artifacts": immutable,
        "validation_labels_opened": False,
        "validation_evaluations_used": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": payload["status"], "checks": checks, "predictions_sha256": prediction_hash}, ensure_ascii=False))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
