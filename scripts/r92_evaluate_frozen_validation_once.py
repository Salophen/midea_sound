"""Consume the single frozen-validation evaluation budget exactly once."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xh202615.metrics import cer_stats


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def write_new(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--prelabel-audit", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    for value in vars(args).values():
        if not value.resolve().is_relative_to(root):
            raise ValueError("evaluation paths must remain inside the project")
    if args.claim.exists() or args.result.exists():
        raise FileExistsError("the one-shot validation evaluation was already claimed")

    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    authorization = json.loads(args.authorization.read_text(encoding="utf-8"))
    audit = json.loads(args.prelabel_audit.read_text(encoding="utf-8"))
    predictions = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    prediction_hash = sha(args.predictions)
    if authorization.get("authorization_phrase") != "授权运行冻结 validation":
        raise ValueError("explicit authorization phrase is absent")
    if audit.get("status") != "PASS" or audit.get("predictions_sha256") != prediction_hash:
        raise ValueError("prelabel audit is not a PASS for these predictions")
    if len(predictions) != 276 or len({str(row["id"]) for row in predictions}) != 276:
        raise ValueError("frozen predictions do not contain 276 unique rows")

    claim = {
        "artifact_kind": "r92_frozen_validation_evaluation_claim",
        "schema_version": "v1",
        "status": "CLAIMED_BEFORE_LABEL_OPEN",
        "authorization_phrase": authorization["authorization_phrase"],
        "predictions_sha256": prediction_hash,
        "prelabel_audit_sha256": sha(args.prelabel_audit),
        "validation_evaluations_claimed": 1,
        "maximum_validation_evaluations": 1,
        "no_retry": True,
        "unix_time": time.time(),
    }
    write_new(args.claim, claim)

    # The sole validation-label file read occurs here, after prediction freeze and claim.
    label_bytes = args.labels.read_bytes()
    label_hash = sha_bytes(label_bytes)
    expected_hash = freeze["validation_reference"]["labels_sha256_from_prior_opaque_freeze"]
    if label_hash != expected_hash:
        raise ValueError("frozen validation label digest mismatch; evaluation remains consumed")
    labels = json.loads(label_bytes.decode("utf-8-sig"))
    ids = {str(row["id"]) for row in predictions}
    if set(labels) != ids:
        raise ValueError("validation labels do not exactly cover frozen predictions; evaluation remains consumed")

    errors = 0
    ref_chars = 0
    negatives = 0
    false_accepts = 0
    positive_rows = 0
    accepted_rows = 0
    for row in predictions:
        sample_id = str(row["id"])
        accepted = bool(row["accepted"])
        accepted_rows += int(accepted)
        label = labels[sample_id]
        if label is None:
            negatives += 1
            false_accepts += int(accepted)
            continue
        positive_rows += 1
        hypothesis = str(row["recognition_text"]) if accepted else ""
        stat = cer_stats(str(label), hypothesis)
        errors += stat.errors
        ref_chars += stat.ref_chars
    cer = errors / ref_chars
    rr = 1.0 - false_accepts / negatives
    overall = ((1.0 - cer) + rr) / 2.0
    metrics = {
        "overall": float(overall),
        "cer": float(cer),
        "rr": float(rr),
        "errors": int(errors),
        "ref_chars": int(ref_chars),
        "false_accepts": int(false_accepts),
        "negative_rows": int(negatives),
        "positive_rows": int(positive_rows),
        "accepted_rows": int(accepted_rows),
    }
    result = {
        "artifact_kind": "r92_r89_frozen_validation_one_shot_result",
        "schema_version": "v1",
        "status": "EVALUATED_FINAL_NO_RETRY",
        "decision": "TARGET_0_84_REACHED" if overall >= 0.84 and rr >= 0.94 else "TARGET_NOT_REACHED",
        "target": {"overall": 0.84, "rr_floor": 0.94},
        "metrics": metrics,
        "validation_labels_sha256": label_hash,
        "predictions_sha256": prediction_hash,
        "claim_sha256": sha(args.claim),
        "validation_labels_opened": True,
        "validation_evaluations_used": 1,
        "post_evaluation_tuning_forbidden": True,
    }
    write_new(args.result, result)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
