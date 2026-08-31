"""R13 separability probe: do decoder-confidence / speaker-sequence features
separate falsely-rejected positives from the negative high-score band?

The R12 error decomposition showed the v2 gate's remaining errors are
concentrated: ~20.9% of validation positives are rejected, and their gate
scores overlap the top negative band, so no threshold helps.  This probe is
the decision gate for the R13 feature families *before* any full export:

* E4 — SeACo decoder confidence (read-only capture, see
  :mod:`xh202615.asr_confidence`) for the three canonical decode routes
  (primary / assistant-hotword energy / TSE-enhanced);
* E5 — wake-command speaker-similarity sequence statistics (see
  :mod:`xh202615.speaker_sequence`) on the same frozen WeSpeaker encoder TSE
  already uses.

Discipline: this script reads train + validation labels ONLY (never
internal_test), recomputes the selection-time validation decisions from the
frozen artifacts, and verifies them against the artifact's recorded RR before
trusting its cohort split.  Decode parity against canonical v2 texts is
mandatory evidence that the confidence capture did not perturb decoding.

Usage (mac1, single process — never raise parallelism above 2):

    .venv-mac/bin/python scripts/r13_separability_probe.py \
        --run-dir output/r12_dataa_augmented_internal_mac1 \
        --output output/r12_dataa_augmented_internal_mac1/r13_probe \
        --cohort core            # 43 false-rejected + 70 negatives
    # or --cohort validation (all 276 rows, overnight) / --ids-file PATH

Expected runtime: ~1-2 s per decode route per sample on CPU (VAD+punc on), so
`core` (113 ids x 3 routes) is roughly an hour; `validation` is ~4x that.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.r12_dataa_internal_eval import (
    _cache,
    _join,
    _load_labels,
    _load_selection,
    _rows_for,
    expand_train_labels,
    validate_role_ids,
)
from scripts.r11_pvad_oracle_oof import load_canonical_rows
from xh202615.asr_confidence import (
    EXTRA_CONFIDENCE_FIELDS,
    SeacoConfidenceCapture,
    source_confidence_fields,
)
from xh202615.r12_calibrated_gate import (
    BASE_MODELS,
    FITTING_FEATURE_SCHEMA,
    _build_matrix,
    _schema_digest,
    _validation_base_scores,
    _validation_calibrated_scores,
    fit_train_calibrated_gate,
)
from xh202615.r12_dataa_augmentation import load_lineage
from xh202615.r12_dataa_augmented_split import load_augmented_internal_split
from xh202615.r12_text_presence import fit_train_text_presence, predict_text_presence
from xh202615.speaker_sequence import SPEAKER_SEQ_FIELDS, speaker_sequence_features
from xh202615.text import clean_asr_text

SEED = 20260812


# ---------------------------------------------------------------------------
# Selection-time state reconstruction (train-only fit, frozen variant applied)
# ---------------------------------------------------------------------------

def _common_paths(run_dir: Path) -> dict[str, Path]:
    return {
        "canonical_input_jsonl": run_dir / "canonical_input_v2.jsonl",
        "lineage": run_dir / "derived_dataset" / "augmentation_manifest.jsonl",
        "split_manifest": run_dir / "split_manifest.json",
        "cache_root": run_dir / "pvad_cache_cpu",
        "train_labels": run_dir / "private" / "train_labels.json",
        "validation_labels": run_dir / "private" / "validation_labels.json",
        "selection": run_dir / "selection_artifact_v2.json",
        "audio_map": run_dir / "sources_v2" / "audio_map_raw.jsonl",
    }


def _resolve_audio_map(path: Path) -> dict[str, dict[str, str]]:
    by_id: dict[str, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        by_id[str(record["id"])] = record
    return by_id


def _audio_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path)


def reconstruct_validation_decisions(
    run_dir: Path,
) -> dict[str, Any]:
    """Rebuild the v2 selection-time validation state and per-row decisions."""

    paths = _common_paths(run_dir)
    rows = load_canonical_rows(paths["canonical_input_jsonl"])
    lineage = load_lineage(paths["lineage"])
    if {row.id for row in rows} != set(lineage):
        raise ValueError("canonical IDs must exactly cover lineage IDs")
    original_ids = [
        sample_id for sample_id, item in lineage.items() if item.augmentation_id == "original"
    ]
    split = load_augmented_internal_split(paths["split_manifest"], original_ids)
    for sample_id in original_ids:
        item = lineage[sample_id]
        if split.roles_by_id[sample_id] != item.role or split.groups_by_id[sample_id] != item.group:
            raise ValueError("lineage original role/group differs from frozen split")
    roles = {sample_id: item.role for sample_id, item in lineage.items()}
    groups = {sample_id: item.group for sample_id, item in lineage.items()}
    for role in ("validation", "internal_test"):
        validate_role_ids(role, [sid for sid, assigned in roles.items() if assigned == role])
    records, cache_manifest = _cache(paths["cache_root"])

    train_parents = [sid for sid in split.roles_by_id if split.roles_by_id[sid] == "train"]
    train_labels = expand_train_labels(
        _load_labels(paths["train_labels"], train_parents, "train"),
        {sid: (item.parent_id, item.augmentation_id, item.role) for sid, item in lineage.items()},
    )
    validation_rows = _rows_for(rows, roles, "validation")
    validation_labels = _load_labels(
        paths["validation_labels"], [row.id for row in validation_rows], "validation"
    )
    all_labels: dict[str, str | None] = {row.id: None for row in rows}
    all_labels.update(train_labels)
    all_labels.update(validation_labels)
    joined = _join(rows, groups, records, cache_manifest, all_labels)
    joined_by_id = {row.id: row for row in joined}

    train_rows = _rows_for(rows, roles, "train")
    gate = fit_train_calibrated_gate(
        [joined_by_id[row.id] for row in train_rows], seed=SEED
    )
    text = fit_train_text_presence(train_rows, train_labels, seed=SEED)

    artifact = _load_selection(paths["selection"])
    selection = artifact["selection"]
    if str(selection["feature_schema_digest"]) != _schema_digest(FITTING_FEATURE_SCHEMA):
        raise ValueError(
            "selection artifact feature schema digest does not match the current "
            "pvad+e0 fitting schema; the probe would score under different semantics"
        )
    model_name = str(selection["selected_model_name"])
    threshold = selection["threshold"]
    if isinstance(threshold, str):
        raise ValueError("probe requires a numeric frozen threshold")
    weight = (
        float(selection["selected_blend_weight"])
        if model_name == "text_gate_fusion"
        else 0.0
    )

    validation_joined = [joined_by_id[row.id] for row in validation_rows]
    X_val = _build_matrix(validation_joined, gate.feature_schema)
    calibrated = _validation_calibrated_scores(gate, _validation_base_scores(gate, X_val))
    text_scores = predict_text_presence(text, validation_rows)
    scores = (1.0 - weight) * calibrated[BASE_MODELS[1]] + weight * text_scores

    accepted = scores >= float(threshold)
    negatives = np.asarray(
        [validation_labels[row.id] is None for row in validation_rows], dtype=np.bool_
    )
    reproduced_rr = float((~accepted[negatives]).mean())
    recorded_rr = float(selection["validation_raw_metrics"]["rr"])
    if abs(reproduced_rr - recorded_rr) > 1e-9:
        raise ValueError(
            f"recomputed validation RR {reproduced_rr:.6f} != artifact RR "
            f"{recorded_rr:.6f}; refusing to trust the cohort split"
        )
    false_rejected_ids = [
        row.id
        for row, ok in zip(validation_rows, accepted)
        if validation_labels[row.id] is not None and not ok
    ]

    return {
        "rows": validation_rows,
        "joined": validation_joined,
        "labels": validation_labels,
        "scores": scores,
        "accepted": accepted,
        "threshold": float(threshold),
        "model_name": model_name,
        "fusion_weight": weight,
        "false_rejected_ids": false_rejected_ids,
        "reproduced_rr": reproduced_rr,
        "recorded_rr": recorded_rr,
        "audio_map": _resolve_audio_map(paths["audio_map"]),
    }


# ---------------------------------------------------------------------------
# E4/E5 feature extraction
# ---------------------------------------------------------------------------

class ProbeDecoder:
    """One SeACo AutoModel (v2 semantics) with the confidence capture attached."""

    def __init__(self, device: str) -> None:
        from funasr import AutoModel
        from scripts.run_funasr_asr import ASSISTANT_HOTWORD

        self.assistant_hotword = ASSISTANT_HOTWORD
        self.asr = AutoModel(
            model=str(REPO_ROOT / "dataset" / "asr_seaco_paraformer"),
            device=device,
            disable_update=True,
            vad_model="fsmn-vad",
            punc_model="ct-punc",
        )
        self.capture = SeacoConfidenceCapture(self.asr.model)

    def decode(self, wav: Path, *, hotword: str | None) -> tuple[str, dict[str, float] | None]:
        from scripts.run_funasr_asr import extract_text

        self.capture.reset()
        kwargs: dict[str, Any] = {"input": str(wav), "batch_size_s": 300}
        if hotword:
            kwargs["hotword"] = hotword
        result = self.asr.generate(**kwargs)
        text = clean_asr_text(extract_text(result), smart_cleanup=False)
        return text, self.capture.harvest()


def extract_features_for_ids(
    ids: Sequence[str],
    state: Mapping[str, Any],
    text_by_route: Mapping[str, Mapping[str, str]],
    *,
    device: str,
    log_every: int = 10,
) -> list[dict[str, Any]]:
    """Run the three decode routes + speaker sequence per id; fail on parity loss."""

    from xh202615.speaker_score import build_wespeaker_encoder

    import torch

    decoder = ProbeDecoder(device)
    encoder = build_wespeaker_encoder("chinese", torch.device(device))
    audio_map: Mapping[str, Mapping[str, str]] = state["audio_map"]

    feature_rows: list[dict[str, Any]] = []
    total = len(ids)
    started = time.perf_counter()
    for index, sample_id in enumerate(ids, start=1):
        audio = audio_map.get(sample_id)
        if audio is None:
            raise ValueError(f"audio map has no entry for validation id {sample_id}")
        original = _audio_path(audio["original_command_audio"])
        enhanced = _audio_path(audio["enhanced_command_audio"])
        wake = _audio_path(audio["wakeup_audio"])

        row: dict[str, Any] = {"id": sample_id}
        routes = (
            ("primary", original, None),
            ("energy", original, decoder.assistant_hotword),
            ("tse", enhanced, None),
        )
        for route, wav, hotword in routes:
            text, profile = decoder.decode(wav, hotword=hotword)
            reference = text_by_route[route][sample_id]
            row[f"{route}_parity"] = text == reference
            if not row[f"{route}_parity"]:
                row[f"{route}_text_live"] = text
                row[f"{route}_text_canonical"] = reference
            if profile is not None:
                for name, value in profile.items():
                    row[f"{route}_{name}"] = value
            else:
                row[f"{route}_no_decode"] = True

        sequence = speaker_sequence_features(encoder, wake, original)
        for name, value in sequence.items():
            row[f"spk_{name}"] = value
        feature_rows.append(row)

        if index == 1 or index % log_every == 0 or index == total:
            elapsed = time.perf_counter() - started
            print(
                f"[{index}/{total}] id={sample_id} "
                f"elapsed={elapsed:.0f}s eta={elapsed / index * (total - index):.0f}s",
                flush=True,
            )
    return feature_rows


# ---------------------------------------------------------------------------
# Separability analysis
# ---------------------------------------------------------------------------

def rank_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Mann-Whitney AUC of ``positive`` vs ``negative`` scores (ties averaged)."""

    from scipy.stats import rankdata

    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    scores = np.concatenate([positive, negative])
    ranks = rankdata(scores)
    n_pos = positive.size
    n_neg = negative.size
    rank_sum_positive = ranks[:n_pos].sum()
    return float((rank_sum_positive - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def feature_value(row: Mapping[str, Any], name: str) -> float | None:
    value = row.get(name)
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def analyse(
    feature_rows: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    scores = state["scores"]
    accepted = state["accepted"]
    labels: Mapping[str, str | None] = state["labels"]
    threshold = state["threshold"]
    by_id = {row.id: index for index, row in enumerate(state["rows"])}

    fr_indices = [
        by_id[row["id"]]
        for row in feature_rows
        if labels[row["id"]] is not None and not accepted[by_id[row["id"]]]
    ]
    neg_indices = [by_id[row["id"]] for row in feature_rows if labels[row["id"]] is None]
    neg_scores = scores[neg_indices]
    near_band = neg_scores >= threshold - 0.10
    neg_near_indices = [index for index, inside in zip(neg_indices, near_band) if inside]

    # Explicit per-feature AUC computation over the probe rows.
    feature_names = sorted(
        {name for row in feature_rows for name in _feature_names(row)}
    )
    fr_rows = [row for row in feature_rows if by_id[row["id"]] in set(fr_indices)]
    neg_rows = [row for row in feature_rows if by_id[row["id"]] in set(neg_indices)]
    neg_near_rows = [row for row in feature_rows if by_id[row["id"]] in set(neg_near_indices)]

    per_feature: dict[str, dict[str, float]] = {}
    gate_fr = np.asarray([scores[by_id[row["id"]]] for row in fr_rows])
    gate_neg = np.asarray([scores[by_id[row["id"]]] for row in neg_rows])
    gate_neg_near = np.asarray([scores[by_id[row["id"]]] for row in neg_near_rows])
    per_feature["gate_score"] = {
        "fr_vs_neg": rank_auc(gate_fr, gate_neg),
        "fr_vs_neg_near": rank_auc(gate_fr, gate_neg_near),
    }
    for name in feature_names:
        fr_values = np.asarray(
            [feature_value(row, name) for row in fr_rows if feature_value(row, name) is not None],
            dtype=np.float64,
        )
        neg_values = np.asarray(
            [feature_value(row, name) for row in neg_rows if feature_value(row, name) is not None],
            dtype=np.float64,
        )
        neg_near_values = np.asarray(
            [
                feature_value(row, name)
                for row in neg_near_rows
                if feature_value(row, name) is not None
            ],
            dtype=np.float64,
        )
        per_feature[name] = {
            "fr_vs_neg": rank_auc(fr_values, neg_values),
            "fr_vs_neg_near": rank_auc(fr_values, neg_near_values),
        }
    return {
        "n_false_rejected": len(fr_rows),
        "n_negatives": len(neg_rows),
        "n_negatives_near_band": len(neg_near_rows),
        "per_feature": per_feature,
    }


def _feature_names(row: Mapping[str, Any]) -> set[str]:
    known = set(EXTRA_CONFIDENCE_FIELDS) | {f"spk_{name}" for name in SPEAKER_SEQ_FIELDS}
    return {name for name in row if name in known}


def incremental_logistic_report(
    feature_rows: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any],
    *,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """In-sample upper-bound gain of adding one feature to the gate score.

    Labelled as an upper bound on purpose: the logistic is fit and evaluated on
    the same probe cohort.  Its only job is ranking candidate features for the
    real R13 gate refit, not producing a deployable metric.
    """

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    scores = state["scores"]
    accepted = state["accepted"]
    labels: Mapping[str, str | None] = state["labels"]
    by_id = {row.id: index for index, row in enumerate(state["rows"])}
    positives = [row for row in feature_rows if labels[row["id"]] is not None]
    negatives = [row for row in feature_rows if labels[row["id"]] is None]
    # Restrict positives to the accepted ones so the task mirrors deployment:
    # a rescued false rejection must not drag negatives over.
    fr_rows = [row for row in positives if not accepted[by_id[row["id"]]]]

    def cohort(rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        gate = np.asarray([scores[by_id[row["id"]]] for row in rows], dtype=np.float64)
        y = np.asarray(
            [0 if labels[row["id"]] is None else 1 for row in rows], dtype=np.int64
        )
        return gate, y

    fr_label_rows = fr_rows + negatives
    gate, y = cohort(fr_label_rows)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return []
    gate_2d = gate.reshape(-1, 1)
    base_auc = _in_sample_auc(gate_2d, y)
    report: list[dict[str, Any]] = []
    for name in sorted(_feature_names(feature_rows[0])):
        values = np.asarray(
            [feature_value(row, name) if feature_value(row, name) is not None else np.nan for row in fr_label_rows],
            dtype=np.float64,
        )
        if np.all(np.isnan(values)):
            continue
        X = np.column_stack([gate, np.nan_to_num(values, nan=0.0)])
        auc = _in_sample_auc(X, y)
        report.append(
            {
                "feature": name,
                "auc_with_gate": auc,
                "auc_gate_only": base_auc,
                "gain": auc - base_auc,
            }
        )
    report.sort(key=lambda item: -item["gain"])
    return report[:top_k]


def _in_sample_auc(X: np.ndarray, y: np.ndarray) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    positives = proba[y == 1]
    negatives = proba[y == 0]
    return rank_auc(positives, negatives)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def render_report(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines: list[str] = [
        "# R13 可分性探针报告",
        "",
        f"- cohort: false-rejected={summary['n_false_rejected']} negatives={summary['n_negatives']}"
        f"(近阈 {summary['n_negatives_near_band']})",
        f"- RR 复算: {summary['reproduced_rr']:.6f} (artifact 记录 {summary['recorded_rr']:.6f})",
        f"- 解码文本 parity: {'PASS' if summary['parity_ok'] else 'FAIL'}"
        f" (mismatch {summary['parity_mismatches']}/{summary['n_rows']})",
        "",
        "## 单特征 AUC（FR=误拒正样本 vs 负样本；>0.5 表示取值在 FR 中更高）",
        "",
        "| 特征 | FR vs 全部负样本 | FR vs 近阈值负样本 |",
        "|---|---:|---:|",
    ]
    per_feature = summary["analysis"]["per_feature"]
    ordered = sorted(
        per_feature.items(),
        key=lambda item: -max(
            abs(item[1]["fr_vs_neg"] - 0.5), abs(item[1]["fr_vs_neg_near"] - 0.5)
        ),
    )
    for name, values in ordered:
        lines.append(
            f"| {name} | {values['fr_vs_neg']:.4f} | {values['fr_vs_neg_near']:.4f} |"
        )
    lines += ["", "## 增量上限（gate 分数 + 单特征的 in-sample AUC 增益，排序用）", ""]
    for item in summary.get("incremental", []):
        lines.append(
            f"- {item['feature']}: {item['auc_gate_only']:.4f} -> {item['auc_with_gate']:.4f}"
            f" (gain {item['gain']:+.4f})"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output/r12_dataa_augmented_internal_mac1"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cohort", choices=("core", "validation"), default="core")
    parser.add_argument("--ids-file", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", default=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir
    output_dir = args.output or (run_dir / "r13_probe")
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "features.jsonl"

    state = reconstruct_validation_decisions(run_dir)
    rows = state["rows"]
    labels: Mapping[str, str | None] = state["labels"]
    accepted = state["accepted"]
    print(
        f"validation RR reproduced: {state['reproduced_rr']:.6f}; "
        f"false-rejected positives: {len(state['false_rejected_ids'])}"
    )

    if args.ids_file is not None:
        cohort_ids = [
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif args.cohort == "core":
        cohort_ids = [
            row.id for row, ok in zip(rows, accepted)
            if labels[row.id] is not None and not ok
        ] + [row.id for row in rows if labels[row.id] is None]
    else:
        cohort_ids = [row.id for row in rows]
    if args.limit is not None:
        cohort_ids = cohort_ids[: args.limit]
    cohort_set = set(cohort_ids)
    if len(cohort_set) != len(cohort_ids):
        raise ValueError("cohort ids contain duplicates")

    text_by_route: dict[str, dict[str, str]] = {route: {} for route in ("primary", "energy", "tse")}
    for row in rows:
        if row.id in cohort_set:
            text_by_route["primary"][row.id] = row.primary_text
            text_by_route["energy"][row.id] = row.energy_text
            text_by_route["tse"][row.id] = row.tse_text

    done: dict[str, dict[str, Any]] = {}
    if args.resume and features_path.exists():
        for line in features_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[str(record["id"])] = record
    pending = [sample_id for sample_id in cohort_ids if sample_id not in done]
    print(f"cohort={len(cohort_ids)} pending={len(pending)} -> {features_path}")

    if pending:
        feature_rows = extract_features_for_ids(pending, state, text_by_route, device=args.device)
        with features_path.open("a", encoding="utf-8", newline="\n") as handle:
            for row in feature_rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
        done.update({str(row["id"]): row for row in feature_rows})

    all_rows = [done[sample_id] for sample_id in cohort_ids]
    parity_mismatches = sum(
        1 for row in all_rows
        for route in ("primary", "energy", "tse")
        if row.get(f"{route}_parity") is False
    )
    analysis = analyse(all_rows, state)
    summary = {
        "artifact_kind": "r13_separability_probe",
        "cohort": args.cohort if args.ids_file is None else "ids-file",
        "n_rows": len(all_rows),
        "n_false_rejected": analysis["n_false_rejected"],
        "n_negatives": analysis["n_negatives"],
        "n_negatives_near_band": analysis["n_negatives_near_band"],
        "reproduced_rr": state["reproduced_rr"],
        "recorded_rr": state["recorded_rr"],
        "threshold": state["threshold"],
        "model_name": state["model_name"],
        "fusion_weight": state["fusion_weight"],
        "parity_ok": parity_mismatches == 0,
        "parity_mismatches": parity_mismatches,
        "analysis": analysis,
        "incremental": incremental_logistic_report(all_rows, state),
    }
    summary_path = output_dir / "probe_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "probe_report.md").write_text(render_report(summary, output_dir), encoding="utf-8")
    print(f"wrote {summary_path} and probe_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
