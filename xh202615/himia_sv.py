"""Leakage-safe, lightweight HI-MIA speaker-verification pilot utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .public_data_inventory import parse_himia_filename


SCHEMA_VERSION = "himia_sv_pilot_v1"


@dataclass(frozen=True)
class Trial:
    trial_id: str
    protocol: str
    enroll_path: Path
    test_path: Path
    label: int
    enroll_speaker: str
    test_speaker: str


def _stable_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _speaker(path: Path) -> str:
    parsed = parse_himia_filename(path.name)
    if parsed is None:
        raise ValueError(f"invalid HI-MIA filename: {path.name}")
    return parsed["speaker"]


def build_dev_trials(
    dev_audio_root: Path,
    *,
    tests_per_speaker: int = 24,
    protocol_style: str = "mixed",
    test_mic: str = "01",
    test_point: str | None = None,
) -> tuple[Trial, ...]:
    """Build balanced dev calibration pairs with one enrollment per speaker.

    Enrollment uses a point-7 recording. Test recordings use points 2/5/6 and
    several microphones. The enrollment utterance ID is excluded from the test
    pool to avoid comparing the same utterance across channels.
    """
    if tests_per_speaker <= 0:
        raise ValueError("tests_per_speaker must be positive")
    if protocol_style not in {"mixed", "trials_mic", "trials_1m"}:
        raise ValueError("unsupported dev protocol style")
    if not (len(test_mic) == 2 and test_mic.isdigit() and 0 <= int(test_mic) <= 15):
        raise ValueError("test_mic must be between 00 and 15")
    if test_point is not None and test_point not in {"2", "5", "6"}:
        raise ValueError("test_point must be one of 2, 5 or 6")
    speaker_dirs = sorted(path for path in Path(dev_audio_root).iterdir() if path.is_dir())
    enrollments: dict[str, Path] = {}
    candidates: dict[str, list[Path]] = {}
    for speaker_dir in speaker_dirs:
        speaker = speaker_dir.name
        parsed_paths = []
        for path in sorted(speaker_dir.glob("*.wav")):
            parsed = parse_himia_filename(path.name)
            if parsed is None:
                continue
            parsed_paths.append((path, parsed))
        enrollment_point = "2" if protocol_style == "trials_1m" else "7"
        enrollment_mic = test_mic if protocol_style == "trials_1m" else "01"
        enrollment_options = [
            (path, parsed)
            for path, parsed in parsed_paths
            if parsed["point"] == enrollment_point
            and parsed["mic"] == enrollment_mic
            and parsed["speed"] == "N"
        ]
        if not enrollment_options:
            raise ValueError(f"no point-{enrollment_point} enrollment found for {speaker}")
        enrollment, enrollment_meta = min(enrollment_options, key=lambda item: item[0].name)
        allowed_mics = {test_mic} if protocol_style in {"trials_mic", "trials_1m"} else {"01", "05", "09", "13"}
        pool = [
            path
            for path, parsed in parsed_paths
            if parsed["point"] in {"2", "5", "6"}
            and (test_point is None or parsed["point"] == test_point)
            and parsed["mic"] in allowed_mics
            and parsed["utterance"] != enrollment_meta["utterance"]
        ]
        ordered = sorted(pool, key=lambda path: (_stable_digest(f"{SCHEMA_VERSION}:{path.name}"), path.name))
        if len(ordered) < tests_per_speaker:
            raise ValueError(f"not enough dev test recordings for {speaker}")
        enrollments[speaker] = enrollment
        candidates[speaker] = ordered[:tests_per_speaker]

    speakers = sorted(enrollments)
    trials: list[Trial] = []
    for index, speaker in enumerate(speakers):
        negative_speaker = speakers[(index + 1) % len(speakers)]
        for test_path in candidates[speaker]:
            base = f"{speaker}:{test_path.name}"
            trials.append(
                Trial(
                    trial_id=f"dev:target:{base}",
                    protocol=f"dev_calibration:{protocol_style}",
                    enroll_path=enrollments[speaker],
                    test_path=test_path,
                    label=1,
                    enroll_speaker=speaker,
                    test_speaker=speaker,
                )
            )
            trials.append(
                Trial(
                    trial_id=f"dev:nontarget:{negative_speaker}:{test_path.name}",
                    protocol=f"dev_calibration:{protocol_style}",
                    enroll_path=enrollments[negative_speaker],
                    test_path=test_path,
                    label=0,
                    enroll_speaker=negative_speaker,
                    test_speaker=speaker,
                )
            )
    return tuple(trials)


def build_test_trial_slice(
    test_root: Path,
    *,
    protocols: Sequence[str] = ("trials_mic", "trials_1m"),
    per_label: int = 500,
    wildcard_mic: str = "01",
) -> tuple[Trial, ...]:
    """Select a deterministic balanced slice of official trials.

    HI-MIA's ``{}`` placeholder expands to 16 microphone channels. This pilot
    deliberately evaluates one fixed channel so it remains lightweight.
    """
    if per_label <= 0:
        raise ValueError("per_label must be positive")
    if not (len(wildcard_mic) == 2 and wildcard_mic.isdigit()):
        raise ValueError("wildcard_mic must be a two-digit microphone ID")
    test_root = Path(test_root)
    wav_root = test_root / "wav"
    trials: list[Trial] = []
    for protocol in protocols:
        source = test_root / protocol
        by_label: dict[str, list[tuple[str, str, str]]] = {"target": [], "nontarget": []}
        for line in source.read_text().splitlines():
            if not line.strip():
                continue
            enroll_ref, test_ref, label = line.split()
            if label not in by_label:
                raise ValueError(f"invalid official label in {source}: {label}")
            by_label[label].append((enroll_ref, test_ref, line))
        for label_name, label_value in (("target", 1), ("nontarget", 0)):
            selected = sorted(
                by_label[label_name],
                key=lambda row: (_stable_digest(f"{SCHEMA_VERSION}:{protocol}:{row[2]}"), row[2]),
            )[:per_label]
            if len(selected) != per_label:
                raise ValueError(f"not enough {label_name} rows in {source}")
            for index, (enroll_ref, test_ref, line) in enumerate(selected):
                enroll_path = wav_root / enroll_ref.replace("{}", wildcard_mic)
                test_path = wav_root / test_ref.replace("{}", wildcard_mic)
                if not enroll_path.is_file() or not test_path.is_file():
                    raise FileNotFoundError(f"official trial reference did not resolve: {line}")
                enroll_speaker = _speaker(enroll_path)
                test_speaker = _speaker(test_path)
                if (enroll_speaker == test_speaker) != bool(label_value):
                    raise ValueError(f"official trial label/speaker mismatch: {line}")
                trials.append(
                    Trial(
                        trial_id=f"{protocol}:{label_name}:{index:04d}:{_stable_digest(line)[:12]}",
                        protocol=protocol,
                        enroll_path=enroll_path,
                        test_path=test_path,
                        label=label_value,
                        enroll_speaker=enroll_speaker,
                        test_speaker=test_speaker,
                    )
                )
    return tuple(trials)


def unique_audio_paths(trials: Iterable[Trial]) -> tuple[Path, ...]:
    return tuple(sorted({path.resolve(strict=True) for trial in trials for path in (trial.enroll_path, trial.test_path)}))


def _audio_signature(paths: Sequence[Path], model_name: str) -> str:
    rows = [SCHEMA_VERSION, model_name]
    rows.extend(f"{path}:{path.stat().st_size}:{path.stat().st_mtime_ns}" for path in paths)
    return _stable_digest("\n".join(rows))


def extract_embeddings(
    paths: Sequence[Path], *, model_name: str, cache_path: Path, device: str = "cpu"
) -> Mapping[str, np.ndarray]:
    """Extract normalized embeddings with an offline-only WeSpeaker load."""
    resolved = tuple(Path(path).resolve(strict=True) for path in paths)
    signature = _audio_signature(resolved, model_name)
    cache_path = Path(cache_path)
    cached: dict[str, np.ndarray] = {}
    if cache_path.is_file():
        payload = np.load(cache_path, allow_pickle=False)
        cached_signature = str(payload["signature"].item())
        cache_paths = payload["paths"].astype(str).tolist()
        cache_embeddings = payload["embeddings"].astype(np.float32)
        if cached_signature == signature:
            return {path: cache_embeddings[index] for index, path in enumerate(cache_paths)}
        cached = {path: cache_embeddings[index] for index, path in enumerate(cache_paths)}

    missing = [path for path in resolved if str(path) not in cached]
    if not missing:
        vectors = [cached[str(path)] for path in resolved]
    else:
        os.environ.setdefault("MODELSCOPE_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            import wespeaker
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("the existing local WeSpeaker installation is required") from exc
        speaker = wespeaker.load_model(model_name)
        if callable(getattr(speaker, "set_device", None)):
            speaker.set_device(device)
        speaker.set_vad(False)
        for index, path in enumerate(missing, start=1):
            vector = speaker.extract_embedding(str(path))
            if vector is None:
                raise ValueError(f"speaker encoder returned no embedding: {path}")
            array = vector.detach().cpu().numpy().astype(np.float32).reshape(-1)
            norm = float(np.linalg.norm(array))
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError(f"invalid speaker embedding: {path}")
            cached[str(path)] = array / norm
            if index == 1 or index % 250 == 0 or index == len(missing):
                print(f"new embeddings {index}/{len(missing)} (reused {len(resolved) - len(missing)})", flush=True)
        vectors = [cached[str(path)] for path in resolved]

    matrix = np.stack(vectors, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp = cache_path.with_suffix(cache_path.suffix + ".tmp.npz")
    np.savez_compressed(
        temp,
        signature=np.asarray(signature),
        paths=np.asarray([str(path) for path in resolved]),
        embeddings=matrix,
    )
    temp.replace(cache_path)
    return {str(path): matrix[index] for index, path in enumerate(resolved)}


def score_trials(trials: Sequence[Trial], embeddings: Mapping[str, np.ndarray]) -> np.ndarray:
    scores = []
    for trial in trials:
        enroll = embeddings[str(trial.enroll_path.resolve(strict=True))]
        test = embeddings[str(trial.test_path.resolve(strict=True))]
        scores.append(float(np.dot(enroll, test)))
    return np.asarray(scores, dtype=np.float64)


def verification_metrics(scores: Sequence[float], labels: Sequence[int], threshold: float | None = None) -> Mapping[str, float]:
    scores_array = np.asarray(scores, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=np.int64)
    if scores_array.ndim != 1 or labels_array.shape != scores_array.shape:
        raise ValueError("scores and labels must be aligned 1-D arrays")
    if set(np.unique(labels_array)) != {0, 1}:
        raise ValueError("both target and nontarget labels are required")
    positive = scores_array[labels_array == 1]
    negative = scores_array[labels_array == 0]
    order = np.argsort(-scores_array, kind="mergesort")
    sorted_scores = scores_array[order]
    sorted_labels = labels_array[order]
    cumulative_positive = np.cumsum(sorted_labels == 1)
    cumulative_negative = np.cumsum(sorted_labels == 0)
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    candidates = sorted_scores[ends]
    fars = cumulative_negative[ends] / negative.size
    frrs = (positive.size - cumulative_positive[ends]) / positive.size
    index = int(np.argmin(np.abs(fars - frrs)))
    eer_threshold = float(candidates[index])
    eer = float((fars[index] + frrs[index]) / 2.0)
    # Mann-Whitney interpretation of AUC with average ranks for ties, O(n log n).
    ascending = np.argsort(scores_array, kind="mergesort")
    ascending_scores = scores_array[ascending]
    ranks = np.empty(scores_array.size, dtype=np.float64)
    start = 0
    while start < scores_array.size:
        end = start + 1
        while end < scores_array.size and ascending_scores[end] == ascending_scores[start]:
            end += 1
        ranks[ascending[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum_positive = float(np.sum(ranks[labels_array == 1]))
    auc = (rank_sum_positive - positive.size * (positive.size + 1) / 2.0) / (positive.size * negative.size)
    applied = eer_threshold if threshold is None else float(threshold)
    accepted = scores_array >= applied
    return {
        "count": int(scores_array.size),
        "target_count": int(positive.size),
        "nontarget_count": int(negative.size),
        "auc": auc,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "applied_threshold": applied,
        "false_accept_rate": float(np.mean(negative >= applied)),
        "false_reject_rate": float(np.mean(positive < applied)),
        "accuracy": float(np.mean(accepted == labels_array.astype(bool))),
        "target_mean": float(np.mean(positive)),
        "target_std": float(np.std(positive)),
        "nontarget_mean": float(np.mean(negative)),
        "nontarget_std": float(np.std(negative)),
    }


def calibrate_dual_threshold(
    scores: Sequence[float], labels: Sequence[int], *, max_confident_error: float = 0.01
) -> Mapping[str, object]:
    """Calibrate reject/route/accept thresholds on development scores only."""
    if not 0 < max_confident_error < 0.5:
        raise ValueError("max_confident_error must be between 0 and 0.5")
    scores_array = np.asarray(scores, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=np.int64)
    positive = scores_array[labels_array == 1]
    negative = scores_array[labels_array == 0]
    if not positive.size or not negative.size:
        raise ValueError("both target and nontarget labels are required")

    low_candidates = np.unique(scores_array)
    feasible_low = [value for value in low_candidates if np.mean(positive <= value) <= max_confident_error]
    low = float(max(feasible_low)) if feasible_low else float(np.nextafter(np.min(positive), -np.inf))
    feasible_high = [value for value in low_candidates if np.mean(negative >= value) <= max_confident_error]
    high = float(min(feasible_high)) if feasible_high else float(np.nextafter(np.max(negative), np.inf))
    collapsed = low >= high
    if collapsed:
        midpoint = float((low + high) / 2.0)
        low = high = midpoint
    return {
        "low_reject_threshold": low,
        "high_accept_threshold": high,
        "target_confident_error_bound": max_confident_error,
        "collapsed_to_single_threshold": collapsed,
    }


def binomial_upper_confidence_bound(errors: int, total: int, *, confidence: float = 0.95) -> float:
    """One-sided exact Clopper-Pearson upper bound for a Bernoulli error rate."""
    if total <= 0 or not 0 <= errors <= total:
        raise ValueError("errors and total must satisfy 0 <= errors <= total")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if errors == total:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(confidence, errors + 1, total - errors))


def calibrate_dual_threshold_ucb(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    max_confident_error: float = 0.01,
    confidence: float = 0.95,
) -> Mapping[str, object]:
    """Calibrate a dual gate whose dev error upper confidence bound is constrained."""
    if not 0 < max_confident_error < 0.5:
        raise ValueError("max_confident_error must be between 0 and 0.5")
    scores_array = np.asarray(scores, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=np.int64)
    if scores_array.ndim != 1 or labels_array.shape != scores_array.shape:
        raise ValueError("scores and labels must be aligned 1-D arrays")
    positive = scores_array[labels_array == 1]
    negative = scores_array[labels_array == 0]
    if not positive.size or not negative.size:
        raise ValueError("both target and nontarget labels are required")

    def allowed_errors(total: int) -> int:
        feasible = [
            errors
            for errors in range(total + 1)
            if binomial_upper_confidence_bound(errors, total, confidence=confidence)
            <= max_confident_error
        ]
        return max(feasible) if feasible else -1

    allowed_false_rejects = allowed_errors(int(positive.size))
    allowed_false_accepts = allowed_errors(int(negative.size))
    candidates = np.unique(scores_array)
    feasible_low = [
        value for value in candidates if int(np.sum(positive <= value)) <= allowed_false_rejects
    ]
    low = (
        float(max(feasible_low))
        if feasible_low
        else float(np.nextafter(np.min(scores_array), -np.inf))
    )
    feasible_high = [
        value for value in candidates if int(np.sum(negative >= value)) <= allowed_false_accepts
    ]
    high = (
        float(min(feasible_high))
        if feasible_high
        else float(np.nextafter(np.max(scores_array), np.inf))
    )
    collapsed = low >= high
    if collapsed:
        midpoint = float((low + high) / 2.0)
        low = high = midpoint
    observed_false_rejects = int(np.sum(positive <= low))
    observed_false_accepts = int(np.sum(negative >= high))
    return {
        "low_reject_threshold": low,
        "high_accept_threshold": high,
        "target_confident_error_bound": max_confident_error,
        "confidence": confidence,
        "positive_count": int(positive.size),
        "negative_count": int(negative.size),
        "allowed_false_rejects": allowed_false_rejects,
        "allowed_false_accepts": allowed_false_accepts,
        "observed_false_rejects": observed_false_rejects,
        "observed_false_accepts": observed_false_accepts,
        "false_reject_upper_bound": binomial_upper_confidence_bound(
            observed_false_rejects, int(positive.size), confidence=confidence
        ),
        "false_accept_upper_bound": binomial_upper_confidence_bound(
            observed_false_accepts, int(negative.size), confidence=confidence
        ),
        "collapsed_to_single_threshold": collapsed,
    }


def dual_threshold_metrics(
    scores: Sequence[float], labels: Sequence[int], *, low: float, high: float
) -> Mapping[str, float]:
    if low > high:
        raise ValueError("low threshold cannot exceed high threshold")
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    positive = label_array == 1
    negative = ~positive
    accepted = score_array >= high
    rejected = score_array <= low
    routed = ~(accepted | rejected)
    decided = accepted | rejected
    correct = (accepted & positive) | (rejected & negative)
    return {
        "count": int(score_array.size),
        "accept_rate": float(np.mean(accepted)),
        "reject_rate": float(np.mean(rejected)),
        "route_rate": float(np.mean(routed)),
        "decided_coverage": float(np.mean(decided)),
        "decided_accuracy": float(np.mean(correct[decided])) if np.any(decided) else float("nan"),
        "confident_false_accept_rate": float(np.mean(accepted[negative])),
        "confident_false_reject_rate": float(np.mean(rejected[positive])),
        "target_routed_rate": float(np.mean(routed[positive])),
        "nontarget_routed_rate": float(np.mean(routed[negative])),
    }


def conditioned_threshold_metrics(
    scores: Sequence[float], labels: Sequence[int], thresholds: Sequence[float]
) -> Mapping[str, float]:
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    threshold_array = np.asarray(thresholds, dtype=np.float64)
    if score_array.shape != label_array.shape or score_array.shape != threshold_array.shape:
        raise ValueError("scores, labels and thresholds must align")
    positive = label_array == 1
    negative = ~positive
    if not np.any(positive) or not np.any(negative):
        raise ValueError("both target and nontarget labels are required")
    accepted = score_array >= threshold_array
    return {
        "count": int(score_array.size),
        "false_accept_rate": float(np.mean(accepted[negative])),
        "false_reject_rate": float(np.mean(~accepted[positive])),
        "accuracy": float(np.mean(accepted == positive)),
    }


def conditioned_dual_threshold_metrics(
    scores: Sequence[float],
    labels: Sequence[int],
    low_thresholds: Sequence[float],
    high_thresholds: Sequence[float],
) -> Mapping[str, float]:
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    low_array = np.asarray(low_thresholds, dtype=np.float64)
    high_array = np.asarray(high_thresholds, dtype=np.float64)
    if not (score_array.shape == label_array.shape == low_array.shape == high_array.shape):
        raise ValueError("scores, labels and threshold arrays must align")
    if np.any(low_array > high_array):
        raise ValueError("low threshold cannot exceed high threshold")
    positive = label_array == 1
    negative = ~positive
    accepted = score_array >= high_array
    rejected = score_array <= low_array
    routed = ~(accepted | rejected)
    decided = accepted | rejected
    correct = (accepted & positive) | (rejected & negative)
    return {
        "count": int(score_array.size),
        "accept_rate": float(np.mean(accepted)),
        "reject_rate": float(np.mean(rejected)),
        "route_rate": float(np.mean(routed)),
        "decided_coverage": float(np.mean(decided)),
        "decided_accuracy": float(np.mean(correct[decided])) if np.any(decided) else float("nan"),
        "confident_false_accept_rate": float(np.mean(accepted[negative])),
        "confident_false_reject_rate": float(np.mean(rejected[positive])),
    }


def trial_rows(trials: Sequence[Trial], scores: Sequence[float]) -> Iterable[Mapping[str, object]]:
    for trial, score in zip(trials, scores, strict=True):
        yield {
            "trial_id": trial.trial_id,
            "protocol": trial.protocol,
            "enroll_path": str(trial.enroll_path),
            "test_path": str(trial.test_path),
            "label": trial.label,
            "enroll_speaker": trial.enroll_speaker,
            "test_speaker": trial.test_speaker,
            "cosine_score": float(score),
        }


def config_digest(config: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
