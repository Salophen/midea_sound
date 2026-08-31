"""R14-D gray-zone utility-aware rescue: a second-stage model for near-threshold rejects.

Structure (R14 brief §6.1): the frozen champion gate stays the single source of
accept/reject except for one narrow band —

    score >= threshold                          -> accept (unchanged)
    threshold - delta <= score < threshold      -> rescue model re-judges
    score < threshold - delta                   -> reject (unchanged)

The rescue can only flip near-miss rejects to accepts, never the reverse, so
its decisions monotonically reduce CER (a rescued positive loses its whole-
sentence deletion) while RR can only lose — which is why the training target is
not ``target_present`` but the *marginal Overall utility* of rescuing a row
(brief §6.4):

    positive i:  0.5 * (L_i - E_i) / total_positive_chars   (quality gain / 2)
    negative  :  -0.5 / total_negative_count                (RR loss / 2)

where ``L_i - E_i`` is the character count a rescue would save and ``E_i`` is
the edit-error count of the transcript the *router* would output for that row.
At fit time the gate score, the text-presence score and the router choice must
come from group-disjoint OOF refits (brief §6.5); this module never computes
them itself — the caller supplies aligned vectors.  A rescue score >= 0 means
"expected marginal Overall gain of rescuing this row is positive".

Feature surface (brief §6.3 — small and high-value, no 94-column dump): the
two scores plus their threshold distance, the router's predicted best error,
then precomputed e0 agreement/length/distance statistics and a fixed slice of
the R13 extra family (wake-command speaker sequence + primary decoder
confidence with its explicit missing flag).  Every feature is read from
already-joined rows; a missing schema key is a contract violation, not a
fillable hole.
"""

from __future__ import annotations

from dataclasses import dataclass
import pickle
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import cer_stats
from .r10_selector import CandidateRow
from .r11_pvad_oracle import JoinedPvadRow


RESCUE_PARAMETERS = {
    "max_leaf_nodes": 7,
    "l2_regularization": 1.0,
    "loss": "squared_error",
}
DEFAULT_DELTA_GRID: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08)
RESCUE_THRESHOLD = 0.0

_E0_FEATURES: tuple[str, ...] = (
    "presence_score",
    "max_cosine",
    "cmd_duration_sec",
    "cmd_rms",
    "n_nonempty_candidates",
    "n_unique_candidates",
    "candidate_length_mean",
    "candidate_length_range",
    "distance_primary_sensevoice",
    "distance_primary_tse",
    "distance_r3_primary",
)
_EXTRA_FEATURES: tuple[str, ...] = (
    "spk_wake_command_sim",
    "spk_chunk_sim_mean",
    "spk_chunk_sim_min",
    "spk_chunk_sim_slope",
    "primary_top1_mean",
    "primary_entropy_mean",
    "primary_top1_mean_missing",
)

RESCUE_FEATURE_SCHEMA: tuple[str, ...] = (
    "base_gate_score",
    "distance_to_threshold",
    "text_presence_score",
    "router_pred_min_cer",
    *(f"e0_{name}" for name in _E0_FEATURES),
    *_EXTRA_FEATURES,
)


@dataclass(frozen=True)
class TrainGrayzoneRescue:
    feature_schema: tuple[str, ...]
    model: object
    champion_threshold: float
    delta_grid: tuple[float, ...]
    rescue_threshold: float
    fit_row_count: int
    fit_group_count: int
    fit_positive_count: int
    fit_negative_count: int
    fit_total_positive_chars: int
    seed: int

    def to_public_dict(self) -> dict[str, object]:
        return {
            "feature_schema": list(self.feature_schema),
            "champion_threshold": float(self.champion_threshold),
            "delta_grid": [float(value) for value in self.delta_grid],
            "rescue_threshold": float(self.rescue_threshold),
            "fit_row_count": int(self.fit_row_count),
            "fit_group_count": int(self.fit_group_count),
            "fit_positive_count": int(self.fit_positive_count),
            "fit_negative_count": int(self.fit_negative_count),
            "fit_total_positive_chars": int(self.fit_total_positive_chars),
            "seed": int(self.seed),
        }


def _finite(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"rescue feature is not numeric: {value!r}") from None
    if not np.isfinite(number):
        raise ValueError("rescue features must be finite")
    return number


def _row_features(
    row: CandidateRow,
    joined: JoinedPvadRow,
    base_score: float,
    text_score: float,
    router_min_cer: float,
    threshold: float,
) -> dict[str, float]:
    features: dict[str, float] = {
        "base_gate_score": _finite(base_score),
        "distance_to_threshold": _finite(threshold - base_score),
        "text_presence_score": _finite(text_score),
        "router_pred_min_cer": _finite(router_min_cer),
    }
    for name in _E0_FEATURES:
        if name not in joined.e0:
            raise ValueError(f"feature e0_{name!r} missing from joined row {row.id}")
        features[f"e0_{name}"] = _finite(joined.e0[name])
    extra = joined.extra or {}
    for name in _EXTRA_FEATURES:
        if name not in extra:
            raise ValueError(f"feature {name!r} missing from extra of row {row.id}")
        features[name] = _finite(extra[name])
    return features


def build_rescue_matrix(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    base_scores: Sequence[float],
    text_scores: Sequence[float],
    router_min_cer: Sequence[float],
    threshold: float,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """One feature vector per row (the rescue judges rows, not actions)."""

    if not (len(rows) == len(joined_rows) == len(base_scores) == len(text_scores) == len(router_min_cer)):
        raise ValueError("rescue inputs must all align by row")
    if [row.id for row in rows] != [item.id for item in joined_rows]:
        raise ValueError("rows and joined_rows must have matching ordered IDs")
    raw = [
        _row_features(row, joined, base, text, router, threshold)
        for row, joined, base, text, router in zip(
            rows, joined_rows, base_scores, text_scores, router_min_cer
        )
    ]
    schema = tuple(raw[0])
    if schema != RESCUE_FEATURE_SCHEMA:
        raise ValueError("rescue feature schema drift")
    matrix = np.asarray([[item[name] for name in schema] for item in raw], dtype=np.float64)
    return matrix, schema


def utility_targets(
    rows: Sequence[CandidateRow],
    labels: Mapping[str, str | None],
    router_oof_actions: Mapping[str, str],
) -> dict[str, object]:
    """Marginal-Overall utility of rescuing each row (see module docstring).

    ``router_oof_actions`` must come from a group-disjoint OOF router refit so
    ``E_i`` never reflects an in-sample router's overfitted choice (§6.5).
    """

    total_positive_chars = 0
    positive_count = 0
    negative_count = 0
    for row in rows:
        label = labels[row.id]
        if label is None:
            negative_count += 1
            continue
        action = router_oof_actions.get(row.id)
        if action is None:
            raise ValueError(f"OOF router action missing for positive row {row.id}")
        stat = cer_stats(str(label), row.texts[action])
        total_positive_chars += stat.ref_chars
        positive_count += 1
    if total_positive_chars <= 0 or negative_count <= 0 or positive_count == 0:
        raise ValueError("utility targets require positives and negatives with references")

    targets = np.zeros(len(rows), dtype=np.float64)
    ref_chars = np.zeros(len(rows), dtype=np.int64)
    errors = np.zeros(len(rows), dtype=np.int64)
    for index, row in enumerate(rows):
        label = labels[row.id]
        if label is None:
            targets[index] = -0.5 / negative_count
            continue
        stat = cer_stats(str(label), row.texts[router_oof_actions[row.id]])
        edit_errors = stat.substitutions + stat.insertions + stat.deletions
        targets[index] = 0.5 * (stat.ref_chars - edit_errors) / total_positive_chars
        ref_chars[index] = stat.ref_chars
        errors[index] = edit_errors
    return {
        "targets": targets,
        "ref_chars": ref_chars,
        "errors": errors,
        "total_positive_chars": total_positive_chars,
        "positive_count": positive_count,
        "negative_count": negative_count,
    }


def fit_train_grayzone_rescue(
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    labels: Mapping[str, str | None],
    base_scores: Sequence[float],
    text_scores: Sequence[float],
    router_min_cer: Sequence[float],
    router_oof_actions: Mapping[str, str],
    *,
    threshold: float,
    seed: int,
    delta_grid: Sequence[float] = DEFAULT_DELTA_GRID,
) -> TrainGrayzoneRescue:
    """Fit the utility regressor on all training rows; inference stays gray-zone only."""

    if set(labels) != {row.id for row in rows}:
        raise ValueError("rescue labels must exactly cover the training rows")
    targets_info = utility_targets(rows, labels, router_oof_actions)
    matrix, schema = build_rescue_matrix(
        rows, joined_rows, base_scores, text_scores, router_min_cer, threshold
    )
    model = HistGradientBoostingRegressor(**RESCUE_PARAMETERS, random_state=seed).fit(
        matrix, targets_info["targets"]
    )
    return TrainGrayzoneRescue(
        feature_schema=schema,
        model=model,
        champion_threshold=float(threshold),
        delta_grid=tuple(float(value) for value in delta_grid),
        rescue_threshold=RESCUE_THRESHOLD,
        fit_row_count=len(rows),
        fit_group_count=len({item.group for item in joined_rows}),
        fit_positive_count=int(targets_info["positive_count"]),
        fit_negative_count=int(targets_info["negative_count"]),
        fit_total_positive_chars=int(targets_info["total_positive_chars"]),
        seed=int(seed),
    )


def predict_rescue_scores(
    rescue: TrainGrayzoneRescue,
    rows: Sequence[CandidateRow],
    joined_rows: Sequence[JoinedPvadRow],
    base_scores: Sequence[float],
    text_scores: Sequence[float],
    router_min_cer: Sequence[float],
) -> np.ndarray:
    matrix, schema = build_rescue_matrix(
        rows, joined_rows, base_scores, text_scores, router_min_cer, rescue.champion_threshold
    )
    if schema != rescue.feature_schema:
        raise ValueError("rescue feature schema drift")
    values = np.asarray(rescue.model.predict(matrix), dtype=np.float64)
    if values.shape != (len(rows),) or not np.isfinite(values).all():
        raise ValueError("rescue predictions must be finite and complete")
    return values


def apply_rescue_decisions(
    base_scores: Sequence[float],
    rescue_scores: Sequence[float],
    threshold: float,
    delta: float,
    rescue_threshold: float = RESCUE_THRESHOLD,
) -> np.ndarray:
    """Flip a gray-zone reject to accept only when the rescue expects net gain."""

    base = np.asarray(base_scores, dtype=np.float64)
    rescue = np.asarray(rescue_scores, dtype=np.float64)
    if base.shape != rescue.shape or base.ndim != 1:
        raise ValueError("base and rescue scores must be aligned 1-D arrays")
    if delta < 0.0:
        raise ValueError("delta must be non-negative")
    accept = base >= threshold
    grayzone = (base >= threshold - delta) & (base < threshold)
    return (accept | (grayzone & (rescue >= rescue_threshold))).astype(np.bool_)


def save_grayzone_rescue(path: Path, rescue: TrainGrayzoneRescue) -> Path:
    """Atomically publish a fitted rescue (fail-closed on overwrite)."""

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"grayzone rescue already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".staging")
    try:
        with staging.open("wb") as handle:
            pickle.dump(rescue, handle, protocol=5)
        staging.replace(path)
    finally:
        if staging.exists():
            staging.unlink()
    return path


def load_grayzone_rescue(path: Path) -> TrainGrayzoneRescue:
    rescue = pickle.loads(Path(path).read_bytes())
    if not isinstance(rescue, TrainGrayzoneRescue):
        raise ValueError("payload is not a TrainGrayzoneRescue")
    return rescue
