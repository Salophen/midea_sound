"""Read-only ASR decoder-confidence capture for the R13 gate features (E4).

SeACo-Paraformer's ``inference`` already materialises, per decoded token
position, a full vocabulary log-probability row — ``am_scores =
decoder_out[i, :pre_token_length[i]]`` is the ``log_softmax`` output of
``_seaco_decode_with_ASF`` — plus the CIF acoustic weights (``us_alphas``)
of ``CifPredictorV3``.  This module installs *instance-level* wrappers around
those two methods (and ``calc_predictor_timestamp``) purely to record copies
of the tensors the official decode path already computes.  The wrapped
functions return the original tensors untouched, so decoding semantics are
bit-identical with and without the capture (enforced by unit tests, and
end-to-end by comparing probe decode text against canonical v2 texts).

The recorded tensors are aggregated into a fixed per-candidate scalar schema
(:data:`CONFIDENCE_PROFILE_FIELDS`): top-1 probability statistics, top1−top2
margins, softmax entropies, a length-normalised decoder score, the fraction of
ambiguous positions, and CIF alpha sharpness.  These are the "how confident
was the acoustic model at each token" features the R12 gate never saw; the
hypothesis is that falsely-rejected far-field/multi-speaker positives decode
with systematically lower confidence than clean negatives that share their
gate score band.

Missing-data contract: a decode that produced zero tokens (the official path
returns ``[]`` when ``max(pre_token_length) < 1``) yields ``None`` from
:meth:`SeacoConfidenceCapture.harvest`; the join layer turns absent profiles
into ``0.0`` values with the ``_missing`` flag set, exactly like the E0
acoustic family.  CIF alphas are only available when the model exposes
``calc_predictor_timestamp``; when absent the three alpha fields come back as
NaN, which the same join contract treats as missing.
"""

from __future__ import annotations

import math
from types import MethodType
from typing import Any

import numpy as np

try:  # torch is required by every consumer (funasr), but keep import lazy-safe
    import torch
except ImportError as exc:  # pragma: no cover - environment dependent
    raise RuntimeError("torch is required for ASR confidence capture") from exc


DECODER_CONFIDENCE_FIELDS: tuple[str, ...] = (
    "top1_mean",
    "top1_min",
    "margin_mean",
    "margin_min",
    "margin_p05",
    "entropy_mean",
    "entropy_max",
    "norm_logprob_sum",
    "token_count",
    "low_conf_ratio",
)
CIF_ALPHA_FIELDS: tuple[str, ...] = ("alpha_mean", "alpha_max", "alpha_sharpness")
CONFIDENCE_PROFILE_FIELDS: tuple[str, ...] = (*DECODER_CONFIDENCE_FIELDS, *CIF_ALPHA_FIELDS)

CONFIDENCE_SOURCES: tuple[str, ...] = ("primary", "energy", "tse")


def source_confidence_fields(source: str) -> tuple[str, ...]:
    """Feature names contributed by one decoded candidate (source-prefixed)."""

    return tuple(f"{source}_{name}" for name in CONFIDENCE_PROFILE_FIELDS)


EXTRA_CONFIDENCE_FIELDS: tuple[str, ...] = tuple(
    name for source in CONFIDENCE_SOURCES for name in source_confidence_fields(source)
)


# ---------------------------------------------------------------------------
# Pure aggregation (numpy only - fully unit-testable without a model)
# ---------------------------------------------------------------------------

def aggregate_decoder_distribution(log_probs: np.ndarray) -> dict[str, float]:
    """Aggregate a ``[L, V]`` log-probability matrix (L decoded positions).

    ``log_probs`` must already be the exact ``am_scores`` slice the official
    inference path consumes (``decoder_out[i, :pre_token_length[i]]``); callers
    reproduce that slice via :meth:`SeacoConfidenceCapture.harvest`.
    """

    array = np.asarray(log_probs, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 2:
        raise ValueError(
            f"decoder distribution must be [L>=1, V>=2], got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("decoder distribution contains non-finite log-probabilities")

    probs = np.exp(array)
    ordered = np.sort(probs, axis=1)[:, ::-1]
    top1 = ordered[:, 0]
    top2 = ordered[:, 1]
    margin = top1 - top2
    entropy = -np.where(probs > 0.0, probs * array, 0.0).sum(axis=1)
    length = array.shape[0]

    return {
        "top1_mean": float(top1.mean()),
        "top1_min": float(top1.min()),
        "margin_mean": float(margin.mean()),
        "margin_min": float(margin.min()),
        "margin_p05": float(np.quantile(margin, 0.05)),
        "entropy_mean": float(entropy.mean()),
        "entropy_max": float(entropy.max()),
        "norm_logprob_sum": float(array.max(axis=1).sum() / length),
        "token_count": float(length),
        "low_conf_ratio": float((top1 < 0.5).mean()),
    }


def aggregate_cif_alphas(alphas: np.ndarray) -> dict[str, float]:
    """Aggregate a 1-D CIF acoustic-weight vector (positives, non-empty)."""

    array = np.asarray(alphas, dtype=np.float64).reshape(-1)
    if array.size < 1:
        raise ValueError("CIF alpha vector must be non-empty")
    if not np.isfinite(array).all() or (array < 0.0).any():
        raise ValueError("CIF alpha vector must be finite and non-negative")
    total = float(array.sum())
    if total <= 0.0:
        raise ValueError("CIF alpha vector must have positive mass")
    return {
        "alpha_mean": float(array.mean()),
        "alpha_max": float(array.max()),
        "alpha_sharpness": float(array.max()) / total,
    }


def _empty_alpha_fields() -> dict[str, float]:
    return {name: math.nan for name in CIF_ALPHA_FIELDS}


# ---------------------------------------------------------------------------
# Instance-level capture (wraps, never replaces, the official decode path)
# ---------------------------------------------------------------------------

class SeacoConfidenceCapture:
    """Record SeACo decoder tensors during ordinary ``generate`` calls.

    Installs wrappers as bound instance attributes, so other ``AutoModel``
    instances are unaffected and :meth:`uninstall` restores the originals.
    Every wrapper calls the original function first, then records a detached
    CPU copy of the outputs; the original return value is passed through
    unmodified, which is what keeps decoding byte-identical.
    """

    def __init__(self, model: Any) -> None:
        for attribute in ("calc_predictor", "_seaco_decode_with_ASF"):
            if not callable(getattr(model, attribute, None)):
                raise ValueError(f"model lacks SeACo method {attribute!r}")
        self._model = model
        self._orig_calc_predictor = model.calc_predictor
        self._orig_decode = model._seaco_decode_with_ASF
        self._orig_timestamp = getattr(model, "calc_predictor_timestamp", None)
        self._install()
        self.reset()

    # -- lifecycle -------------------------------------------------------
    def _install(self) -> None:
        capture = self
        model = self._model

        def calc_predictor(instance: Any, *args: Any, **kwargs: Any) -> Any:
            outs = capture._orig_calc_predictor(*args, **kwargs)
            capture._record_predictor(args, outs)
            return outs

        def seaco_decode(instance: Any, *args: Any, **kwargs: Any) -> Any:
            out = capture._orig_decode(*args, **kwargs)
            capture._record_decode(out)
            return out

        def calc_predictor_timestamp(instance: Any, *args: Any, **kwargs: Any) -> Any:
            outs = capture._orig_timestamp(*args, **kwargs)
            if isinstance(outs, tuple) and len(outs) >= 4 and torch.is_tensor(outs[2]):
                capture._us_alphas = outs[2].detach().to("cpu", torch.float64)
                capture._record_alphas()
            return outs

        model.calc_predictor = MethodType(calc_predictor, model)
        model._seaco_decode_with_ASF = MethodType(seaco_decode, model)
        if self._orig_timestamp is not None:
            model.calc_predictor_timestamp = MethodType(calc_predictor_timestamp, model)

    def uninstall(self) -> None:
        self._model.calc_predictor = self._orig_calc_predictor
        self._model._seaco_decode_with_ASF = self._orig_decode
        if self._orig_timestamp is not None:
            self._model.calc_predictor_timestamp = self._orig_timestamp

    def reset(self) -> None:
        """Forget every recorded tensor (call before each ``generate``)."""

        self._token_num: torch.Tensor | None = None
        self._encoder_lens: torch.Tensor | None = None
        self._us_alphas: torch.Tensor | None = None
        self._logprob_slices: list[np.ndarray] = []
        self._alpha_slices: list[np.ndarray] = []

    # -- recording -------------------------------------------------------
    def _record_predictor(self, args: tuple[Any, ...], outs: Any) -> None:
        if not isinstance(outs, tuple) or len(outs) < 2:
            return
        self._token_num = outs[1].detach().to("cpu", torch.float64)
        if len(args) >= 2 and torch.is_tensor(args[1]):
            self._encoder_lens = args[1].detach().to("cpu", torch.long)

    def _record_decode(self, out: Any) -> None:
        """Append every batch element's ``[:pre_token_length]`` slice.

        Mirrors the official slice semantics exactly (``round().long()``, then
        ``decoder_out[i, :length]``); elements with a zero token count are the
        official zero-token guard and contribute nothing.  CIF alphas are NOT
        recorded here: the official path computes them *after* the decode
        (``calc_predictor_timestamp``), so the timestamp wrapper records them.
        """

        decoder_out = out[0] if isinstance(out, tuple) else out
        if not torch.is_tensor(decoder_out) or self._token_num is None:
            return
        tensor = decoder_out.detach().to("cpu", torch.float64)
        token_lengths = self._token_num.round().long()
        for index in range(min(tensor.shape[0], token_lengths.shape[0])):
            length = int(token_lengths[index].item())
            if 1 <= length <= tensor.shape[1]:
                self._logprob_slices.append(tensor[index, :length, :].numpy())

    def _record_alphas(self) -> None:
        if self._us_alphas is None or self._encoder_lens is None:
            return
        for index in range(
            min(self._us_alphas.shape[0], self._encoder_lens.shape[0])
        ):
            stop = int(self._encoder_lens[index].item()) * 3
            if 1 <= stop <= self._us_alphas.shape[1]:
                self._alpha_slices.append(self._us_alphas[index, :stop].numpy())

    # -- harvesting ------------------------------------------------------
    @property
    def captured(self) -> bool:
        return bool(self._logprob_slices)

    def harvest(self) -> dict[str, float] | None:
        """Aggregate every recorded decode since :meth:`reset` into one profile.

        With the canonical v2 pipeline (fsmn-vad on), one ``generate`` call may
        run the decoder several times — once per VAD segment batch element — so
        the slices are concatenated into a single utterance-level distribution
        before aggregation.  Returns ``None`` when the official path produced
        no decode at all (zero-token guard); raises on non-finite decoder
        outputs so a silently corrupt profile can never enter the cache.
        """

        if not self._logprob_slices:
            return None
        log_probs = np.vstack(self._logprob_slices)
        if not np.isfinite(log_probs).all():
            raise ValueError("captured decoder distribution contains non-finite values")
        fields = aggregate_decoder_distribution(log_probs)

        if self._alpha_slices:
            fields.update(aggregate_cif_alphas(np.concatenate(self._alpha_slices)))
        else:
            fields.update(_empty_alpha_fields())

        missing = [name for name, value in fields.items() if not math.isfinite(value)]
        non_alpha = [name for name in missing if name not in CIF_ALPHA_FIELDS]
        if non_alpha:
            raise ValueError(f"decoder confidence fields are non-finite: {non_alpha}")
        return fields
