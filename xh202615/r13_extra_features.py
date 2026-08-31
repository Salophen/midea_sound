"""R13 extra gate features: ASR decoder confidence (E4) + speaker sequence (E5).

This module is the single source of truth for the *extra* feature family that
R13 appends to the R12 pvad+e0 gate surface:

* ``EXTRA_RAW_FIELDS`` — the per-row feature names exactly as stored in the
  extra cache (source-prefixed, no missing flags);
* ``EXTRA_FITTING_FEATURE_SCHEMA`` — the fitting columns derived from them,
  following the E0 convention of one ``<name>`` value column plus one
  ``<name>_missing`` flag column per raw field (E4/E5 extraction can leave a
  field absent — e.g. a zero-token decode yields no confidence profile — and
  the gate must see the hole explicitly instead of a silently neutral 0);
* ``V3_FITTING_FEATURE_SCHEMA`` — the full R13 fitting schema
  (pvad + e0 + extra).  Its digest differs from the frozen v2 schema, which is
  what keeps v2 artifacts and v3 artifacts mutually fail-closed.

It also provides the shared extractor used by the offline exporter, the live
engine, and the probe: one SeACo AutoModel in canonical v2 decoding semantics
(fsmn-vad + ct-punc) with the read-only confidence capture attached, plus the
frozen WeSpeaker encoder for the wake-command similarity sequence.  The
capture wraps instance methods (never modifies tensors), so decoded text is
bit-identical with and without extraction — verified end-to-end by comparing
decoded text against canonical v2 references.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .asr_confidence import (
    CONFIDENCE_SOURCES,
    EXTRA_CONFIDENCE_FIELDS,
    SeacoConfidenceCapture,
    source_confidence_fields,
)
from .r11_pvad_oracle import (
    E0_FITTING_FEATURE_SCHEMA,
    PVAD_FITTING_FEATURE_SCHEMA,
    JoinedPvadRow,
)
from .speaker_sequence import SPEAKER_SEQ_FIELDS

EXTRA_SPEAKER_RAW_FIELDS: tuple[str, ...] = tuple(f"spk_{name}" for name in SPEAKER_SEQ_FIELDS)
EXTRA_RAW_FIELDS: tuple[str, ...] = (
    *EXTRA_CONFIDENCE_FIELDS,
    *EXTRA_SPEAKER_RAW_FIELDS,
)


def _interleave_with_missing(fields: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for field in fields for name in (field, f"{field}_missing"))


EXTRA_FITTING_FEATURE_SCHEMA: tuple[str, ...] = _interleave_with_missing(EXTRA_RAW_FIELDS)
V3_FITTING_FEATURE_SCHEMA: tuple[str, ...] = (
    *PVAD_FITTING_FEATURE_SCHEMA,
    *E0_FITTING_FEATURE_SCHEMA,
    *EXTRA_FITTING_FEATURE_SCHEMA,
)


def schema_digest(schema: Sequence[str]) -> str:
    """Same digest convention as r12_calibrated_gate._schema_digest."""

    return hashlib.sha256(("\n".join(schema) + "\n").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Shared extractor (offline export, live engine, probe)
# ---------------------------------------------------------------------------

class ExtraFeatureExtractor:
    """Per-sample E4+E5 extraction bound to one SeACo model + one encoder.

    ``asr`` is the FunASR ``AutoModel`` wrapper (VAD segmentation, batching,
    punctuation merging) and the capture attaches to its inner SeACo module;
    decoding MUST go through the wrapper or the v2 text semantics are lost.
    """

    def __init__(self, asr: Any, encoder: Any) -> None:
        self.asr = asr
        self.capture = SeacoConfidenceCapture(asr.model)
        self.encoder = encoder

    @classmethod
    def build(cls, *, device: str = "cpu") -> "ExtraFeatureExtractor":
        """Load the canonical v2 SeACo model (VAD+punc on) and WeSpeaker."""

        from .speaker_score import build_wespeaker_encoder

        import torch

        from funasr import AutoModel

        asr = AutoModel(
            model=str(Path(__file__).resolve().parents[1] / "dataset" / "asr_seaco_paraformer"),
            device=device,
            disable_update=True,
            vad_model="fsmn-vad",
            punc_model="ct-punc",
        )
        encoder = build_wespeaker_encoder("chinese", torch.device(device))
        return cls(asr, encoder)

    def decode_with_confidence(
        self, wav: str | Path, *, hotword: str | None
    ) -> tuple[str, dict[str, float] | None]:
        """One v2-semantics decode returning (cleaned text, E4 profile|None)."""

        from scripts.run_funasr_asr import extract_text
        from .text import clean_asr_text

        self.capture.reset()
        kwargs: dict[str, Any] = {"input": str(wav), "batch_size_s": 300}
        if hotword:
            kwargs["hotword"] = hotword
        result = self.asr.generate(**kwargs)
        return clean_asr_text(extract_text(result), smart_cleanup=False), self.capture.harvest()

    def extract_row(
        self,
        *,
        wake_audio: str | Path,
        original_command_audio: str | Path,
        enhanced_command_audio: str | Path,
        assistant_hotword: str | None,
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Return the ``EXTRA_RAW_FIELDS`` dict plus decoded texts for one sample.

        The text map (``primary``/``energy``/``tse``) lets callers verify decode
        parity against canonical references — the capture must never perturb
        decoding, and this is the end-to-end proof.  Fields that cannot be
        produced (zero-token decode) are absent from the features; the cache
        join turns absence into a ``_missing`` flag.  Raises when a captured
        profile contains non-finite decoder statistics (fail-closed).
        """

        features: dict[str, float] = {}
        texts: dict[str, str] = {}
        routes = (
            ("primary", original_command_audio, None),
            ("energy", original_command_audio, assistant_hotword),
            ("tse", enhanced_command_audio, None),
        )
        for source, wav, hotword in routes:
            text, profile = self.decode_with_confidence(wav, hotword=hotword)
            texts[source] = text
            if profile is None:
                continue
            for name, value in profile.items():
                if not math.isfinite(value):
                    raise ValueError(f"non-finite confidence field {source}_{name}")
                features[f"{source}_{name}"] = value
        sequence = speaker_sequence_values(self.encoder, wake_audio, original_command_audio)
        features.update(sequence)
        return features, texts


def speaker_sequence_values(encoder: Any, wake_audio: str | Path, command_audio: str | Path) -> dict[str, float]:
    from .speaker_sequence import speaker_sequence_features

    return {
        f"spk_{name}": value
        for name, value in speaker_sequence_features(encoder, wake_audio, command_audio).items()
    }


def extra_fitting_values(features: Mapping[str, float]) -> dict[str, float]:
    """Expand raw extra features into the fitting schema with missing flags."""

    values: dict[str, float] = {}
    for name in EXTRA_RAW_FIELDS:
        raw = features.get(name)
        if raw is None:
            values[name] = 0.0
            values[f"{name}_missing"] = 1.0
            continue
        value = float(raw)
        if not math.isfinite(value):
            values[name] = 0.0
            values[f"{name}_missing"] = 1.0
        else:
            values[name] = value
            values[f"{name}_missing"] = 0.0
    return values


# ---------------------------------------------------------------------------
# Fail-closed three-file cache contract (mirrors the pVAD cache shape)
# ---------------------------------------------------------------------------

EXTRA_ARTIFACT_KIND = "r13_extra_feature_cache"
EXTRA_SCHEMA_VERSION = "v1"
EXTRA_FEATURES, EXTRA_MANIFEST, EXTRA_REPORT = (
    "extra_features.jsonl",
    "extra_manifest.json",
    "extra_report.md",
)


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _record_line(sample_id: str, features: Mapping[str, float]) -> str:
    return _canonical({"id": sample_id, "features": dict(features)})


def extra_identity_payload(model_identity: str, *, chunk_sec: float, max_chunks: int) -> dict[str, object]:
    """The extraction identity hashed into the cache manifest."""

    return {
        "model_identity": model_identity,
        "confidence_sources": list(CONFIDENCE_SOURCES),
        "speaker_chunk_sec": chunk_sec,
        "speaker_max_chunks": max_chunks,
    }


def load_extra_cache(root: str | Path) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Load and fully validate an extra cache package; returns records by id."""

    root = Path(root)
    manifest = json.loads((root / EXTRA_MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("artifact_kind") != EXTRA_ARTIFACT_KIND or manifest.get("schema_version") != EXTRA_SCHEMA_VERSION:
        raise ValueError("extra cache manifest kind/schema is invalid")
    if manifest.get("feature_schema") != list(EXTRA_RAW_FIELDS):
        raise ValueError("extra cache feature schema disagrees with this build")
    if manifest.get("feature_schema_sha256") != schema_digest(EXTRA_RAW_FIELDS):
        raise ValueError("extra cache feature schema digest disagrees")

    records: dict[str, dict[str, float]] = {}
    lines: list[str] = []
    for line in (root / EXTRA_FEATURES).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if set(record) != {"id", "features"}:
            raise ValueError("extra cache record must contain exactly id and features")
        sample_id = str(record["id"])
        if sample_id in records:
            raise ValueError(f"duplicate extra cache id {sample_id}")
        features = record["features"]
        unknown = set(features) - set(EXTRA_RAW_FIELDS)
        if unknown:
            raise ValueError(f"extra cache record {sample_id} has unknown fields: {sorted(unknown)}")
        for name, value in features.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"extra cache field {sample_id}/{name} is not a finite number")
        records[sample_id] = {str(key): float(value) for key, value in features.items()}
        lines.append(_record_line(sample_id, features))

    digest_text = "\n".join(lines) + "\n" if lines else ""
    if manifest.get("records_sha256") != hashlib.sha256(digest_text.encode("utf-8")).hexdigest():
        raise ValueError("extra cache records digest disagrees")
    per_id = {
        sample_id: hashlib.sha256(_record_line(sample_id, features).encode("utf-8")).hexdigest()
        for sample_id, features in records.items()
    }
    if manifest.get("per_id_record_sha256") != per_id:
        raise ValueError("extra cache per-id record digests disagree")

    coverage = manifest.get("coverage")
    if not isinstance(coverage, Mapping) or not isinstance(coverage.get("selected"), Mapping):
        raise ValueError("extra cache manifest coverage is invalid")
    selected = coverage["selected"]
    ids = selected.get("ids")
    if not isinstance(ids, list) or len(ids) != len(records) or set(ids) != set(records):
        raise ValueError("extra cache coverage disagrees with records")
    if selected.get("count") != len(ids) or selected.get("id_sha256") != hashlib.sha256(
        ("\n".join(str(i) for i in ids) + "\n").encode("utf-8")
    ).hexdigest():
        raise ValueError("extra cache coverage id digest disagrees")
    return records, manifest


def attach_extra_rows(
    joined: Sequence[JoinedPvadRow],
    records: Mapping[str, Mapping[str, float]],
) -> list[JoinedPvadRow]:
    """Return rows with ``extra`` populated under the fitting schema contract.

    Requires exact ID coverage with the joined rows (fail-closed); absent raw
    fields become explicit ``_missing`` flags via :func:`extra_fitting_values`.
    """

    joined_ids = {row.id for row in joined}
    if set(records) != joined_ids:
        missing = sorted(joined_ids - set(records))[:5]
        extra = sorted(set(records) - joined_ids)[:5]
        raise ValueError(
            f"extra cache ID coverage mismatch (missing {missing}, unexpected {extra})"
        )
    result: list[JoinedPvadRow] = []
    for row in joined:
        expanded = extra_fitting_values(records[row.id])
        result.append(
            JoinedPvadRow(
                id=row.id,
                group=row.group,
                target_present=row.target_present,
                pvad=row.pvad,
                e0=row.e0,
                source_digest=row.source_digest,
                extra=expanded,
            )
        )
    return result
