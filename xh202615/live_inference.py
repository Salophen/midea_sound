"""Single-utterance runtime that mirrors the offline R12 decision stack.

Deployment contract (organizer harness): ``load_model`` builds one engine from
an assets directory; ``infer_model`` turns one ``test.jsonl`` sample — wake
audio + wake text + command audio, no labels — into an output string where ""
means reject. Every stage reuses the *same* code objects as offline feature
generation so deployment cannot drift from training semantics:

* ASR candidates through FunASR (Seaco primary / assistant-hotword energy /
  SenseVoice fifth slot), plus optional Whisper large-v3-turbo for an adopted
  R15-B override; VAD+punctuation enabled exactly like canonical v2;
* TSE via :func:`scripts.run_tse_inference.run_inference` on a one-row input
  (enhancement, WeSpeaker cosines, presence score);
* pVAD features through :class:`xh202615.firered_pvad.FireRedPvadRuntime` with
  enrollment computed live from the wake clip;
* R3 temporal gate through the checkpoint's own probability provider;
* final accept/reject/route through
  :class:`xh202615.model_export.SubmissionBundle`.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .model_export import SubmissionBundle, load_submission_bundle, predict_texts
from .r10_selector import CandidateRow
from .r11_gate_oracle import build_gate_feature_matrix
from .r11_pvad_oracle import (
    E0_FITTING_FEATURE_SCHEMA,
    GATE_FEATURE_SCHEMA,
    JoinedPvadRow,
)
from .firered_pvad import FireRedModelPaths, FireRedPvadRuntime

WAKE_AUDIO_KEYS = ("唤醒音频", "wakeup_audio", "kws_path")
COMMAND_AUDIO_KEYS = ("识别音频", "command_audio", "cmd_path")
SAMPLE_RATE = 16000
_FUSION_MAX_LENGTH = 16   # matches select_best_asr_candidate CLI default
_SWITCH_MARGIN = 0.20     # source must beat primary by this margin to win
# Any one of these names in the bundled gate schema marks v3 (extra-family)
# semantics; the full extra schema is then sourced from r13_extra_features.
_EXTRA_SCHEMA_HINT = ("primary_top1_mean", "spk_wake_command_sim")


def _wake_path(sample: Mapping[str, Any]) -> Path:
    for key in WAKE_AUDIO_KEYS:
        value = sample.get(key)
        if isinstance(value, str) and value:
            return Path(value)
    raise ValueError(f"sample has no wake audio under {WAKE_AUDIO_KEYS}")


def _command_path(sample: Mapping[str, Any]) -> Path:
    for key in COMMAND_AUDIO_KEYS:
        value = sample.get(key)
        if isinstance(value, str) and value:
            return Path(value)
    raise ValueError(f"sample has no command audio under {COMMAND_AUDIO_KEYS}")


def _write_input_jsonl(path: Path, sample_id: str, wake: Path, command: Path, split: str) -> None:
    path.write_text(
        json.dumps(
            {
                "id": sample_id,
                "wakeup_audio": str(wake),
                "command_audio": str(command),
                "split": split,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


@dataclass(frozen=True)
class AssetLayout:
    """Filesystem layout below the engine's model root."""

    bundle: Path
    seaco_dir: Path
    tse_checkpoint: Path
    temporal_checkpoint: Path
    pvad_root: Path
    assistant_hotwords_file: Path | None = None
    whisper_checkpoint: Path | None = None
    vad_dir: Path | None = None
    punc_dir: Path | None = None
    sensevoice_dir: Path | None = None


def default_asset_layout(model_root: str | Path) -> AssetLayout:
    root = Path(model_root)
    hotwords = root / "hotwords" / "assistant.txt"
    return AssetLayout(
        bundle=root / "decision_bundle.pkl",
        seaco_dir=root / "asr_seaco_paraformer",
        tse_checkpoint=root / "tse_r7_joint" / "best.pt",
        temporal_checkpoint=root / "r3_temporal_head" / "best.pt",
        pvad_root=root / "FireRedChat-pvad",
        assistant_hotwords_file=hotwords if hotwords.is_file() else None,
        whisper_checkpoint=root / "whisper" / "large-v3-turbo.pt",
        vad_dir=root
        / "modelscope"
        / "models"
        / "iic--speech_fsmn_vad_zh-cn-16k-common-pytorch"
        / "snapshots"
        / "master",
        punc_dir=root
        / "modelscope"
        / "models"
        / "iic--punc_ct-transformer_cn-en-common-vocab471067-large"
        / "snapshots"
        / "master",
        sensevoice_dir=root
        / "modelscope"
        / "models"
        / "iic--SenseVoiceSmall"
        / "snapshots"
        / "master",
    )


class LiveInferenceEngine:
    """Holds every heavyweight object once; ``infer`` is stateless per call."""

    def __init__(
        self,
        model_root: str | Path,
        *,
        device: str = "cpu",
        layout: AssetLayout | None = None,
        scratch_root: str | Path | None = None,
    ) -> None:
        self.device = device
        self.layout = layout or default_asset_layout(model_root)
        self._scratch = Path(scratch_root or tempfile.mkdtemp(prefix="live-infer-"))
        self._scratch.mkdir(parents=True, exist_ok=True)

        self.bundle: SubmissionBundle = load_submission_bundle(self.layout.bundle)

        import torch

        torch_device = torch.device(device)
        self._torch_device = torch_device

        # --- ASR engines -------------------------------------------------
        from funasr import AutoModel

        hotword_text = ""
        if self.layout.assistant_hotwords_file is not None:
            hotword_text = self.layout.assistant_hotwords_file.read_text(encoding="utf-8").strip()

        # Canonical v2 decoding semantics: default FSMN-VAD + CT-PUNC are ON.
        vad_ref = (
            str(self.layout.vad_dir)
            if self.layout.vad_dir is not None and self.layout.vad_dir.is_dir()
            else "fsmn-vad"
        )
        punc_ref = (
            str(self.layout.punc_dir)
            if self.layout.punc_dir is not None and self.layout.punc_dir.is_dir()
            else "ct-punc"
        )
        self.seaco = AutoModel(
            model=str(self.layout.seaco_dir), device=device,
            vad_model=vad_ref, punc_model=punc_ref,
            disable_update=True,
        )
        self.seaco_hotword_text = hotword_text

        # R13 (v3 gate semantics): attach the read-only decoder-confidence
        # capture only when the bundled gate schema actually consumes extra
        # features, so v2 bundles keep byte-identical v2 behaviour.
        from .asr_confidence import SeacoConfidenceCapture

        self._extra_schema_names = frozenset(self.bundle.gate.feature_schema).intersection(
            _EXTRA_SCHEMA_HINT
        )
        self.confidence_capture = (
            SeacoConfidenceCapture(self.seaco.model) if self._extra_schema_names else None
        )

        sensevoice_ref = (
            str(self.layout.sensevoice_dir)
            if self.layout.sensevoice_dir is not None
            and self.layout.sensevoice_dir.is_dir()
            else "iic/SenseVoiceSmall"
        )
        self.sensevoice = AutoModel(
            model=sensevoice_ref, device=device, disable_update=True,
            vad_model=vad_ref, punc_model=punc_ref,
            trust_remote_code=True,
        )

        # R15-B only: the adopted bundle explicitly carries a selective
        # override model.  A corresponding local Whisper checkpoint is then a
        # required, offline asset; five-way bundles do not import/load it.
        self.whisper = None
        if getattr(self.bundle, "whisper_override", None) is not None:
            checkpoint = self.layout.whisper_checkpoint
            if checkpoint is None or not checkpoint.is_file():
                raise ValueError(
                    "R15-B bundle requires model/whisper/large-v3-turbo.pt"
                )
            import whisper

            self.whisper = whisper.load_model(str(checkpoint), device=device)

        # Frozen WeSpeaker encoder shared by TSE cosines (matches offline run).
        from scripts.run_tse_inference import build_wespeaker_encoder

        self.tse_speaker_encoder = build_wespeaker_encoder("chinese", torch_device)
        cache_dir = self._scratch / "tse_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._tse_cache_path = cache_dir / "enrollment.pt"

        # --- pVAD ---------------------------------------------------------
        paths = FireRedModelPaths(
            root=self.layout.pvad_root,
            pvad_onnx=self.layout.pvad_root / "pvad.onnx",
            ecapa_root=self.layout.pvad_root / "spkrec-ecapa-voxceleb",
            manifest=self.layout.pvad_root / "model_manifest.json",
        )
        from .firered_pvad import PvadRuntimeConfig

        self.pvad_runtime = FireRedPvadRuntime(
            model_paths=paths,
            config=PvadRuntimeConfig(ecapa_device=device),
        )

        # --- TSE (official batch runner on one-row inputs) -----------------
        from scripts.run_tse_inference import load_checkpoint as tse_load_checkpoint

        self.tse_model = tse_load_checkpoint(self.layout.tse_checkpoint, torch_device)

        # --- R3 temporal probability provider ------------------------------
        from scripts.run_temporal_head_inference import _model_probability_provider

        self.temporal_threshold, self.temporal_probability_for = _model_probability_provider(
            self.layout.temporal_checkpoint, device
        )

    # ------------------------------------------------------------------
    def _scratch_dir_for(self, sample_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in sample_id)[:80] or "sample"
        path = self._scratch / safe
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _decode_seaco(self, wav: Path, *, hotword: str | None) -> tuple[str, dict[str, float] | None]:
        """One v2-semantics decode; also returns the E4 profile when attached."""

        kwargs = {"input": str(wav), "batch_size_s": 300}
        if hotword:
            kwargs["hotword"] = hotword
        capture = self.confidence_capture
        if capture is None:
            result = self.seaco.generate(**kwargs)
            return self._extract_text(result), None
        capture.reset()
        result = self.seaco.generate(**kwargs)
        return self._extract_text(result), capture.harvest()

    @staticmethod
    def _extract_text(result: object) -> str:
        items = result if isinstance(result, list) else [result]
        for item in items:
            text = item.get("text") if isinstance(item, dict) else None
            if text:
                return str(text)
        return ""

    def _fusion_text(self, primary: str, energy: str) -> str:
        """Same ranking rule as scripts/select_best_asr_candidate (no speaker priors)."""
        from scripts.select_best_asr_candidate import score_text

        priority = ["primary", "energy"]
        scored = [
            (score_text(primary, "primary", {}, priority, _FUSION_MAX_LENGTH), primary),
            (score_text(energy, "energy", {}, priority, _FUSION_MAX_LENGTH), energy),
        ]
        ranked = sorted(scored, key=lambda item: item[0][0], reverse=True)
        best_score, best_text = ranked[0]
        primary_score = scored[0][0][0]
        if ranked[0][1] != primary and best_score[0] >= primary_score + _SWITCH_MARGIN:
            return best_text
        return primary

    def _tse_features(self, sample_id: str, wake: Path, command: Path, workdir: Path):
        """One-row pass through the official TSE runner; returns features+audio map."""
        from scripts.run_tse_inference import (
            InputRow,
            parse_input_row,
            run_inference as tse_run_inference,
        )

        row = parse_input_row(
            {
                "id": sample_id,
                "wakeup_audio": str(wake),
                "command_audio": str(command),
                "split": "",
            },
            base_dir=Path("/"),
            default_split="",
        )
        assert isinstance(row, InputRow)
        out_map = workdir / "tse_map.jsonl"
        out_root = workdir / "tse_audio"
        # Per-sample enrollment cache: the upstream loader returns any prior
        # valid payload wholesale and would silently miss a new wake path.
        embedding_cache = workdir / "tse_enrollment.pt"
        tse_run_inference(
            [row],
            checkpoint=str(self.layout.tse_checkpoint),
            output_root=out_root,
            output_map=out_map,
            embedding_cache=embedding_cache,
            device=self.device,
            model_name="chinese",
            resume=True,
            on_error="raise",
            speaker_encoder=self.tse_speaker_encoder,
        )
        record_line = out_map.read_text(encoding="utf-8").strip().splitlines()[0]
        record = json.loads(record_line)
        failure = record.get("error")
        if failure:
            # Successful rows carry an empty-string sentinel; only a real
            # message marks an actual enhancement failure.
            raise ValueError(f"TSE failed for {sample_id}: {failure}")
        return row, record

    def infer(self, sample: Mapping[str, Any]) -> str:
        """Return recognition text, or "" when the gate rejects."""
        sample_id = str(sample.get("id", "live"))
        wake = _wake_path(sample).resolve()
        command = _command_path(sample).resolve()
        workdir = self._scratch_dir_for(sample_id)

        primary_text, primary_profile = self._decode_seaco(command, hotword=None)

        tse_input_row, tse_map_row = self._tse_features(sample_id, wake, command, workdir)
        enhanced_audio = Path(str(tse_map_row["enhanced_command_audio"]))
        audio_features: dict[str, float] = {
            "presence_score": float(tse_map_row.get("presence_score", math.nan)),
            "enhanced_cosine": float(tse_map_row.get("enhanced_cosine", math.nan)),
            "mixture_cosine": float(tse_map_row.get("mixture_cosine", math.nan)),
            "max_cosine": float(tse_map_row.get("max_cosine", math.nan)),
            "latency_ms": float(tse_map_row.get("latency_ms", math.nan)),
        }
        try:
            import wave as wave_mod

            with wave_mod.open(str(command), "rb") as handle:
                audio_features["cmd_duration_sec"] = handle.getnframes() / float(
                    handle.getframerate()
                )
        except OSError:
            audio_features["cmd_duration_sec"] = math.nan
        audio_features["cmd_rms"] = math.nan

        energy_text, energy_profile = self._decode_seaco(command, hotword=self.seaco_hotword_text or None)
        tse_text, tse_profile = self._decode_seaco(enhanced_audio, hotword=None)
        sensevoice_text = self.sensevoice.generate(
            input=str(command), batch_size_s=300
        )
        sv_items = sensevoice_text if isinstance(sensevoice_text, list) else [sensevoice_text]
        sv_text = ""
        for item in sv_items:
            text = item.get("text") if isinstance(item, dict) else None
            if text:
                sv_text = str(text)
                break

        whisper_text = ""
        if self.whisper is not None:
            from scripts.r15_whisper_probe import SIMPLIFIED_PROMPT, _load_wav_16k_mono

            whisper_result = self.whisper.transcribe(
                _load_wav_16k_mono(command),
                language="zh",
                task="transcribe",
                condition_on_previous_text=False,
                initial_prompt=SIMPLIFIED_PROMPT,
                fp16=False,
                verbose=False,
            )
            whisper_text = str(whisper_result.get("text", "")).strip()

        fusion_text = self._fusion_text(primary_text, energy_text)
        temporal_probability = float(self.temporal_probability_for(tse_input_row))
        r3_text = fusion_text if temporal_probability >= self.temporal_threshold else ""

        pvad_values = self.pvad_runtime.extract(sample_id, wake, command).values

        # R13 extra family (E4 confidence + E5 wake-command speaker sequence),
        # mirroring the offline exporter exactly; the E5 encoder is the same
        # frozen WeSpeaker instance TSE already holds, so no new weights.
        extra: dict[str, float] = {}
        if self.confidence_capture is not None:
            from .r13_extra_features import extra_fitting_values
            from .r13_extra_features import speaker_sequence_values

            raw_extra: dict[str, float] = {}
            for source, profile in (
                ("primary", primary_profile),
                ("energy", energy_profile),
                ("tse", tse_profile),
            ):
                if profile is None:
                    continue
                for name, value in profile.items():
                    raw_extra[f"{source}_{name}"] = value
            raw_extra.update(
                speaker_sequence_values(self.tse_speaker_encoder, wake, command)
            )
            extra = extra_fitting_values(raw_extra)

        e0_full = dict(zip(GATE_FEATURE_SCHEMA, build_gate_feature_matrix([
            CandidateRow(
                id=sample_id, split="", label=None,
                r3_text=r3_text, primary_text=primary_text,
                energy_text=energy_text, tse_text=tse_text,
                sensevoice_text=sv_text,
                whisper_text=whisper_text,
                audio_features=audio_features,
                original_command_audio=None,
                source_digest="live",
                dedup_sources={},
            )
        ])[0].tolist()))
        e0 = {name: e0_full[name] for name in E0_FITTING_FEATURE_SCHEMA}

        row = CandidateRow(
            id=sample_id, split="", label=None,
            r3_text=r3_text, primary_text=primary_text,
            energy_text=energy_text, tse_text=tse_text,
            sensevoice_text=sv_text,
            whisper_text=whisper_text,
            audio_features=audio_features,
            original_command_audio=None,
            source_digest="live",
            dedup_sources={},
        )
        joined = JoinedPvadRow(
            id=row.id, group="live", target_present=1,
            pvad=dict(pvad_values), e0=e0, source_digest="live",
            extra=extra,
        )
        trace = {
            "primary": primary_text,
            "energy": energy_text,
            "tse_asr": tse_text,
            "sensevoice": sv_text,
            "whisper": whisper_text,
            "fusion": fusion_text,
            "r3_prob": temporal_probability,
            "r3_threshold": self.temporal_threshold,
            "presence_score": audio_features["presence_score"],
            "max_cosine": audio_features["max_cosine"],
            "gate_score": None,
            "route": None,
            "accepted": None,
            "extra_features": dict(extra) if extra else None,
        }
        from xh202615.r12_text_presence import predict_text_presence
        from xh202615.r12_candidate_router import predict_router_actions as _pra
        incumbent_route = _pra(self.bundle.router, [row], [joined])[0]
        route = incumbent_route
        whisper_gain = None
        if getattr(self.bundle, "whisper_override", None) is not None:
            from xh202615.r15_whisper_override import (
                apply_whisper_override,
                predict_whisper_gain,
            )

            predicted = predict_whisper_gain(
                self.bundle.whisper_override, [row], [joined], [incumbent_route]
            )
            whisper_gain = float(predicted[0])
            route = apply_whisper_override(
                [incumbent_route],
                predicted,
                [row],
                margin=float(self.bundle.whisper_override_margin),
            )[0]
        from xh202615.r12_calibrated_gate import (
            _build_matrix as _bm,
            _validation_base_scores as _vbs,
            _validation_calibrated_scores as _vcs,
            BASE_MODELS as _BM,
        )
        X = _bm([joined], self.bundle.gate.feature_schema)
        cal = _vcs(self.bundle.gate, _vbs(self.bundle.gate, X))
        fw = float(self.bundle.selection.selected_blend_weight)
        ts_arr = predict_text_presence(self.bundle.text, [row])
        score = (1.0 - fw) * cal[_BM[1]] + fw * ts_arr
        trace["gate_score"] = float(score[0])
        trace["route"] = route
        trace["incumbent_route"] = incumbent_route
        trace["whisper_predicted_gain"] = whisper_gain
        trace["text_presence"] = float(ts_arr[0])
        accepted = bool(score[0] >= (self.bundle.selection.threshold
                                     if not isinstance(self.bundle.selection.threshold, str) else -1))
        trace["accepted"] = accepted
        self.last_trace = trace
        outputs = predict_texts(self.bundle, [row], [joined])
        return outputs[0]
