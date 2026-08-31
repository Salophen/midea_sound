"""Tests for wake-command speaker-similarity sequence features (R13 E5)."""

from __future__ import annotations

import math
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch

from xh202615.speaker_score import SAMPLE_RATE
from xh202615.speaker_sequence import (
    SPEAKER_SEQ_FIELDS,
    _chunk_spans,
    _ols_slope,
    speaker_sequence_features,
)


class _QueueEncoder:
    """Pops queued embeddings in embed order (wake, command, chunks...)."""

    def __init__(self, embeddings: list[np.ndarray]) -> None:
        self._queue = [np.asarray(v, dtype=np.float64) for v in embeddings]
        self.embedded_lengths: list[int] = []

    def embed_path(self, path) -> np.ndarray:
        import soundfile as sf

        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
        assert int(rate) == SAMPLE_RATE
        return self.embed_audio(audio.mean(axis=1))

    def embed_audio(self, audio) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.embedded_lengths.append(int(audio.size))
        if not self._queue:
            raise AssertionError("more embed calls than queued embeddings")
        return self._queue.pop(0)

    def embed_tensor(self, waveform: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise AssertionError("sequence features must not use embed_tensor")


def _write_wav(path: Path, n_samples: int) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(b"\x00\x00" * n_samples)


class SpanTestCase(unittest.TestCase):
    def test_equal_spans_fold_tail(self):
        spans = _chunk_spans(int(2.5 * SAMPLE_RATE), chunk_sec=1.0, max_chunks=8, min_chunk_sec=0.25)
        self.assertEqual(len(spans), 3)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], int(2.5 * SAMPLE_RATE))
        lengths = {stop - start for start, stop in spans}
        self.assertTrue(max(lengths) - min(lengths) <= 1)

    def test_long_audio_capped_at_max_chunks(self):
        spans = _chunk_spans(int(30 * SAMPLE_RATE), chunk_sec=1.0, max_chunks=8, min_chunk_sec=0.25)
        self.assertEqual(len(spans), 8)

    def test_short_audio_collapses_to_one_chunk(self):
        spans = _chunk_spans(int(0.4 * SAMPLE_RATE), chunk_sec=1.0, max_chunks=8, min_chunk_sec=0.25)
        self.assertEqual(len(spans), 1)

    def test_rejects_invalid_arguments(self):
        with self.assertRaises(ValueError):
            _chunk_spans(16000, chunk_sec=0.0, max_chunks=8, min_chunk_sec=0.25)
        with self.assertRaises(ValueError):
            _chunk_spans(16000, chunk_sec=1.0, max_chunks=0, min_chunk_sec=0.25)


class SlopeTestCase(unittest.TestCase):
    def test_perfect_ramp(self):
        self.assertAlmostEqual(_ols_slope(np.array([0.1, 0.3, 0.5])), 0.2, places=12)

    def test_constant_is_zero(self):
        self.assertEqual(_ols_slope(np.array([0.4, 0.4, 0.4])), 0.0)

    def test_single_value_is_zero(self):
        self.assertEqual(_ols_slope(np.array([0.7])), 0.0)


class FeaturesTestCase(unittest.TestCase):
    def test_features_match_scripted_similarities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 2.4 s command / 1 s chunks -> exactly three 0.8 s... no: three
            # equal 12800-sample spans via linspace (divisible length).
            wake_len = int(1.0 * SAMPLE_RATE)
            cmd_len = int(2.4 * SAMPLE_RATE)
            wake_file = root / "wake.wav"
            cmd_file = root / "cmd.wav"
            _write_wav(wake_file, wake_len)
            _write_wav(cmd_file, cmd_len)
            encoder = _QueueEncoder(
                [
                    np.array([1.0, 0.0]),  # wake embedding
                    np.array([1.0, 0.0]),  # full command embedding
                    np.array([0.9, math.sqrt(1 - 0.81)]),  # chunk 1 -> cos 0.9
                    np.array([0.5, math.sqrt(1 - 0.25)]),  # chunk 2 -> cos 0.5
                    np.array([0.1, math.sqrt(1 - 0.01)]),  # chunk 3 -> cos 0.1
                ]
            )
            fields = speaker_sequence_features(encoder, wake_file, cmd_file)
            self.assertEqual(len(encoder.embedded_lengths), 5)
            self.assertEqual(encoder.embedded_lengths[0], wake_len)
            self.assertEqual(encoder.embedded_lengths[1], cmd_len)

        self.assertEqual(set(fields), set(SPEAKER_SEQ_FIELDS))
        self.assertAlmostEqual(fields["wake_command_sim"], 1.0, places=12)
        self.assertAlmostEqual(fields["n_chunks"], 3.0, places=12)
        sims = np.array([0.9, 0.5, 0.1])
        self.assertAlmostEqual(fields["chunk_sim_mean"], sims.mean(), places=6)
        self.assertAlmostEqual(fields["chunk_sim_std"], sims.std(), places=6)
        self.assertAlmostEqual(fields["chunk_sim_min"], 0.1, places=6)
        self.assertAlmostEqual(fields["chunk_sim_max"], 0.9, places=6)
        self.assertAlmostEqual(fields["chunk_sim_slope"], -0.4, places=6)
        # top_k = min(3, 3) covers every chunk, so topk mean equals plain mean.
        self.assertAlmostEqual(fields["chunk_sim_topk_mean"], sims.mean(), places=6)

    def test_single_chunk_has_zero_slope_and_topk_equals_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wake_len = int(0.5 * SAMPLE_RATE)
            cmd_len = int(0.6 * SAMPLE_RATE)
            wake_file = root / "wake.wav"
            cmd_file = root / "cmd.wav"
            _write_wav(wake_file, wake_len)
            _write_wav(cmd_file, cmd_len)
            encoder = _QueueEncoder(
                [
                    np.array([0.0, 1.0]),  # wake
                    np.array([0.6, 0.8]),  # full command
                    np.array([0.6, 0.8]),  # single chunk
                ]
            )
            fields = speaker_sequence_features(encoder, wake_file, cmd_file)

        self.assertEqual(fields["n_chunks"], 1.0)
        self.assertEqual(fields["chunk_sim_slope"], 0.0)
        self.assertAlmostEqual(fields["chunk_sim_topk_mean"], fields["chunk_sim_mean"], places=12)


if __name__ == "__main__":
    unittest.main()
