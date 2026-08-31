"""Tests for the read-only SeACo decoder-confidence capture (R13 E4)."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from xh202615.asr_confidence import (
    CONFIDENCE_PROFILE_FIELDS,
    DECODER_CONFIDENCE_FIELDS,
    EXTRA_CONFIDENCE_FIELDS,
    SeacoConfidenceCapture,
    aggregate_cif_alphas,
    aggregate_decoder_distribution,
    source_confidence_fields,
)

VOCAB = 8


class _FakeSeaco:
    """Minimal SeACo-Paraformer stand-in exposing the three hooked methods."""

    def __init__(self) -> None:
        self.predictor_calls = 0
        self.decode_calls = 0
        self.timestamp_calls = 0
        self.last_decode_return = None

    def calc_predictor(self, encoder_out, encoder_out_lens):
        self.predictor_calls += 1
        batch = encoder_out.shape[0]
        token_num = torch.tensor([[2.4], [0.3]], dtype=torch.float64)[:batch]
        return (
            torch.zeros(batch, 3, 4, dtype=torch.float64),
            token_num,
            torch.zeros(batch, 5, dtype=torch.float64),
            torch.zeros(batch, 5, dtype=torch.float64),
        )

    def _seaco_decode_with_ASF(self, encoder_out, encoder_out_lens, embeds, token_len, hw_list=None):
        self.decode_calls += 1
        batch = encoder_out.shape[0]
        rows = torch.full((batch, 4, VOCAB), -100.0, dtype=torch.float64)
        rows[:, 0, :] = torch.log_softmax(
            torch.tensor([2.0, 1.0, 0.0] + [-1.0] * (VOCAB - 3)), dim=-1
        )
        rows[:, 1, :] = torch.log_softmax(
            torch.tensor([0.2, 0.1, 0.0] + [-0.1] * (VOCAB - 3)), dim=-1
        )
        self.last_decode_return = rows
        return rows

    def calc_predictor_timestamp(self, encoder_out, encoder_out_lens, token_num):
        self.timestamp_calls += 1
        batch = encoder_out.shape[0]
        alphas = torch.zeros(batch, 15, dtype=torch.float64)  # official slice is lens*3
        alphas[0, :4] = torch.tensor([0.2, 0.6, 0.4, 0.8], dtype=torch.float64)
        peaks = torch.zeros(batch, 15, dtype=torch.float64)
        peaks[0, 1] = 1.0
        peaks[0, 3] = 1.0
        return peaks, peaks, alphas, peaks


def _run_decode(model: _FakeSeaco, batch: int = 1) -> None:
    """Drive one official-shaped decode through the wrapped instance methods."""

    encoder_out = torch.zeros(batch, 5, 3, dtype=torch.float64)
    lengths = torch.full((batch,), 5, dtype=torch.long)
    outs = model.calc_predictor(encoder_out, lengths)
    model._seaco_decode_with_ASF(encoder_out, None, None, None)
    model.calc_predictor_timestamp(encoder_out, lengths, outs[1].round().long())


class CaptureTestCase(unittest.TestCase):
    def test_wrapper_passes_through_and_restorable(self):
        model = _FakeSeaco()
        originals = (model.calc_predictor, model._seaco_decode_with_ASF)
        capture = SeacoConfidenceCapture(model)
        _run_decode(model, batch=2)
        # The caller receives the original decode tensor; the recorded slice is
        # exactly the official [:round(pre_token_length)] rows (read-only sideband).
        self.assertTrue(
            np.array_equal(capture._logprob_slices[0], model.last_decode_return[0, :2, :].numpy())
        )
        self.assertEqual(model.predictor_calls, 1)
        self.assertEqual(model.decode_calls, 1)
        self.assertEqual(model.timestamp_calls, 1)
        capture.uninstall()
        self.assertEqual(model.calc_predictor, originals[0])
        self.assertEqual(model._seaco_decode_with_ASF, originals[1])
        # Uninstalled model still works.
        model.calc_predictor(torch.zeros(1, 5, 3), torch.tensor([5]))
        self.assertEqual(model.predictor_calls, 2)

    def test_harvest_accumulates_across_vad_segments(self):
        """With VAD on, one generate() decodes several segments in sequence."""

        model = _FakeSeaco()
        capture = SeacoConfidenceCapture(model)
        _run_decode(model)
        _run_decode(model)
        fields = capture.harvest()
        # two segments x 2 consumed rows each
        self.assertEqual(fields["token_count"], 4.0)
        self.assertAlmostEqual(fields["alpha_mean"], 2.0 / 15, places=12)

    def test_capture_without_timestamp_method(self):
        class _NoTimestamp(_FakeSeaco):
            # Class-attribute None reads as "method absent" to the capture.
            calc_predictor_timestamp = None  # type: ignore[assignment]

        model = _NoTimestamp()
        capture = SeacoConfidenceCapture(model)
        encoder_out = torch.zeros(1, 5, 3, dtype=torch.float64)
        model.calc_predictor(encoder_out, torch.tensor([5]))
        model._seaco_decode_with_ASF(encoder_out, None, None, None)
        fields = capture.harvest()
        self.assertIsNotNone(fields)
        self.assertTrue(math.isnan(fields["alpha_mean"]))
        self.assertFalse(math.isnan(fields["top1_mean"]))

    def test_harvest_slices_like_official_round(self):
        """token_num 2.4 -> official round().long() -> 2 rows; 0.3 -> 0 -> skip."""

        model = _FakeSeaco()
        capture = SeacoConfidenceCapture(model)
        _run_decode(model, batch=2)
        fields = capture.harvest()
        self.assertEqual(fields["token_count"], 2.0)

    def test_reset_clears_capture(self):
        model = _FakeSeaco()
        capture = SeacoConfidenceCapture(model)
        _run_decode(model)
        self.assertTrue(capture.captured)
        capture.reset()
        self.assertFalse(capture.captured)
        self.assertIsNone(capture.harvest())

    def test_harvest_none_before_any_decode(self):
        capture = SeacoConfidenceCapture(_FakeSeaco())
        self.assertIsNone(capture.harvest())

    def test_harvest_fails_closed_on_nonfinite(self):
        model = _FakeSeaco()
        capture = SeacoConfidenceCapture(model)
        _run_decode(model)
        capture._logprob_slices[0][0, 0] = float("inf")
        with self.assertRaises(ValueError):
            capture.harvest()

    def test_harvest_schema_complete(self):
        model = _FakeSeaco()
        capture = SeacoConfidenceCapture(model)
        _run_decode(model)
        fields = capture.harvest()
        self.assertEqual(set(fields), set(CONFIDENCE_PROFILE_FIELDS))
        for name, value in fields.items():
            self.assertIsInstance(value, float)
            if name not in ("alpha_mean", "alpha_max", "alpha_sharpness"):
                self.assertTrue(math.isfinite(value), name)
        self.assertAlmostEqual(fields["alpha_mean"], 2.0 / 15, places=12)
        self.assertAlmostEqual(fields["alpha_max"], 0.8, places=12)
        self.assertAlmostEqual(fields["alpha_sharpness"], 0.8 / 2.0, places=12)

    def test_rejects_model_without_seaco_methods(self):
        with self.assertRaises(ValueError):
            SeacoConfidenceCapture(object())


class AggregationTestCase(unittest.TestCase):
    def test_decoder_distribution_matches_hand_computation(self):
        log_probs = np.log(np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]]))
        fields = aggregate_decoder_distribution(log_probs)
        self.assertAlmostEqual(fields["top1_mean"], (0.7 + 0.4) / 2, places=12)
        self.assertAlmostEqual(fields["top1_min"], 0.4, places=12)
        self.assertAlmostEqual(fields["margin_mean"], (0.5 + 0.05) / 2, places=12)
        self.assertAlmostEqual(fields["margin_min"], 0.05, places=12)
        self.assertAlmostEqual(fields["margin_p05"], float(np.quantile([0.5, 0.05], 0.05)), places=12)
        ent0 = -(0.7 * math.log(0.7) + 0.2 * math.log(0.2) + 0.1 * math.log(0.1))
        ent1 = -(0.4 * math.log(0.4) + 0.35 * math.log(0.35) + 0.25 * math.log(0.25))
        self.assertAlmostEqual(fields["entropy_mean"], (ent0 + ent1) / 2, places=12)
        self.assertAlmostEqual(fields["entropy_max"], ent1, places=12)
        self.assertAlmostEqual(
            fields["norm_logprob_sum"], (math.log(0.7) + math.log(0.4)) / 2, places=12
        )
        self.assertEqual(fields["token_count"], 2.0)
        # second position has top1 = 0.4 < 0.5
        self.assertAlmostEqual(fields["low_conf_ratio"], 0.5, places=12)

    def test_decoder_distribution_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            aggregate_decoder_distribution(np.array([[float("nan"), 0.5]]))
        # single-token vocab (V=1) has no margin
        with self.assertRaises(ValueError):
            aggregate_decoder_distribution(np.array([[0.5], [0.5]]))

    def test_cif_alphas_math(self):
        alphas = np.array([0.2, 0.6, 0.2])
        fields = aggregate_cif_alphas(alphas)
        self.assertAlmostEqual(fields["alpha_mean"], 1.0 / 3, places=12)
        self.assertAlmostEqual(fields["alpha_max"], 0.6, places=12)
        self.assertAlmostEqual(fields["alpha_sharpness"], 0.6, places=12)

    def test_cif_alphas_rejects_zero_mass(self):
        with self.assertRaises(ValueError):
            aggregate_cif_alphas(np.zeros(4))

    def test_source_field_naming(self):
        fields = source_confidence_fields("primary")
        self.assertIn("primary_top1_mean", fields)
        self.assertIn("primary_alpha_sharpness", fields)
        self.assertEqual(len(fields), len(CONFIDENCE_PROFILE_FIELDS))
        self.assertIn("energy_top1_mean", EXTRA_CONFIDENCE_FIELDS)
        self.assertEqual(len(EXTRA_CONFIDENCE_FIELDS), len(CONFIDENCE_PROFILE_FIELDS) * 3)
        self.assertEqual(
            set(DECODER_CONFIDENCE_FIELDS) | {"alpha_mean", "alpha_max", "alpha_sharpness"},
            set(CONFIDENCE_PROFILE_FIELDS),
        )


if __name__ == "__main__":
    unittest.main()
