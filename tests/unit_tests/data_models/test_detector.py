import unittest
import warnings
from typing import Tuple
from unittest import mock

import numpy as np

import remodnav

from peyes import TrialEdgeNaNError, UnsupportedSamplingRateError
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._DataModels.Detector import (
    IVTDetector, IVVTDetector, IDTDetector, IDVTDetector, EngbertDetector, NHDetector, REMoDNaVDetector,
)
from peyes._utils.pixel_utils import pixels_to_visual_angle, visual_angle_to_pixels
from peyes._utils.vector_utils import get_chunk_indices

_VIEWER_DISTANCE_CM = 60.0
_PIXEL_SIZE_CM = 0.03
_SAMPLING_RATE_HZ = 500.0
_DT_MS = 1000.0 / _SAMPLING_RATE_HZ
_REAL_VIEWER_DISTANCE_CM = 67.0
_REAL_PIXEL_SIZE_CM = 0.037824


def _velocity_threshold_to_px(threshold_deg: float) -> float:
    return threshold_deg / pixels_to_visual_angle(1, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM, False)


def _make_constant_velocity_trial(velocity_px_per_s: float, n: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Every interior sample moves at exactly `velocity_px_per_s` (500Hz), so _detect_impl labels them uniformly. """
    t = np.arange(n) * _DT_MS
    x = 500.0 + velocity_px_per_s * (_DT_MS / 1000.0) * np.arange(n)
    return t, x, np.full(n, 500.0)


def _borderline_velocity(threshold_deg: float) -> float:
    """ A px/s speed between the old (spatial-extent) and the linear threshold, at real Lund2013 geometry. """
    old = visual_angle_to_pixels(threshold_deg, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM, False)
    new = _velocity_threshold_to_px(threshold_deg)
    assert old > new, "test assumption: the spatial-extent conversion over-estimates the px/s threshold"
    return (old + new) / 2


def _deg_to_px(deg: float) -> float:
    return visual_angle_to_pixels(deg, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)


def _make_trial(
        fixation_samples: int = 150, saccade_amplitude_deg: float = 10.0, num_saccades: int = 1,
        saccade_samples: int = 6,
):
    """
    Builds a synthetic trial: `fixation_samples` stationary samples, then (for each saccade) a ramp spread
    over `saccade_samples` samples covering `saccade_amplitude_deg` degrees total, then another
    `fixation_samples` stationary samples. Each ramp sample moves ~1.67deg in 2ms (~830deg/s) - unambiguously
    a saccade under every detector's default thresholds (all well under 1000deg/s) and unambiguously a large
    dispersion jump for IDT/IDVT - and, critically, sustained over enough samples to survive every detector's
    min_event_duration short-chunk filtering (a single-sample step is a 1-sample "event", shorter than any
    reasonable minimum, and gets silently reset to UNDEFINED before it can be asserted on).
    """
    n = fixation_samples * (num_saccades + 1) + num_saccades * saccade_samples
    t = np.arange(n) * _DT_MS
    x = np.full(n, 500.0)
    y = np.full(n, 500.0)
    jump_px = _deg_to_px(saccade_amplitude_deg)
    ramp = np.linspace(0, jump_px, saccade_samples + 1)[1:]
    idx = fixation_samples
    for _ in range(num_saccades):
        x[idx:idx + saccade_samples] += ramp
        x[idx + saccade_samples:] += jump_px
        idx += fixation_samples + saccade_samples
    return t, x, y


def _make_trial_at_rate(sr: float, num_saccades: int = 20, seed: int = 0, pso_overshoot_deg: float = 0.0):
    """
    Seeded trial sampled at `sr` Hz: `num_saccades` minimum-jerk saccades (2-12 degrees, main-sequence durations)
    separated by 150-400 ms fixations, with 0.02 deg RMS gaze noise. A positive `pso_overshoot_deg` adds a 20 ms
    glissade (overshoot and return) after each saccade, which gives NHDetector a PSO.
    """
    rng = np.random.default_rng(seed)
    dt = 1000.0 / sr
    xs, current = [], 0.0
    for _ in range(num_saccades):
        xs += [current] * int(rng.integers(int(150 / dt), int(400 / dt)))
        amplitude = rng.uniform(2, 12)
        n_samples = max(2, int(round((20 + 2.2 * amplitude) / dt)))
        tau = np.arange(1, n_samples + 1) / n_samples
        xs += list(current + amplitude * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5))
        current += amplitude
        if pso_overshoot_deg > 0:
            k = np.arange(1, int(round(20 / dt)) + 1)
            xs += list(current + pso_overshoot_deg * np.sin(np.pi * k / len(k)))
    xs += [current] * int(300 / dt)
    x = 500.0 + _deg_to_px(1.0) * np.array(xs)
    x, y = _add_gaze_noise(x, np.full(len(x), 500.0), seed)
    return np.arange(len(x)) * dt, x, y


def _add_gaze_noise(x: np.ndarray, y: np.ndarray, seed: int = 0, rms_deg: float = 0.02):
    """ Adds seeded Gaussian gaze noise of `rms_deg` degrees RMS (a typical eye-tracker precision), in px. """
    rng = np.random.default_rng(seed)
    sigma_px = _deg_to_px(rms_deg)
    return x + rng.normal(0, sigma_px, size=x.shape), y + rng.normal(0, sigma_px, size=y.shape)


def _label_runs(labels):
    """Collapses a label sequence into (label, count) runs, e.g. [FIX,FIX,SAC,FIX] -> [(FIX,2),(SAC,1),(FIX,1)]."""
    runs = []
    for label in labels:
        if runs and runs[-1][0] == label:
            runs[-1] = (label, runs[-1][1] + 1)
        else:
            runs.append((label, 1))
    return runs


class TestBaseDetectorPipeline(unittest.TestCase):
    """Shared BaseDetector.detect() pipeline behavior, exercised via IVT as the simplest concrete subclass."""

    def test_rejects_non_positive_min_event_duration(self):
        self.assertRaises(ValueError, IVTDetector, missing_value=np.nan, min_event_duration=0, pad_blinks_ms=0)
        self.assertRaises(ValueError, IVTDetector, missing_value=np.nan, min_event_duration=-1, pad_blinks_ms=0)

    def test_rejects_negative_pad_blinks_ms(self):
        self.assertRaises(ValueError, IVTDetector, missing_value=np.nan, min_event_duration=4, pad_blinks_ms=-1)

    def test_rejects_non_positive_viewer_distance_or_pixel_size(self):
        det = IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t, x, y = _make_trial()
        self.assertRaises(ValueError, det.detect, t, x, y, 0, _PIXEL_SIZE_CM)
        self.assertRaises(ValueError, det.detect, t, x, y, _VIEWER_DISTANCE_CM, 0)
        self.assertRaises(ValueError, det.detect, t, x, y, np.nan, _PIXEL_SIZE_CM)

    def test_blink_samples_are_labeled_blink_and_nanned_out(self):
        t, x, y = _make_trial()
        x[10:20] = np.nan
        y[10:20] = np.nan
        detectors = {
            "ivt": IVTDetector, "ivvt": IVVTDetector, "idt": IDTDetector, "idvt": IDVTDetector,
            "engbert": EngbertDetector,
        }
        for name, cls in detectors.items():
            with self.subTest(detector=name):
                det = cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
                labels, _ = det.detect(t, x.copy(), y.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
                self.assertTrue(all(l == EventLabelEnum.BLINK for l in labels[10:20]))

    def test_metadata_does_not_leak_across_calls_on_a_reused_instance(self):
        # D-20: a detector instance reused across trials must not carry stale per-call metadata forward.
        det = IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t1, x1, y1 = _make_trial(fixation_samples=50, num_saccades=0)
        _, metadata1 = det.detect(t1, x1, y1, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        t2, x2, y2 = _make_trial(fixation_samples=50, num_saccades=0)
        _, metadata2 = det.detect(t2, x2, y2, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(set(metadata1.keys()), set(metadata2.keys()))

    def test_warns_on_non_monotonic_t(self):
        det = IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t, x, y = _make_trial()
        t[5] = t[4]  # break monotonicity
        with self.assertWarns(UserWarning):
            det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)

    def test_output_labels_are_real_eventlabelenum_instances(self):
        """
        D-27: internal label arrays now carry a real int dtype (np.int8) instead of `object`, materializing
        EventLabelEnum only at the end via parse_label. The public return value must still be actual
        EventLabelEnum objects, not raw ints that merely compare equal to one.
        """
        det = IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t, x, y = _make_trial(fixation_samples=150, saccade_amplitude_deg=10.0, num_saccades=1)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(isinstance(l, EventLabelEnum) for l in labels))

    def test_short_chunks_are_dropped_or_merged(self):
        # A single-sample "fixation" between two saccade-adjacent samples is shorter than min_event_duration
        # and must not survive as its own labeled chunk.
        det = IVTDetector(missing_value=np.nan, min_event_duration=100, pad_blinks_ms=0)
        t, x, y = _make_trial(fixation_samples=50, num_saccades=2)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        runs = _label_runs(labels)
        min_samples = det.min_event_samples
        for label, count in runs:
            if label != EventLabelEnum.UNDEFINED:
                self.assertGreaterEqual(count, min_samples, f"{label} run of {count} samples is shorter than the {min_samples}-sample minimum")

    def test_short_finite_missing_dropout_and_exact_min_duration_preserved_and_series_inputs(self):
        import pandas as pd
        t, x, y = _make_trial(fixation_samples=40, saccade_amplitude_deg=0.0, num_saccades=0)
        x_int = x.astype(int)
        x_int[20] = -1  # 1-sample dropout (< min_event_samples), must be masked to NaN rather than treated as pixel -1
        det = IVTDetector(missing_value=-1, min_event_duration=6, pad_blinks_ms=0)
        labels, _ = det.detect(pd.Series(t), list(x_int), pd.Series(y))
        self.assertNotIn(EventLabelEnum.SACCADE, labels)

        # Event of exact length min_event_samples flanked by UNDEFINED must survive postprocessing (DET-8)
        t_s, x_s, y_s = _make_trial(fixation_samples=30, saccade_amplitude_deg=10.0, num_saccades=1, saccade_samples=3)
        x_s[:29] = np.nan
        x_s[34:] = np.nan
        det_exact = IVTDetector(missing_value=np.nan, min_event_duration=6, pad_blinks_ms=0)
        labels_exact, _ = det_exact.detect(t_s, x_s, y_s, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(3, sum(1 for l in labels_exact if l == EventLabelEnum.SACCADE))

        # An exact-minimum saccade between two fixations keeps its own run: chunks are reset first, then only
        # same-label chunks separated by fewer than min_event_samples are merged (merging first would absorb it)
        t_m, x_m, y_m = _make_trial(fixation_samples=30, saccade_amplitude_deg=10.0, num_saccades=1, saccade_samples=2)
        det_min = IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        labels_min, _ = det_min.detect(t_m, x_m, y_m, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(2, det_min.min_event_samples)
        self.assertEqual([EventLabelEnum.FIXATION, EventLabelEnum.SACCADE, EventLabelEnum.FIXATION],
                         [label for label, _ in _label_runs(labels_min) if label != EventLabelEnum.UNDEFINED])


class TestIVTDetector(unittest.TestCase):

    def test_classifies_fixation_then_saccade_then_fixation(self):
        det = IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, saccade_velocity_threshold=45)
        t, x, y = _make_trial(fixation_samples=50, saccade_amplitude_deg=10.0, num_saccades=1)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)
        # the ramp region (indices 50-55) must contain the fast classification
        self.assertIn(EventLabelEnum.SACCADE, labels[50:56])
        # index 0 is UNDEFINED by design (calculate_velocities has no prior sample to diff against there)
        self.assertEqual(labels[1], EventLabelEnum.FIXATION)
        self.assertEqual(labels[-1], EventLabelEnum.FIXATION)

    def test_rejects_non_positive_threshold(self):
        self.assertRaises(
            ValueError, IVTDetector, missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            saccade_velocity_threshold=0,
        )

    def test_saccade_threshold_is_converted_linearly(self):
        """ Guards D-29: the deg/s threshold becomes px/s via the linear per-pixel constant (and metadata says so). """
        det = IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, saccade_velocity_threshold=45)
        t, x, y = _make_constant_velocity_trial(_borderline_velocity(45.0))
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)
        out = det._detect_impl(t, x, y, labels, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertTrue(all(out[1:] == EventLabelEnum.SACCADE))
        self.assertEqual(det._metadata["saccade_velocity_threshold_deg"], 45)
        self.assertEqual(det._metadata["saccade_velocity_threshold_px"], _velocity_threshold_to_px(45.0))


class TestIVVTDetector(unittest.TestCase):

    def test_smooth_pursuit_threshold_is_converted_linearly(self):
        """ Guards D-29: a speed between the old and the linear px/s threshold is smooth pursuit, not fixation. """
        det = IVVTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26,
        )
        t, x, y = _make_constant_velocity_trial(_borderline_velocity(26.0))
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)
        out = det._detect_impl(t, x, y, labels, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertTrue(all(out[1:] == EventLabelEnum.SMOOTH_PURSUIT))

    def test_inherits_the_linear_saccade_threshold(self):
        """ Guards D-29: I-VVT's saccade half uses the same linear conversion as I-VT. """
        det = IVVTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26,
        )
        t, x, y = _make_constant_velocity_trial(_borderline_velocity(45.0))
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)
        out = det._detect_impl(t, x, y, labels, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertTrue(all(out[1:] == EventLabelEnum.SACCADE))

    def test_classifies_intermediate_velocity_as_smooth_pursuit(self):
        det = IVVTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            saccade_velocity_threshold=100, smooth_pursuit_velocity_threshold=1,
        )
        # a shallow ramp (0.3deg over 6 samples at 500Hz) is ~25deg/s - comfortably between the 1deg/s SP
        # floor and the 100deg/s saccade ceiling, so it must land as smooth pursuit, not saccade.
        t, x, y = _make_trial(fixation_samples=50, saccade_amplitude_deg=0.3, num_saccades=1)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.SMOOTH_PURSUIT, labels[50:56])

    def test_classifies_fast_velocity_as_saccade(self):
        det = IVVTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=1,
        )
        t, x, y = _make_trial(fixation_samples=50, saccade_amplitude_deg=10.0, num_saccades=1)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.SACCADE, labels[50:56])

    def test_rejects_smooth_pursuit_threshold_at_or_above_saccade_threshold(self):
        with self.assertRaises(ValueError):
            IVVTDetector(
                missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
                saccade_velocity_threshold=30, smooth_pursuit_velocity_threshold=30,
            )


class TestIDTDetector(unittest.TestCase):

    def test_stationary_window_is_fixation(self):
        det = IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7)
        t, x, y = _make_trial(fixation_samples=150, num_saccades=0)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(l == EventLabelEnum.FIXATION for l in labels))

    def test_large_jump_breaks_the_fixation_window(self):
        det = IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7)
        t, x, y = _make_trial(fixation_samples=150, saccade_amplitude_deg=10.0, num_saccades=1)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.SACCADE, labels)

    def test_window_under_two_samples_raises_unsupported_sampling_rate(self):
        """ Low-rate refusal is the typed error (still a ValueError) and names the minimum rate in Hz. """
        det = IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, window_duration=10.0)
        t = np.arange(0, 400, 10.0)
        x = np.full(len(t), 500.0)
        with self.assertRaises(UnsupportedSamplingRateError) as ctx:
            det.detect(t, x, x, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertIn("150 Hz", str(ctx.exception))
        self.assertIn("window_duration_ms=10.0", str(ctx.exception))
        self.assertNotIn("ms is too short", str(ctx.exception))

    def test_rejects_non_positive_threshold(self):
        self.assertRaises(
            ValueError, IDTDetector, missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            dispersion_threshold=0,
        )

    @staticmethod
    def _idt() -> IDTDetector:
        return IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7)

    def test_blink_inside_fixation_stays_blink(self):
        """ Guards D-30: a blink in the middle of a fixation window is not relabeled as fixation. """
        t, x, y = _make_trial(fixation_samples=150, num_saccades=0)
        x[60:70] = np.nan
        y[60:70] = np.nan
        labels, _ = self._idt().detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(l == EventLabelEnum.BLINK for l in labels[60:70]))

    def test_blink_at_recording_start_stays_blink(self):
        """ Guards D-30: a blink at the start (all-NaN windows) is not relabeled as saccade or fixation. """
        t, x, y = _make_trial(fixation_samples=150, num_saccades=0)
        x[:40] = np.nan
        y[:40] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows in line_dispersion, expected here
            labels, _ = self._idt().detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(l == EventLabelEnum.BLINK for l in labels[:40]))

    def test_blink_in_unreached_tail_stays_blink(self):
        """ Guards D-30: a blink in the tail written by the trailing-samples rule stays a blink. """
        t, x, y = _make_trial(fixation_samples=150, num_saccades=0)
        n = len(t)
        x[n - 20:] += _deg_to_px(10.0)
        x[n - 15:] = np.nan
        y[n - 15:] = np.nan
        labels, _ = self._idt().detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(l == EventLabelEnum.BLINK for l in labels[n - 15:]))

    def test_trailing_samples_are_labeled(self):
        """ Guards D-10: samples left over when the window loop runs out of room are classified, not left UNDEFINED. """
        det = IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.0,
                          window_duration=10.0)
        det._sr = _SAMPLING_RATE_HZ
        n = 12
        t, x, y = np.arange(n) * _DT_MS, np.full(n, 500.0), np.full(n, 500.0)
        jump = _deg_to_px(2.0) * 5.0
        x[10] += jump
        x[11] += 2 * jump
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
        out = det._detect_impl(t, x, y, labels, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(out[:10] == EventLabelEnum.FIXATION))
        self.assertTrue(all(out[10:] == EventLabelEnum.SACCADE))

    def test_distinct_fixations_do_not_coalesce_and_invalid_inputs_rejected(self):
        det = IDTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            dispersion_threshold=2.7, window_duration=55.0,
        )
        # 3.5 deg saccade over 12 samples at 500 Hz previously coalesced both fixations into one 3.5 deg fixation
        t, x, y = _make_trial(fixation_samples=80, saccade_amplitude_deg=3.5, num_saccades=1, saccade_samples=12)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        fix_runs = [cnt for lbl, cnt in _label_runs(labels) if lbl == EventLabelEnum.FIXATION]
        self.assertEqual(2, len(fix_runs))
        self.assertIn(EventLabelEnum.SACCADE, labels)
        with self.assertRaises(ValueError):
            IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, window_duration=-10.0)
        with self.assertRaises(UnsupportedSamplingRateError):
            det.detect(t[:10], x[:10], y[:10], _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)

    def test_window_crosses_isolated_nan_samples_and_needs_window_size_valid_samples(self):
        """ A window holds `window_size` valid samples and crosses isolated NaN; fewer valid samples cannot open one. """
        det = IDTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7, window_duration=10.0,
        )
        det._sr = _SAMPLING_RATE_HZ
        n = 30
        t, y = np.arange(n) * _DT_MS, np.full(n, 500.0)
        x = np.full(n, 500.0)
        x[::2] = np.nan
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
        out = det._detect_impl(t, x, y, labels, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(EventLabelEnum.UNDEFINED, out[0])
        self.assertTrue(all(out[1:] == EventLabelEnum.FIXATION))

        x_sparse = np.full(n, np.nan)
        x_sparse[[3, 10, 17, 24]] = 500.0  # 4 valid samples, fewer than the 5-sample window
        out_sparse = det._detect_impl(t, x_sparse, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertNotIn(EventLabelEnum.FIXATION, out_sparse)

        x_tail = np.full(n, 500.0)
        x_tail[27:] += _deg_to_px(10.0)  # a 3-sample tail, shorter than the 5-sample window
        out_tail = det._detect_impl(t, x_tail, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(out_tail[:27] == EventLabelEnum.FIXATION))
        self.assertTrue(all(out_tail[27:] == EventLabelEnum.SACCADE))

    @staticmethod
    def _shift_trial(shift_deg: float, saccade_samples: int):
        """ 400 samples at 500 Hz with 0.3 px noise and a gaze shift of `shift_deg` at sample 150. """
        n = 400
        rng = np.random.default_rng(0)
        x = np.full(n, 500.0) + rng.normal(0, 0.3, n)
        y = np.full(n, 500.0) + rng.normal(0, 0.3, n)
        jump = _deg_to_px(shift_deg)
        end = 150 + saccade_samples
        x[150:end] += np.linspace(0, jump, saccade_samples + 1)[1:]
        x[end:] += jump
        return np.arange(n) * _DT_MS, x, y

    def test_single_sample_dropout_inside_fixation_does_not_lengthen_the_saccade(self):
        """ Regression: a 1-sample dropout within a window of the next fixation turned valid samples into SACCADE. """
        det = IDTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=1.0, window_duration=55.0,
        )
        t, x, y = self._shift_trial(8.0, 6)
        reference, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        for nan_at in (160, 165, 175, 185):
            with self.subTest(nan_at=nan_at):
                x_nan = x.copy()
                x_nan[nan_at] = np.nan
                labels, _ = det.detect(t, x_nan, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
                self.assertEqual(EventLabelEnum.FIXATION, labels[nan_at])
                self.assertEqual(_label_runs(reference), _label_runs(labels))

    def test_gaze_shift_hidden_in_a_blink_ends_the_fixation_at_the_blink(self):
        """ Regression: a window spanning a blink delayed the fixation end, so post-blink samples became SACCADE. """
        t, x, y = self._shift_trial(0.0, 1)
        x[200:] += _deg_to_px(3.0)
        x[190:200] = np.nan
        y[190:200] = np.nan
        for cls in (IDTDetector, IDVTDetector):
            with self.subTest(detector=cls.__name__):
                det = cls(
                    missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=1.0,
                    window_duration=55.0,
                )
                labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
                self.assertEqual(
                    [(EventLabelEnum.FIXATION, 190), (EventLabelEnum.BLINK, 10), (EventLabelEnum.FIXATION, 200)],
                    _label_runs(labels),
                )


class TestIDVTDetector(unittest.TestCase):

    def test_sample_without_velocity_is_not_smooth_pursuit(self):
        """ Guards D-11: a non-fixation sample with NaN velocity (the first one) is not swept into smooth pursuit. """
        det = IDVTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.0, window_duration=10.0,
        )
        det._sr = _SAMPLING_RATE_HZ
        n = 30
        t, x, y = np.arange(n) * _DT_MS, np.full(n, 500.0), np.full(n, 500.0)
        x[0] += 1000.0
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
        out = det._detect_impl(t, x, y, labels, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(EventLabelEnum.UNDEFINED, out[0])

    def test_stationary_window_is_fixation(self):
        det = IDVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7)
        t, x, y = _make_trial(fixation_samples=150, num_saccades=0)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(l == EventLabelEnum.FIXATION for l in labels))

    def test_large_jump_is_not_fixation(self):
        det = IDVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7)
        t, x, y = _make_trial(fixation_samples=150, saccade_amplitude_deg=10.0, num_saccades=1)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(any(l != EventLabelEnum.FIXATION for l in labels[150:156]))

    def test_explicit_saccade_velocity_threshold_is_actually_applied(self):
        """
        D-12: the diamond-inheritance MRO used to land IDTDetector.__init__'s super() call on
        IVTDetector.__init__ WITH ITS OWN DEFAULT, silently discarding whatever saccade_velocity_threshold was
        passed here - only correct end-to-end because IDVTDetector.__init__ then overwrote it directly right
        after. This exercises exactly that path with a non-default value, not incidentally with the default.
        """
        det = IDVTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            dispersion_threshold=2.7, saccade_velocity_threshold=99.0,
        )
        self.assertEqual(99.0, det._saccade_velocity_threshold)
        self.assertNotEqual(IVTDetector._DEFAULT_SACCADE_VELOCITY_THRESHOLD, det._saccade_velocity_threshold)

    def test_rejects_non_positive_or_non_finite_window_and_dispersion(self):
        """ I-DVT must reject what I-DT rejects, instead of failing later on a degenerate window. """
        for kwargs in (
                {"window_duration": 0.0}, {"window_duration": -10.0}, {"window_duration": np.nan},
                {"window_duration": np.inf}, {"dispersion_threshold": np.nan}, {"dispersion_threshold": np.inf},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    IDVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)

    def test_all_three_thresholds_set_correctly_together(self):
        det = IDVTDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0,
            dispersion_threshold=1.5, window_duration=80.0, saccade_velocity_threshold=50.0,
        )
        self.assertEqual(1.5, det._dispersion_threshold)
        self.assertEqual(80.0, det._window_duration)
        self.assertEqual(50.0, det._saccade_velocity_threshold)


class TestEngbertDetector(unittest.TestCase):

    def test_classifies_fixation_then_saccade_then_fixation(self):
        det = EngbertDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, lambda_param=6)
        t, x, y = _make_trial(fixation_samples=100, saccade_amplitude_deg=10.0, num_saccades=1)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels[100:106])

    def test_rejects_non_positive_lambda(self):
        self.assertRaises(
            ValueError, EngbertDetector, missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, lambda_param=0,
        )

    def test_axial_velocities_matches_hand_computed_values(self):
        """ Guards D-16: the default 5-sample window is the Engbert and Kliegl (2003) formula, hand-checked. """
        arr = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0])
        velocities = EngbertDetector._axial_velocities_px(arr, sr=500.0, window_size=5)
        self.assertTrue(np.isnan(velocities[[0, 1, -2, -1]]).all())
        # n=2: x[4]+x[3]-x[1]-x[0] = 10+6-1-0 = 15; n=3: 15+10-3-1 = 21; n=4: 21+15-6-3 = 27; n=5: 28+21-10-6 = 33
        np.testing.assert_allclose(velocities[2:6], 500.0 / 6 * np.array([15.0, 21.0, 27.0, 33.0]))

    def test_axial_velocities_other_odd_windows_hand_computed(self):
        """ Guards D-16: windows 3 and 7 follow v = sr / (k (k+1)) * sum_j (x[n+j] - x[n-j]). """
        arr = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0])
        v3 = EngbertDetector._axial_velocities_px(arr, sr=100.0, window_size=3)
        self.assertTrue(np.isnan(v3[[0, -1]]).all())
        np.testing.assert_allclose(v3[1:-1], 100.0 / 2 * (arr[2:] - arr[:-2]))  # k=1: sr/2 * (x[n+1]-x[n-1])
        v7 = EngbertDetector._axial_velocities_px(arr, sr=100.0, window_size=7)
        self.assertTrue(np.isnan(v7[[0, 1, 2, -3, -2, -1]]).all())
        # n=3: (x4-x2) + (x5-x1) + (x6-x0) = 7 + 14 + 21 = 42, over k(k+1) = 12
        self.assertAlmostEqual(100.0 / 12 * 42, v7[3])
        # n=4: (x5-x3) + (x6-x2) + (x7-x1) = 9 + 18 + 27 = 54
        self.assertAlmostEqual(100.0 / 12 * 54, v7[4])

    def test_axial_velocities_match_the_published_formula_and_independent_reference(self):
        """ Guards D-16: agrees with the paper's formula and a transcription of odedwer/EyelinkProcessor. """
        rng = np.random.default_rng(seed=7)
        arr = rng.normal(scale=100.0, size=60)
        sr = 500.0
        velocities = EngbertDetector._axial_velocities_px(arr, sr=sr, window_size=5)
        for n in range(2, len(arr) - 2):
            expected = sr / 6.0 * (arr[n + 2] + arr[n + 1] - arr[n - 1] - arr[n - 2])
            self.assertAlmostEqual(expected, velocities[n])
        # the reference special-cases indices 2 and -2 with a cruder formula, so only [3, n-2) is comparable
        reference = np.zeros_like(arr)
        reference[3:-2] = (sr / 6.0) * (arr[5:] + arr[4:-1] - arr[2:-3] - arr[1:-4])
        np.testing.assert_allclose(velocities[3:-2], reference[3:-2], rtol=1e-12)

    def test_numpy_unsigned_window_does_not_overflow(self):
        """ Guards D-16: a numpy uint8 window gives the same velocities as a python int (k * (k + 1) = 272 > 255). """
        arr = np.random.default_rng(1).normal(size=80)
        np.testing.assert_array_equal(
            EngbertDetector._axial_velocities_px(arr, 500.0, np.uint8(33)),
            EngbertDetector._axial_velocities_px(arr, 500.0, 33),
        )
        det = EngbertDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, deriv_window_size=np.uint8(33))
        self.assertIs(int, type(det.deriv_window_size))

    def test_rejects_even_or_too_small_derivation_window(self):
        """ Guards D-16: only odd integer windows of at least 3 are valid. """
        for bad in (0, 1, 2, 4, 6, -3, 5.0):
            with self.assertRaises(ValueError, msg=str(bad)):
                EngbertDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, deriv_window_size=bad)
        EngbertDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, deriv_window_size=7)

    def test_axial_velocities_nan_stays_local_to_its_own_windows(self):
        """ A NaN must only poison the windows that include it, not every window after it. """
        arr = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        velocities = EngbertDetector._axial_velocities_px(arr, sr=500.0, window_size=3)
        self.assertTrue(np.isnan(velocities[1]))
        self.assertTrue(np.isnan(velocities[3]))
        self.assertFalse(np.isnan(velocities[2]))
        self.assertFalse(np.isnan(velocities[4:9]).any())

    def test_median_standard_deviation_clamps_a_negative_radicand(self):
        """
        D-17: `median(x)**2` can exceed `median(x**2)` by a hair due to floating-point cancellation (confirmed
        empirically: ~1 in 200k random arrays), even though the true radicand is mathematically >= 0 always -
        sqrt of that tiny negative silently produced NaN before. Forcing it via mock.patch since the real
        floating-point trigger is a fragile, platform-sensitive edge case unsuitable for a deterministic test.
        """
        with mock.patch("numpy.nanmedian", side_effect=[10.0, 99.0]):  # squared_median=100 > median_of_squares=99
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                sd = EngbertDetector._median_standard_deviation(np.array([1.0, 2.0, 3.0]))
        self.assertFalse(np.isnan(sd))
        self.assertEqual(sd, 1e-10)


class TestNHDetector(unittest.TestCase):
    """
    NHDetector is the highest-complexity algorithm here (adaptive thresholding, Savitzky-Golay filtering) - these
    are broad sanity checks (runs cleanly, produces both label types on an unambiguous stimulus), not exact
    per-sample assertions. D-1 through D-9's specific edge-case findings are tracked separately in
    docs/CODE_REVIEW.md, not re-derived here.

    The trial carries 0.02 deg RMS gaze noise: on a noise-free trial NH's adaptive threshold (mean + 6 SD of the
    sub-threshold velocity) collapses to ~0 and the labels depend on floating-point noise.
    """

    def test_runs_without_error_and_produces_both_labels(self):
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t, x, y = _make_trial(fixation_samples=200, saccade_amplitude_deg=10.0, num_saccades=1)
        x, y = _add_gaze_noise(x, y)
        labels, metadata = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(len(labels), len(t))
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)
        self.assertTrue(all(l == EventLabelEnum.SACCADE for l in labels[201:205]))
        self.assertGreater(np.mean([l == EventLabelEnum.FIXATION for l in labels]), 0.8)
        self.assertIn("sampling_rate", metadata)


class TestNHDetectorSeedAndWindow(unittest.TestCase):

    def test_metadata_px_thresholds_are_velocities(self):
        """ The px/s metadata is the deg/s threshold over the per-pixel angle (not the position conversion). """
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t, x, y = _make_trial_at_rate(500.0)
        det.detect(t, x, y, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        for name in ("saccade_peak_velocity_threshold", "saccade_onset_velocity_threshold"):
            deg, px = det._metadata[f"{name}_deg"], det._metadata[f"{name}_px"]
            self.assertGreater(px, 0)
            self.assertAlmostEqual(_velocity_threshold_to_px(deg), px, places=6)

    def test_sampling_rate_guard_boundary(self):
        """ Guards R2: 125.0 Hz (a 2-sample filter window, not above the polyorder) is refused, 126 Hz runs. """
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t, x, y = _make_trial_at_rate(125.0)
        with self.assertRaises(UnsupportedSamplingRateError) as ctx:
            det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIsInstance(ctx.exception, ValueError)
        t, x, y = _make_trial_at_rate(126.0)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(len(labels), len(t))

    def test_low_rate_still_finds_every_saccade(self):
        """ Guards R3: at 150 Hz (no natural edge drop) every one of the 20 saccades is found. """
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        t, x, y = _make_trial_at_rate(150.0)
        labels, _ = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        runs = _label_runs(labels)
        self.assertEqual(20, sum(1 for label, _ in runs if label == EventLabelEnum.SACCADE))

    def test_peak_threshold_seed_follows_the_data(self):
        """ Guards D-2: the PT seed is the highest option below the data's maximum, not always 300 deg/s. """
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det._sr = _SAMPLING_RATE_HZ
        rng = np.random.default_rng(0)
        v = rng.uniform(5.0, 20.0, size=400)
        v[200] = 149.0  # above the 125 seed option, below 150
        v[100] = 110.0  # above the 100 and 75 seed options, below 125, so the mask tells 125 from 100
        with mock.patch("peyes._DataModels.Detector.get_chunk_indices", wraps=get_chunk_indices) as spy:
            det._calculate_saccade_thresholds(v)
        first_below_seed = spy.call_args_list[0].args[0]
        np.testing.assert_array_equal(first_below_seed, v <= 125)

    def test_filter_window_is_odd(self):
        """ Guards D-6: an even sample count from filter_duration_ms is rounded up to odd; an odd one is kept. """
        from scipy.signal import savgol_filter
        rng = np.random.default_rng(3)
        x, y = np.cumsum(rng.normal(0, 1, 200)) + 500, np.cumsum(rng.normal(0, 1, 200)) + 500
        deg_per_px = pixels_to_visual_angle(1, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM, False)
        for sr, expected_ws in ((500.0, 11), (300.0, 7), (200.0, 5), (250.0, 5)):
            det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
            det._sr = sr
            raw_ws = det._calc_num_samples(det.filter_duration_ms, sr)
            self.assertIn(raw_ws, (expected_ws, expected_ws - 1), f"test assumption at {sr}Hz")
            v, a = det._velocities_and_accelerations(x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            for deriv, got in ((1, v), (2, a)):
                dx = savgol_filter(x, expected_ws, det.filter_polyorder, deriv=deriv, delta=1 / sr)
                dy = savgol_filter(y, expected_ws, det.filter_polyorder, deriv=deriv, delta=1 / sr)
                np.testing.assert_allclose(got, np.sqrt(dx ** 2 + dy ** 2) * deg_per_px, rtol=1e-10)


class TestNHDetectorBlinksPsoAndBoundaries(unittest.TestCase):

    @staticmethod
    def _nh() -> NHDetector:
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det._sr = 500.0
        return det

    def test_blink_inside_saccade_span_survives(self):
        """ Guards D-5: a saccade span never overwrites blink samples. """
        labels = np.full(30, EventLabelEnum.UNDEFINED, dtype=np.int8)
        labels[10:15] = EventLabelEnum.BLINK
        out = NHDetector._classify_samples(labels, np.zeros(30, dtype=bool), {0: (5, 8, 20, 50.0)}, {}, True)
        self.assertTrue(all(out[10:15] == EventLabelEnum.BLINK))
        self.assertTrue(all(out[5:10] == EventLabelEnum.SACCADE))
        self.assertTrue(all(out[15:20] == EventLabelEnum.SACCADE))

    def test_blink_inside_pso_span_survives(self):
        """ Guards D-5: a PSO span never overwrites blink samples. """
        labels = np.full(30, EventLabelEnum.UNDEFINED, dtype=np.int8)
        labels[22:25] = EventLabelEnum.BLINK
        out = NHDetector._classify_samples(
            labels, np.zeros(30, dtype=bool), {0: (5, 8, 15, 50.0)}, {0: (16, 26, False)}, True
        )
        self.assertTrue(all(out[22:25] == EventLabelEnum.BLINK))
        self.assertTrue(all(out[16:22] == EventLabelEnum.PSO))

    @staticmethod
    def _pso_velocities() -> np.ndarray:
        v = np.full(60, 10.0)
        v[10:20] = 300.0
        v[21:24] = 60.0
        v[24:30] = 200.0
        return v

    def test_pso_detection_with_real_data_is_unchanged(self):
        """ Guards D-7: the NaN-safe maximum still detects a PSO on fully finite velocities. """
        pso_info = self._nh()._detect_psos(self._pso_velocities(), {0: (10, 15, 20, 50.0), 1: (24, 26, 30, 50.0)})
        self.assertIn(0, pso_info)

    def test_partial_nan_window_still_detects_a_high_pso(self):
        """ Guards D-7: a NaN inside a comparison window is ignored (plain max would make the call False). """
        v = self._pso_velocities()
        v[22] = np.nan
        pso_info = self._nh()._detect_psos(v, {0: (10, 15, 20, 50.0), 1: (24, 26, 30, 50.0)})
        self.assertTrue(pso_info[0][2])

    def test_all_nan_window_is_not_a_high_pso(self):
        """ Guards D-7: an all-NaN comparison window gives a PSO that is not high, without any warning. """
        v = self._pso_velocities()
        v[20:24] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pso_info = self._nh()._detect_psos(v, {0: (10, 15, 20, 50.0), 1: (22, 22, 24, 50.0)})
        self.assertIn(0, pso_info)
        self.assertFalse(pso_info[0][2])

    def test_local_minimum_search_returns_none_when_exhausted(self):
        """ Guards D-8: a search that reaches the array edge without a minimum returns None, not the edge index. """
        arr = np.arange(20, dtype=float)
        self.assertIsNone(NHDetector._find_local_minimum_index(arr, idx=15, min_thresh=np.inf, move_back=True))

    def test_local_minimum_search_finds_a_real_minimum(self):
        """ Guards D-8: a genuine local minimum is still returned. """
        arr = np.array([10.0, 8.0, 3.0, 7.0, 9.0, 11.0, 13.0, 15.0])
        self.assertEqual(2, NHDetector._find_local_minimum_index(arr, idx=6, min_thresh=np.inf, move_back=True))

    def test_local_minimum_requires_strictly_smaller_neighbours(self):
        """ A flat plateau is not a local minimum: the search goes on to the strict minimum, or to the edge (None). """
        forward = np.array([9.0, 6.0, 4.0, 4.0, 4.0, 2.0, 5.0, 8.0])
        self.assertEqual(5, NHDetector._find_local_minimum_index(forward, idx=1, min_thresh=np.inf, move_back=False))
        backward = np.array([8.0, 5.0, 2.0, 4.0, 4.0, 4.0, 6.0, 9.0])
        self.assertEqual(2, NHDetector._find_local_minimum_index(backward, idx=6, min_thresh=np.inf, move_back=True))
        only_plateau = np.array([9.0, 4.0, 4.0, 4.0, 4.0])
        self.assertIsNone(NHDetector._find_local_minimum_index(only_plateau, idx=1, min_thresh=np.inf))

    def test_saccade_offset_skips_a_velocity_plateau_to_the_strict_minimum(self):
        """ The offset search crosses the 3-sample plateau (below OfT) and ends at the strict minimum after it. """
        v = np.full(40, 10.0)
        v[10:13] = 300.0
        v[13], v[14:17], v[17], v[18:] = 100.0, 30.0, 15.0, 40.0
        info = self._nh()._extract_saccade_info(v, pt=250.0, ont=50.0)
        self.assertEqual(17, info[0][2])

    @classmethod
    def _saccade_mask(cls, v: np.ndarray) -> np.ndarray:
        info = cls._nh()._extract_saccade_info(v, pt=250.0, ont=50.0)
        labels = np.full(len(v), EventLabelEnum.UNDEFINED, dtype=np.int8)
        out = NHDetector._classify_samples(labels, np.zeros(len(v), dtype=bool), info, {}, True)
        return out == EventLabelEnum.SACCADE

    # prefix has a verified onset minimum (10); suffix has a verified offset minimum (10)
    _PREFIX = np.array([14.0, 12.0, 10.0, 15.0, 60.0, 120.0, 200.0])
    _PEAK = np.array([300.0, 300.0])
    _SUFFIX = np.array([200.0, 120.0, 60.0, 15.0, 10.0, 14.0, 16.0, 15.0])

    @classmethod
    def _saccade_profile(cls, n_before: int, n_after: int, drop_head: int = 0, drop_tail: int = 0) -> np.ndarray:
        core = np.concatenate([cls._PREFIX, cls._PEAK, cls._SUFFIX])
        core = core[drop_head: len(core) - drop_tail]
        return np.concatenate([np.full(n_before, 11.0) + (np.arange(n_before) % 2), core, np.full(n_after, 11.0) + (np.arange(n_after) % 2)])

    def test_saccade_rising_from_the_trial_start_walks_back_to_onset_zero(self):
        """ Guards D-35's backward walk: a ramp with no onset minimum before the peak reaches the data start, onset 0. """
        v = np.concatenate([np.linspace(10, 300, 15), [9.0], np.tile([11.0, 10.0], 5)])
        self.assertEqual({0: (0, 12, 15, 50.0)}, self._nh()._extract_saccade_info(v, pt=250.0, ont=50.0))

    def test_saccade_cut_at_the_trial_start_is_marked_from_sample_zero(self):
        """ Guards D-35: a saccade whose onset lies before the data starts gets onset 0, like the same profile mid-trial. """
        cut = self._saccade_profile(0, 20, drop_head=len(self._PREFIX))
        mid = self._saccade_profile(20, 20)
        mask_cut, mask_mid = self._saccade_mask(cut), self._saccade_mask(mid)
        self.assertTrue(mask_cut[0])
        peak = len(self._PREFIX) + 20   # peak index in `mid`
        np.testing.assert_array_equal(mask_cut[: 30], mask_mid[peak: peak + 30])

    def test_saccade_cut_at_the_trial_end_is_marked_to_the_last_sample(self):
        """ Guards D-35: a saccade whose offset lies after the data ends reaches the last sample (end-exclusive span). """
        cut = self._saccade_profile(20, 0, drop_tail=len(self._SUFFIX) - 1)
        mid = self._saccade_profile(20, 20)
        mask_cut, mask_mid = self._saccade_mask(cut), self._saccade_mask(mid)
        self.assertTrue(mask_cut[-1])
        np.testing.assert_array_equal(mask_cut[:-1], mask_mid[: len(cut) - 1])

    def test_edge_saccades_raise_no_warning_and_give_no_pso(self):
        """ Guards D-35: an empty OtT window (onset 0) and an offset of len(v) neither warn nor index out of range. """
        v = np.concatenate([self._PEAK, self._SUFFIX[:3]])
        nh = self._nh()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            info = nh._extract_saccade_info(v, pt=250.0, ont=50.0)
            self.assertEqual({0: (0, 0, len(v), 50.0)}, info)
            self.assertEqual({}, nh._detect_psos(v, info))

    def test_pso_ends_at_the_first_local_minimum_after_the_last_sample_above_threshold(self):
        """ Guards D-31 & DET-1: PSO starts at sac_offset_idx (20) and ends at local minimum (25, end-exclusive). """
        v = np.full(60, 10.0)
        v[10:20] = 300.0
        v[21], v[22], v[23], v[24], v[25], v[26] = 10.0, 60.0, 70.0, 40.0, 20.0, 30.0
        pso_info = self._nh()._detect_psos(v, {0: (10, 15, 20, 50.0)})
        self.assertEqual((20, 25, False), tuple(pso_info[0]))

    def test_pso_without_a_later_minimum_keeps_its_last_above_threshold_end(self):
        """ Guards D-31 & DET-1: if data ends before any minimum below threshold, end_idx is len(v) (end-exclusive). """
        v = np.full(30, 10.0)
        v[10:20] = 300.0
        v[21], v[22], v[23], v[24] = 10.0, 60.0, 70.0, 80.0
        v[25:] = np.linspace(75.0, 55.0, 5)
        pso_info = self._nh()._detect_psos(v, {0: (10, 15, 20, 50.0)})
        self.assertEqual((20, 30, False), tuple(pso_info[0]))


    # blink-bounded searches: a NaN is never a local minimum, so only the blink mask can stop a search
    _NAN = np.nan
    _AFTER_BLINK = np.array([14.0, 12.0, 10.0, 15.0, 14.0, _NAN, _NAN, _NAN, 120.0, 200.0, 300.0, 300.0, 200.0, 120.0,
                             60.0, 15.0, 10.0, 14.0, 16.0, 15.0])
    _BEFORE_BLINK = np.array([14.0, 12.0, 10.0, 15.0, 60.0, 200.0, 300.0, 300.0, 200.0, 120.0, _NAN, _NAN, 60.0, 15.0,
                              10.0, 14.0, 16.0, 15.0])

    @staticmethod
    def _mask(n: int, blink: slice) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        mask[blink] = True
        return mask

    def test_onset_search_stops_after_a_blink(self):
        """ A peak preceded by a blink with no minimum between them starts at the first post-blink sample. """
        v = self._AFTER_BLINK
        info = self._nh()._extract_saccade_info(v, pt=250.0, ont=50.0, is_blink=self._mask(len(v), slice(5, 8)))
        self.assertEqual((8, 10, 16), info[0][:3])

    def test_blink_samples_stay_blink_after_the_bounded_saccade(self):
        """ Blinks are never overwritten, and the saccade starts right after them. """
        v, mask = self._AFTER_BLINK, self._mask(len(self._AFTER_BLINK), slice(5, 8))
        info = self._nh()._extract_saccade_info(v, pt=250.0, ont=50.0, is_blink=mask)
        labels = np.full(len(v), EventLabelEnum.UNDEFINED, dtype=np.int8)
        labels[mask] = EventLabelEnum.BLINK
        out = NHDetector._classify_samples(labels, np.zeros(len(v), dtype=bool), info, {}, True)
        self.assertTrue(all(out[5:8] == EventLabelEnum.BLINK))
        self.assertTrue(all(out[8:16] == EventLabelEnum.SACCADE))
        self.assertEqual(EventLabelEnum.FIXATION, out[4])

    def test_offset_search_stops_at_a_blink(self):
        """ A saccade running into a blink with no minimum before it ends at the blink's first sample. """
        v = self._BEFORE_BLINK
        info = self._nh()._extract_saccade_info(v, pt=250.0, ont=50.0, is_blink=self._mask(len(v), slice(10, 12)))
        self.assertEqual((2, 6, 10), info[0][:3])

    def test_short_non_blink_nan_gap_is_crossed_and_labelled_saccade(self):
        """ Without a blink mask the same NaN gap is crossed: the saccade spans it and its samples are SACCADE. """
        v = self._AFTER_BLINK
        info = self._nh()._extract_saccade_info(v, pt=250.0, ont=50.0, is_blink=np.zeros(len(v), dtype=bool))
        self.assertEqual(2, info[0][0])
        self.assertTrue(self._saccade_mask(v)[5:8].all())

    def test_pso_end_search_stops_at_a_blink(self):
        """ The PSO ends at the blink's first sample instead of a later minimum behind the blink. """
        v = np.full(60, 10.0)
        v[10:20] = 300.0
        v[21:29] = [10.0, 60.0, 70.0, np.nan, np.nan, 20.0, 5.0, 20.0]
        info = {0: (10, 15, 20, 50.0)}
        blink = self._mask(len(v), slice(24, 26))
        self.assertEqual((20, 24, False), tuple(self._nh()._detect_psos(v, info, is_blink=blink)[0]))
        self.assertEqual(27, self._nh()._detect_psos(v, info)[0][1])

    def test_pso_window_is_bounded_by_a_blink(self):
        """ A saccade ending at a blink start gets no PSO from samples behind the blink (as at the data end). """
        v = np.full(60, 10.0)
        v[10:20] = 300.0
        v[23:29] = [10.0, 60.0, 70.0, 20.0, 5.0, 20.0]
        info = {0: (10, 15, 20, 50.0)}
        blink = self._mask(len(v), slice(20, 23))
        self.assertEqual({}, self._nh()._detect_psos(v, info, is_blink=blink))
        self.assertIn(0, self._nh()._detect_psos(v, info))

    def test_nan_velocity_samples_outside_events_are_undefined(self):
        """ NaN-velocity samples no saccade or PSO spans stay UNDEFINED (not FIXATION); inside a saccade they are SACCADE. """
        n = 30
        is_nan_v = self._mask(n, slice(3, 5)) | self._mask(n, slice(12, 13))
        labels = NHDetector._classify_samples(
            np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8), np.zeros(n, dtype=bool), {0: (10, 11, 15, 50.0)}, {},
            True, is_nan_velocity=is_nan_v,
        )
        self.assertTrue(np.all(labels[3:5] == EventLabelEnum.UNDEFINED))
        self.assertEqual(EventLabelEnum.SACCADE, labels[12])
        self.assertTrue(np.all(labels[[0, 1, 2, 5, 9, 15, 29]] == EventLabelEnum.FIXATION))

    def test_onset_right_after_a_blink_raises_no_numpy_warning(self):
        """ An onset at the first post-blink sample has an all-NaN OtT window: fall back to OnT without warnings. """
        v = np.full(40, 10.0)
        v[0:5] = np.nan
        v[5:15] = np.linspace(20, 300, 10)
        v[15] = 5.0
        v[16:] = 10.0 + (np.arange(24) % 2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            info = self._nh()._extract_saccade_info(v, pt=250.0, ont=50.0, is_blink=self._mask(len(v), slice(0, 5)))
        self.assertEqual(5, info[0][0])
        self.assertEqual(50.0, info[0][3])


class TestNHDetectorBlinkWiring(unittest.TestCase):
    """ detect()-level check that _detect_impl passes the blink and NaN-velocity masks to the NH steps (D-40, D-41). """

    @staticmethod
    def _trial() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(0)
        n, sr = 1200, 500.0
        jump = visual_angle_to_pixels(8.0, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        tau = np.arange(1, 21) / 20
        x = np.full(n, 500.0)
        x[400:420] += jump * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)
        x[420:] += jump
        x[700:720] += np.linspace(0, -jump, 21)[1:]
        x[720:] -= jump
        sigma = visual_angle_to_pixels(0.02, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        x, y = x + rng.normal(0, sigma, n), np.full(n, 500.0) + rng.normal(0, sigma, n)
        for blink in (slice(300, 330), slice(722, 760)):  # inside a fixation; right after the second saccade
            x[blink], y[blink] = np.nan, np.nan
        return np.arange(n) * 1000 / sr, x, y

    def test_blink_and_nan_velocity_masks_reach_the_nh_steps(self):
        """ Guards the call site: dropping either mask in _detect_impl turns these samples FIXATION / SACCADE. """
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        labels, _ = det.detect(*self._trial(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        labels = np.asarray(labels, dtype=int)
        self.assertTrue(np.all(labels[300:330] == EventLabelEnum.BLINK))
        # valid gaze next to the blink has no computable velocity: UNDEFINED, not FIXATION (D-41)
        self.assertTrue(np.all(labels[295:300] == EventLabelEnum.UNDEFINED))
        self.assertTrue(np.all(labels[330:335] == EventLabelEnum.UNDEFINED))
        # the saccade before the second blink ends at the blink; nothing behind it is SACCADE (D-40)
        self.assertFalse(np.any(labels[760:768] == EventLabelEnum.SACCADE))


class TestREMoDNaVDetector(unittest.TestCase):
    """
    Same disposition as TestNHDetector: broad sanity checks, not exact per-sample assertions. The trial carries
    0.02 deg RMS gaze noise, like a real recording (adaptive thresholds degenerate on noise-free input).
    """

    def test_runs_without_error_and_produces_both_labels(self):
        det = REMoDNaVDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, show_warnings=False)
        t, x, y = _make_trial(fixation_samples=200, saccade_amplitude_deg=10.0, num_saccades=1)
        x, y = _add_gaze_noise(x, y)
        labels, metadata = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(len(labels), len(t))
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)
        self.assertTrue(all(l == EventLabelEnum.SACCADE for l in labels[201:205]))
        self.assertGreater(np.mean([l == EventLabelEnum.FIXATION for l in labels]), 0.8)


class TestREMoDNaVSamplingRates(unittest.TestCase):

    @staticmethod
    def _remodnav(**kwargs) -> REMoDNaVDetector:
        return REMoDNaVDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)

    def test_sampling_rate_guard_boundary(self):
        """ Guards R5: a rate where remodnav's min saccade is 0 samples (below 100 Hz) is refused, 100 Hz runs. """
        t, x, y = _make_trial_at_rate(99.5, num_saccades=3)
        with self.assertRaises(UnsupportedSamplingRateError) as ctx:
            self._remodnav(show_warnings=False).detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIsInstance(ctx.exception, ValueError)
        t, x, y = _make_trial_at_rate(100.0, num_saccades=3)
        labels, _ = self._remodnav(show_warnings=False).detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(len(labels), len(t))

    def test_savgol_length_is_odd_at_every_rate(self):
        """ Guards R4: int(length * sr) is odd, above the polyorder, and unchanged where remodnav already accepts it. """
        det = self._remodnav(show_warnings=False)
        for sr in np.round(np.arange(500, 20001) / 10, 1):
            length = self._length_at(det, float(sr))
            count = int(length * sr)
            self.assertEqual(1, count % 2, sr)
            self.assertGreater(count, det.savgol_filter_polyorder, sr)
            original = int(det.savgol_filter_duration_ms / 1000 * sr)
            if original % 2 == 1 and original > det.savgol_filter_polyorder:
                self.assertEqual(original, count, sr)

    @staticmethod
    def _length_at(det: REMoDNaVDetector, sr: float) -> float:
        det._sr = sr
        return det._savgol_length_s()

    def test_runs_at_rates_remodnav_rejects(self):
        """ Guards R4: 250 and 2000 Hz (even remodnav window without the fix) now run. """
        for sr in (250.0, 2000.0):
            t, x, y = _make_trial_at_rate(sr, num_saccades=2)
            labels, _ = self._remodnav(show_warnings=False).detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            self.assertEqual(len(labels), len(t))

    def test_warns_above_the_validated_rate_unless_silenced(self):
        """ Guards R6: a rate above ~650 Hz warns (spurious smooth pursuit upstream); show_warnings=False silences it. """
        det = self._remodnav(show_warnings=True)
        det._sr = 1000.0
        with self.assertWarns(RuntimeWarning):
            det._check_sampling_rate()
        det._sr = 500.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            det._check_sampling_rate()
        silent = self._remodnav(show_warnings=False)
        silent._sr = 1000.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            silent._check_sampling_rate()


class TestREMoDNaVUnpaddedNaNWarning(unittest.TestCase):
    """ remodnav dilates NaN without bound when pad_blinks gives 0 samples; pEYES warns, values untouched. """

    @staticmethod
    def _call(pad_blinks_ms: float, has_nan: bool, show_warnings: bool = True, sr: float = 500.0) -> None:
        det = REMoDNaVDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=pad_blinks_ms, show_warnings=show_warnings
        )
        det._sr = sr
        x, y = np.full(100, 500.0), np.full(100, 500.0)
        if has_nan:
            x[50] = np.nan
        det._warn_if_nan_is_not_dilated(x, y)

    def test_warns_with_zero_pad_and_a_nan(self):
        """ Guards the upstream-bug warning: pad 0 samples + NaN in the trial warns, naming the cause and the fix. """
        with self.assertWarnsRegex(RuntimeWarning, r"upstream \(remodnav\).*above 2\.0000 ms .*example 2\.2 ms"):
            self._call(pad_blinks_ms=0, has_nan=True)

    def test_suggested_pad_avoids_the_bug_at_a_non_integer_rate(self):
        """ Guards the message: at 499.9 Hz 2 ms is still 0 samples, so the suggested pad must be rounded up. """
        with self.assertWarnsRegex(RuntimeWarning, r"example 2\.3 ms"):
            self._call(pad_blinks_ms=0, has_nan=True, sr=499.9)
        self.assertEqual(1, int(2.3 / 1000 * 499.9))

    def test_sub_sample_pad_also_warns(self):
        """ Guards the truncation rule: 1.9 ms at 500 Hz is int(0.95) = 0 samples, so it warns like pad 0. """
        with self.assertWarns(RuntimeWarning):
            self._call(pad_blinks_ms=1.9, has_nan=True)

    def test_no_warning_without_nan(self):
        """ Guards the gating: a NaN-free trial is unaffected by the upstream bug, so it stays silent. """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._call(pad_blinks_ms=0, has_nan=False)

    def test_no_warning_with_a_one_sample_pad(self):
        """ Guards the gating: a pad of at least 1 sample (2.2 ms at 500 Hz) avoids the bug, so no warning. """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._call(pad_blinks_ms=2.2, has_nan=True)

    def test_show_warnings_false_silences_it(self):
        """ Guards the existing show_warnings contract for the new warning. """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._call(pad_blinks_ms=0, has_nan=True, show_warnings=False)

    def test_warning_fires_through_detect_impl_and_leaves_the_call_intact(self):
        """ Guards the wiring: _detect_impl_inner emits the warning once, before remodnav runs (mocked here). """
        t, x, y = _make_trial_at_rate(500.0, num_saccades=1)
        x[40] = np.nan
        det = REMoDNaVDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det._sr = 500.0
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)
        with mock.patch.object(remodnav.EyegazeClassifier, "preproc", side_effect=RuntimeError("stop")):
            with self.assertWarns(RuntimeWarning):
                with self.assertRaises(RuntimeError):
                    det._detect_impl_inner(t, x, y, labels, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)


class TestTrialEdgeNaN(unittest.TestCase):
    """ #35: newer scipy refuses to fit a Savitzky-Golay edge over NaN; the filter is mocked to behave the same under any scipy. """

    _SCIPY_ERROR = "array must not contain infs or NaNs"

    @staticmethod
    def _nh_inputs(nan_slice: slice):
        x, y = np.linspace(0, 100, 200), np.full(200, 50.0)
        x[nan_slice] = np.nan
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det._sr = 500.0
        return det, x, y

    def test_nh_nan_in_first_window_is_named(self):
        """ Guards R7: scipy's non-finite error with a NaN in the first window becomes TrialEdgeNaNError. """
        det, x, y = self._nh_inputs(slice(0, 5))
        original = ValueError(self._SCIPY_ERROR)
        with mock.patch("peyes._DataModels.Detector.savgol_filter", side_effect=original):
            with self.assertRaises(TrialEdgeNaNError) as ctx:
                det._velocities_and_accelerations(x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIs(ctx.exception.__cause__, original)
        self.assertIn("issues/35", str(ctx.exception))

    def test_nh_nan_mid_trial_keeps_the_original_error(self):
        """ Guards R7: with the NaN away from both edges the original ValueError propagates unchanged. """
        det, x, y = self._nh_inputs(slice(90, 100))
        original = ValueError(self._SCIPY_ERROR)
        with mock.patch("peyes._DataModels.Detector.savgol_filter", side_effect=original):
            with self.assertRaises(ValueError) as ctx:
                det._velocities_and_accelerations(x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIs(ctx.exception, original)

    def test_remodnav_nan_in_last_window_is_named(self):
        """ Guards R7: the same translation for remodnav's preprocessing, for a NaN in the last window. """
        t, x, y = _make_trial_at_rate(500.0, num_saccades=1)
        x[-3:] = np.nan
        det = REMoDNaVDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, show_warnings=False)
        det._sr = 500.0
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)
        original = ValueError(self._SCIPY_ERROR)
        with mock.patch.object(remodnav.EyegazeClassifier, "preproc", side_effect=original):
            with self.assertRaises(TrialEdgeNaNError) as ctx:
                det._detect_impl_inner(t, x, y, labels, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIs(ctx.exception.__cause__, original)

    def test_remodnav_edge_window_includes_the_blink_dilation(self):
        """ Guards R7: remodnav dilates NaN gaps by pad_blinks before filtering, so a NaN just past the window counts. """
        t, x, y = _make_trial_at_rate(500.0, num_saccades=1)
        x[12] = np.nan  # beyond the 9-sample window, within it once dilated by 5 samples (10 ms at 500 Hz)
        det = REMoDNaVDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=10, show_warnings=False)
        det._sr = 500.0
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)
        with mock.patch.object(remodnav.EyegazeClassifier, "preproc", side_effect=ValueError(self._SCIPY_ERROR)):
            with self.assertRaises(TrialEdgeNaNError):
                det._detect_impl_inner(t, x, y, labels, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)


class TestREMoDNaVEventsToLabels(unittest.TestCase):

    def test_blink_sample_is_not_overwritten_by_an_event(self):
        """ Guards D-5: an event spanning blink samples leaves them as BLINK. """
        labels = np.full(20, EventLabelEnum.UNDEFINED, dtype=np.int8)
        labels[8:12] = EventLabelEnum.BLINK
        events = [{"start_time": 0.005, "end_time": 0.015, "label": "SACC"}]
        out = REMoDNaVDetector._events_to_labels(labels, events, 1000.0, {"SACC": EventLabelEnum.SACCADE})
        self.assertTrue(all(out[8:12] == EventLabelEnum.BLINK))
        self.assertTrue(all(out[5:8] == EventLabelEnum.SACCADE))
        self.assertTrue(all(out[12:15] == EventLabelEnum.SACCADE))

    def test_spans_are_end_exclusive(self):
        """ Guards D-24: adjacent events do not share their boundary sample, so widths equal end minus start. """
        labels = np.full(20, EventLabelEnum.UNDEFINED, dtype=np.int8)
        events = [
            {"start_time": 0.000, "end_time": 0.010, "label": "SACC"},
            {"start_time": 0.010, "end_time": 0.015, "label": "FIXA"},
        ]
        mapping = {"SACC": EventLabelEnum.SACCADE, "FIXA": EventLabelEnum.FIXATION}
        out = REMoDNaVDetector._events_to_labels(labels, events, 1000.0, mapping)
        self.assertEqual(10, int(np.sum(out == EventLabelEnum.SACCADE)))
        self.assertEqual(5, int(np.sum(out == EventLabelEnum.FIXATION)))
        self.assertEqual(EventLabelEnum.UNDEFINED, out[15])


class TestFrozenDefaultsFollowLiveConfig(unittest.TestCase):
    """
    D-13: IDTDetector/NHDetector/REMoDNaVDetector's config-derived defaults used to be bound as default values
    at class-definition time, so `set_event_configurations` silently had no effect on detectors constructed
    with defaults afterward - same mechanism as C-26 (Event.py), different file, not fixed by that patch.
    """

    def setUp(self):
        import copy
        import peyes._DataModels.config as cnfg
        self._cnfg = cnfg
        self._event_mapping = copy.deepcopy(cnfg.EVENT_MAPPING)

    def tearDown(self):
        self._cnfg.EVENT_MAPPING.clear()
        self._cnfg.EVENT_MAPPING.update(self._event_mapping)

    def test_idt_window_duration_follows_the_setter(self):
        import peyes
        peyes.set_event_configurations(EventLabelEnum.FIXATION, min_duration=1234)
        det = IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        self.assertEqual(1234, det._window_duration)
        self.assertEqual(1234, IDTDetector.get_default_params()["window_duration"])

    def test_nh_duration_defaults_follow_the_setters(self):
        import peyes
        peyes.set_event_configurations(EventLabelEnum.SACCADE, min_duration=111)
        peyes.set_event_configurations(EventLabelEnum.FIXATION, min_duration=222)
        peyes.set_event_configurations(EventLabelEnum.PSO, max_duration=333)
        det = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        self.assertEqual(2 * 111, det._filter_duration)
        self.assertEqual(111, det._min_saccade_duration)
        self.assertEqual(222, det._min_fixation_duration)
        self.assertEqual(333, det._max_pso_duration)
        defaults = NHDetector.get_default_params()
        self.assertEqual(2 * 111, defaults["filter_duration_ms"])
        self.assertEqual(111, defaults["min_saccade_duration"])
        self.assertEqual(222, defaults["min_fixation_duration"])
        self.assertEqual(333, defaults["max_pso_duration"])

    def test_remodnav_duration_defaults_follow_the_setters(self):
        import peyes
        peyes.set_event_configurations(EventLabelEnum.SACCADE, min_duration=111)
        peyes.set_event_configurations(EventLabelEnum.SMOOTH_PURSUIT, min_duration=222)
        peyes.set_event_configurations(EventLabelEnum.FIXATION, min_duration=333)
        peyes.set_event_configurations(EventLabelEnum.BLINK, min_duration=444)
        peyes.set_event_configurations(EventLabelEnum.PSO, max_duration=555)
        det = REMoDNaVDetector(
            missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, show_warnings=False,
        )
        self.assertEqual(111, det._min_saccade_duration_ms)
        self.assertEqual(222, det._min_smooth_pursuit_duration_ms)
        self.assertEqual(333, det._min_fixation_duration_ms)
        self.assertEqual(444, det._min_blink_duration_ms)
        self.assertEqual(555, det._max_pso_duration_ms)
        defaults = REMoDNaVDetector.get_default_params()
        self.assertEqual(111, defaults["min_saccade_duration"])
        self.assertEqual(222, defaults["min_smooth_pursuit_duration"])
        self.assertEqual(333, defaults["min_fixation_duration"])
        self.assertEqual(444, defaults["min_blink_duration"])
        self.assertEqual(555, defaults["max_pso_duration"])

    def test_explicit_argument_still_overrides_the_live_default(self):
        """ The None-sentinel resolution must not swallow an explicitly-passed value. """
        import peyes
        peyes.set_event_configurations(EventLabelEnum.FIXATION, min_duration=1234)
        det = IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, window_duration=99)
        self.assertEqual(99, det._window_duration)


class TestUniformEndExclusivePolicyAndNoTransitionGaps(unittest.TestCase):

    def test_nh_saccade_to_pso_to_fixation_has_no_gap_and_uses_end_exclusive_spans(self):
        nh = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        nh._sr = 500.0
        v = np.full(60, 10.0)
        v[10:20] = 300.0
        v[20], v[21], v[22], v[23], v[24], v[25], v[26] = 60.0, 70.0, 40.0, 20.0, 30.0, 12.0, 11.0
        sac_info = {0: (10, 15, 20, 50.0)}
        pso_info = nh._detect_psos(v, sac_info)
        self.assertEqual((20, 23, False), tuple(pso_info[0]))
        out = NHDetector._classify_samples(
            np.full(len(v), EventLabelEnum.UNDEFINED, dtype=np.int8),
            np.zeros(len(v), dtype=bool), sac_info, pso_info, True,
        )
        self.assertTrue(np.all(out[:10] == EventLabelEnum.FIXATION))
        self.assertTrue(np.all(out[10:20] == EventLabelEnum.SACCADE))
        self.assertTrue(np.all(out[20:23] == EventLabelEnum.PSO))
        self.assertTrue(np.all(out[23:] == EventLabelEnum.FIXATION))
        self.assertNotIn(EventLabelEnum.UNDEFINED, out)

    def test_nh_enforces_min_fixation_duration_and_init_rejects_negative_durations(self):
        t, x, y = _make_trial_at_rate(500.0, num_saccades=3, seed=4)
        nh = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, min_fixation_duration=500.0)
        labels, _ = nh.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        for lbl, cnt in _label_runs(labels):
            if lbl == EventLabelEnum.FIXATION:
                self.assertGreaterEqual(cnt, nh.min_fixation_samples)
        for cls in (NHDetector, REMoDNaVDetector):
            for kw in ("min_saccade_duration", "min_fixation_duration", "max_pso_duration"):
                with self.assertRaises(ValueError):
                    cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **{kw: -5.0})

    def test_interior_transitions_across_detectors_have_no_spurious_undefined_gaps(self):
        detectors = [
            IVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0),
            IVVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0),
            IDTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7),
            IDVTDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, dispersion_threshold=2.7),
            EngbertDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0),
            NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0),
            REMoDNaVDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, show_warnings=False),
        ]
        # the glissade trial gives NH PSOs, so its saccade-to-PSO adjacency is actually checked
        trials = {
            "no_pso": _make_trial_at_rate(500.0, num_saccades=4, seed=11),
            "glissades": _make_trial_at_rate(500.0, num_saccades=4, seed=11, pso_overshoot_deg=0.8),
        }
        for trial_name, (t, x, y) in trials.items():
            for det in detectors:
                with self.subTest(trial=trial_name, detector=det.name):
                    det._sr = 500.0
                    raw = det._detect_impl(
                        t, x.copy(), y.copy(),
                        np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8),
                        _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM,
                    )
                    runs = _label_runs(raw)
                    if trial_name == "glissades" and isinstance(det, NHDetector):
                        self.assertIn(EventLabelEnum.PSO, raw)
                    for idx_r, (lbl, _) in enumerate(runs):
                        if lbl == EventLabelEnum.PSO and idx_r > 0:
                            self.assertEqual(
                                EventLabelEnum.SACCADE, runs[idx_r - 1][0],
                                f"{det.name}: a PSO must directly follow a saccade, not {runs[idx_r - 1][0]!r}",
                            )
                    interior = runs[1:-1] if len(runs) > 2 else []
                    for idx_r, (lbl, cnt) in enumerate(interior, start=1):
                        if lbl == EventLabelEnum.UNDEFINED:
                            left_lbl, right_lbl = runs[idx_r - 1][0], runs[idx_r + 1][0]
                            self.assertNotEqual(
                                (left_lbl, right_lbl),
                                (EventLabelEnum.SACCADE, EventLabelEnum.PSO),
                                f"{det.name} left a {cnt}-sample SACCADE-to-PSO gap",
                            )
                            if not isinstance(det, REMoDNaVDetector):
                                self.fail(f"{det.name}._detect_impl left an interior {cnt}-sample UNDEFINED gap")


if __name__ == "__main__":
    unittest.main()
