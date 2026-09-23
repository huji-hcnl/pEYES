"""
Verifies MergedIDVTDetector actually combines D-10 (via production IDTDetector), D-11, and D-29 - not just one
or two of them. Diagnostic-only code (see merged_corrected.py's module docstring) - scoped to analysis/, not
part of the `tests/` suite that covers the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_merged_corrected
"""
import unittest

import numpy as np

from peyes._DataModels.Detector import IDVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.pixel_utils import visual_angle_to_pixels
from analysis._phase_e.ivt_ivvt_corrected import velocity_threshold_to_px
from analysis._phase_e.merged_corrected import MergedIDVTDetector

_REAL_VIEWER_DISTANCE_CM = 67.0
_REAL_PIXEL_SIZE_CM = 0.037824


def _make_idvt(cls=IDVTDetector, **kwargs):
    kwargs.setdefault("dispersion_threshold", 2.7)
    kwargs.setdefault("window_duration", 55.0)
    kwargs.setdefault("saccade_velocity_threshold", 45.0)
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)


class TestD29PresentInMergedIDVT(unittest.TestCase):
    """ MergedIDVTDetector's saccade boundary must use the corrected (lower) threshold, not production's.

    At real article hyperparameters (dispersion_threshold=2.7deg, window_duration=55ms), IDT's own
    dispersion-implied velocity threshold (~1518 px/s at real geometry, confirmed by direct calculation) sits
    *above* the entire buggy-vs-corrected D-29 gap (~1391-1467 px/s) - IDT's `is_fixation` gate never lets a
    sustained borderline-D-29 velocity register as non-fixation at all, since `is_saccade = (ivt==SACCADE) &
    ~is_fixation` masks IVT's opinion whenever IDT calls the window a fixation. So this test uses a tiny
    `dispersion_threshold` (not the real value) to neutralize IDT's gate specifically, isolating the IVT-half's
    contribution to IDVT's combined decision - the real geometry (vd/ps) is kept for the velocity threshold
    itself, only IDT's own threshold is detuned. """

    def test_borderline_velocity_is_saccade_under_merged_but_not_production(self):
        buggy_threshold = visual_angle_to_pixels(45.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM, False)
        corrected_threshold = velocity_threshold_to_px(45.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        borderline_velocity = (buggy_threshold + corrected_threshold) / 2

        sr = 500.0
        n = 30
        t = np.arange(n) * (1000.0 / sr)
        step_px = borderline_velocity * (1000.0 / sr) / 1000.0
        x = 500.0 + step_px * np.arange(n)
        y = np.full(n, 500.0)
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)

        production = _make_idvt(IDVTDetector, dispersion_threshold=0.001)
        production._sr = sr
        production_labels = production._detect_impl(t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)

        merged = _make_idvt(MergedIDVTDetector, dispersion_threshold=0.001)
        merged._sr = sr
        merged_labels = merged._detect_impl(t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)

        self.assertTrue(all(production_labels[1:] != EventLabelEnum.SACCADE), "test assumption: production misses this")
        self.assertTrue(all(merged_labels[1:] == EventLabelEnum.SACCADE), "D-29's fix must be present in the merge")


class TestD11PresentInMergedIDVT(unittest.TestCase):
    """ A NaN-velocity sample (first sample) that IDT calls non-fixation must not default to SMOOTH_PURSUIT. """

    def test_first_sample_not_swept_into_smooth_pursuit(self):
        n = 30
        t = np.arange(n) * 2.0  # 500Hz
        x = np.full(n, 500.0)
        y = np.full(n, 500.0)
        x[0] += 1000.0  # large jump at sample 0: IDT's first window fails dispersion immediately -> SACCADE,
        # but sample 0's own velocity is unconditionally NaN (first-sample convention), so IVT can't classify it
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)

        production = _make_idvt(IDVTDetector)
        production._sr = 500.0
        production_labels = production._detect_impl(t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertEqual(
            EventLabelEnum.SMOOTH_PURSUIT, production_labels[0], "test assumption: production's D-11 bug applies here"
        )

        merged = _make_idvt(MergedIDVTDetector)
        merged._sr = 500.0
        merged_labels = merged._detect_impl(t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertEqual(EventLabelEnum.UNDEFINED, merged_labels[0], "D-11's fix must be present in the merge")


class TestD10PresentInMergedIDVT(unittest.TestCase):
    """ D-10 comes for free via production IDTDetector - smoke-check the trailing-sample behavior is inherited. """

    def test_no_undefined_tail_on_a_plain_fixation_trial(self):
        n = 40
        t = np.arange(n) * 2.0
        x = np.full(n, 500.0)
        y = np.full(n, 500.0)
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
        merged = _make_idvt(MergedIDVTDetector)
        merged._sr = 500.0
        result = merged._detect_impl(t, x, y, labels, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertTrue(all(result == EventLabelEnum.FIXATION))


class TestSmokeEndToEnd(unittest.TestCase):

    def test_merged_idvt_detects_without_crash(self):
        rng = np.random.default_rng(11)
        n = 300
        t = np.arange(n) * 2.0
        x = np.cumsum(rng.normal(0, 3, size=n)) + 500
        y = np.cumsum(rng.normal(0, 3, size=n)) + 500
        idx = rng.integers(0, n - 10)
        x[idx:idx + 10] += np.arange(10) * 50.0
        labels, _ = _make_idvt(MergedIDVTDetector).detect(t, x, y, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)


if __name__ == "__main__":
    unittest.main()
