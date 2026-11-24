"""
Verifies CorrectedIVTDetector/CorrectedIVVTDetector/CorrectedIDVTDetectorD29 before they're trusted for any
large-scale comparison (analysis/_phase_e/ivt_ivvt_impact.py). Diagnostic-only code (see ivt_ivvt_corrected.py's
docstring) - scoped to analysis/, not part of the `tests/` suite that covers the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_ivt_ivvt_corrected
"""
import unittest

import numpy as np

from peyes._DataModels.Detector import IVTDetector, IVVTDetector, IDVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.pixel_utils import visual_angle_to_pixels
from analysis._phase_e.ivt_ivvt_corrected import (
    CorrectedIVTDetector, CorrectedIVVTDetector, CorrectedIDVTDetectorD29, velocity_threshold_to_px,
)

_REAL_VIEWER_DISTANCE_CM = 67.0
_REAL_PIXEL_SIZE_CM = 0.037824


def _make_ivt(cls=IVTDetector, **kwargs):
    kwargs.setdefault("saccade_velocity_threshold", 45.0)
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)


def _make_ivvt(cls=IVVTDetector, **kwargs):
    kwargs.setdefault("saccade_velocity_threshold", 45.0)
    kwargs.setdefault("smooth_pursuit_velocity_threshold", 26.0)
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)


def _make_idvt(cls=IDVTDetector, **kwargs):
    kwargs.setdefault("dispersion_threshold", 2.7)
    kwargs.setdefault("window_duration", 10.0)
    kwargs.setdefault("saccade_velocity_threshold", 45.0)
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)


def _make_constant_velocity_trial(velocity_px_per_s, n=30, sr=500.0):
    """ Every interior sample moves at exactly `velocity_px_per_s` - _detect_impl labels samples independently
    (no duration merging happens until later in detect()'s pipeline), so this gives a fully deterministic,
    uniform label across the trial. """
    dt_ms = 1000.0 / sr
    t = np.arange(n) * dt_ms
    step_px = velocity_px_per_s * (dt_ms / 1000.0)
    x = 500.0 + step_px * np.arange(n)
    y = np.full(n, 500.0)
    return t, x, y


class TestVelocityThresholdToPx(unittest.TestCase):
    """ D-29's own CODE_REVIEW.md entry already computed and recorded these exact percentages at real Lund2013
    geometry - this locks in that `velocity_threshold_to_px` reproduces them. """

    def test_matches_documented_percentages_at_real_geometry(self):
        for threshold_deg, expected_pct_too_high in ((45.0, 5.5), (26.0, 1.75)):
            buggy = visual_angle_to_pixels(threshold_deg, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM, False)
            corrected = velocity_threshold_to_px(threshold_deg, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
            pct_too_high = 100 * (buggy - corrected) / corrected
            self.assertAlmostEqual(pct_too_high, expected_pct_too_high, places=1)


class TestD29ChangesClassificationOnBorderlineData(unittest.TestCase):
    """ D-29's fix must actually change SACCADE/SMOOTH_PURSUIT/FIXATION assignment for velocities between the
    buggy and corrected threshold - not just adjust reported metadata. """

    def test_ivt_saccade_boundary_flips(self):
        # buggy-too-high only holds in the realistic small-angle regime (confirmed in
        # TestVelocityThresholdToPx) - use real Lund2013 geometry, not an arbitrary vd/ps=1 convenience value,
        # since at extreme geometries (e.g. vd=ps=1, where 1px subtends 53 degrees) the two formulas can even
        # invert which one is larger.
        buggy_threshold = visual_angle_to_pixels(45.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM, False)
        corrected_threshold = velocity_threshold_to_px(45.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertGreater(buggy_threshold, corrected_threshold, "test assumption: buggy threshold is too high")
        borderline_velocity = (buggy_threshold + corrected_threshold) / 2
        t, x, y = _make_constant_velocity_trial(borderline_velocity)
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)

        buggy_labels = _make_ivt(IVTDetector)._detect_impl(
            t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        )
        fixed_labels = _make_ivt(CorrectedIVTDetector)._detect_impl(
            t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        )
        self.assertTrue(all(buggy_labels[1:] == EventLabelEnum.FIXATION), "buggy threshold too high to catch this")
        self.assertTrue(all(fixed_labels[1:] == EventLabelEnum.SACCADE), "corrected threshold should catch this")

    def test_ivvt_smooth_pursuit_boundary_flips(self):
        buggy_threshold = visual_angle_to_pixels(26.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM, False)
        corrected_threshold = velocity_threshold_to_px(26.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertGreater(buggy_threshold, corrected_threshold, "test assumption: buggy threshold is too high")
        borderline_velocity = (buggy_threshold + corrected_threshold) / 2
        t, x, y = _make_constant_velocity_trial(borderline_velocity)
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)

        buggy_labels = _make_ivvt(IVVTDetector)._detect_impl(
            t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        )
        fixed_labels = _make_ivvt(CorrectedIVVTDetector)._detect_impl(
            t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        )
        self.assertTrue(all(buggy_labels[1:] == EventLabelEnum.FIXATION), "buggy SP threshold too high to catch this")
        self.assertTrue(
            all(fixed_labels[1:] == EventLabelEnum.SMOOTH_PURSUIT), "corrected SP threshold should catch this"
        )


class TestCorrectedIVVTUsesFixedSaccadeLogic(unittest.TestCase):
    """ CorrectedIVVTDetector must not silently keep using the buggy saccade threshold via a plain super() call -
    its fixation/saccade half must match CorrectedIVTDetector's own output exactly. """

    def test_saccade_half_matches_corrected_ivt_exactly(self):
        buggy_threshold = visual_angle_to_pixels(45.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM, False)
        corrected_threshold = velocity_threshold_to_px(45.0, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        borderline_velocity = (buggy_threshold + corrected_threshold) / 2
        t, x, y = _make_constant_velocity_trial(borderline_velocity)
        labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)

        ivt_labels = _make_ivt(CorrectedIVTDetector)._detect_impl(
            t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        )
        ivvt_labels = _make_ivvt(CorrectedIVVTDetector)._detect_impl(
            t, x, y, labels.copy(), _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        )
        self.assertTrue(all(ivt_labels[1:] == EventLabelEnum.SACCADE))
        self.assertTrue(all(ivvt_labels[1:] == EventLabelEnum.SACCADE), "IVVT must inherit the fixed saccade call")


class TestNoUnintendedDrift(unittest.TestCase):
    """ Away from the threshold boundary, corrected must match the original exactly - any disagreement there
    would mean a transcription error in the copy-and-modify, not just the fix's intended effect. """

    def test_far_from_threshold_ivt_ivvt_idvt_agree_bit_for_bit(self):
        rng = np.random.default_rng(7)
        vd, ps = _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        for _ in range(20):
            # velocities either clearly below both thresholds (fixation-range) or clearly above both
            # (saccade-range) - never near the boundary where buggy/corrected are meant to disagree
            velocity = float(rng.choice([1.0, 1e6]))
            n = int(rng.integers(20, 60))
            t, x, y = _make_constant_velocity_trial(velocity, n=n)
            noise = rng.normal(0, 1e-6, size=len(x))
            x = x + noise
            labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)

            buggy_ivt = _make_ivt(IVTDetector)._detect_impl(t, x, y, labels.copy(), vd, ps)
            fixed_ivt = _make_ivt(CorrectedIVTDetector)._detect_impl(t, x, y, labels.copy(), vd, ps)
            np.testing.assert_array_equal(buggy_ivt, fixed_ivt)

            buggy_ivvt = _make_ivvt(IVVTDetector)._detect_impl(t, x, y, labels.copy(), vd, ps)
            fixed_ivvt = _make_ivvt(CorrectedIVVTDetector)._detect_impl(t, x, y, labels.copy(), vd, ps)
            np.testing.assert_array_equal(buggy_ivvt, fixed_ivvt)

            # IDT/IDVT's dispersion half needs self.sr set (normally only set by .detect()'s own flow)
            buggy_idvt_det = _make_idvt(IDVTDetector)
            buggy_idvt_det._sr = 1000.0 / (t[1] - t[0])
            fixed_idvt_det = _make_idvt(CorrectedIDVTDetectorD29)
            fixed_idvt_det._sr = buggy_idvt_det._sr
            buggy_idvt = buggy_idvt_det._detect_impl(t, x, y, labels.copy(), vd, ps)
            fixed_idvt = fixed_idvt_det._detect_impl(t, x, y, labels.copy(), vd, ps)
            np.testing.assert_array_equal(buggy_idvt, fixed_idvt)


class TestSmokeEndToEnd(unittest.TestCase):

    def _make_trial(self, seed=1):
        rng = np.random.default_rng(seed)
        n = 300
        t = np.arange(n) * 2.0
        x = np.cumsum(rng.normal(0, 3, size=n)) + 500
        y = np.cumsum(rng.normal(0, 3, size=n)) + 500
        idx = rng.integers(0, n - 10)
        x[idx:idx + 10] += np.arange(10) * 50.0  # a clear high-speed segment
        return t, x, y

    def test_corrected_ivt_detects_both_labels(self):
        t, x, y = self._make_trial()
        labels, _ = _make_ivt(CorrectedIVTDetector).detect(t, x, y, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)

    def test_corrected_ivvt_detects_without_crash(self):
        t, x, y = self._make_trial(seed=2)
        labels, _ = _make_ivvt(CorrectedIVVTDetector).detect(t, x, y, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)

    def test_corrected_idvt_d29_detects_without_crash(self):
        t, x, y = self._make_trial(seed=3)
        labels, _ = _make_idvt(CorrectedIDVTDetectorD29).detect(
            t, x, y, _REAL_VIEWER_DISTANCE_CM, _REAL_PIXEL_SIZE_CM
        )
        self.assertIn(EventLabelEnum.FIXATION, labels)


if __name__ == "__main__":
    unittest.main()
