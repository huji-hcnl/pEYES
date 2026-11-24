"""
Verifies the C-1 fix (event_velocity_corrected.py) before it's trusted for any large-scale comparison
(analysis/_phase_e/event_velocity_impact.py). Diagnostic-only code (see event_velocity_corrected.py's module
docstring) - scoped to analysis/, not part of the `tests/` suite that covers the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_event_velocity_corrected
"""
import unittest

import numpy as np

from peyes._DataModels.Detector import NHDetector
from peyes._DataModels.Event import FixationEvent
from peyes._utils.pixel_utils import pixels_to_visual_angle
import peyes
from analysis._phase_e.event_velocity_corrected import CorrectedFixationEvent, create_corrected_events, px_to_deg_constant

_VIEWER_DISTANCE_CM = 67.0  # real Lund2013 geometry - read from the dataset itself, not a hardcoded loader constant
_PIXEL_SIZE_CM = 0.037824


class TestPixelUnitUnchanged(unittest.TestCase):
    """ C-1 only touches the deg/rad branches of velocities()/accelerations() - the raw px/s (px/s^2) values
    must stay bit-identical to production, since they're computed by the same unmodified `calculate_velocities`/
    `calculate_accelerations` calls. """

    def test_px_velocities_and_accelerations_are_bit_identical(self):
        t = np.arange(30) * 2.0
        rng = np.random.default_rng(1)
        x = np.cumsum(rng.normal(0, 5, size=30)) + 500
        y = np.cumsum(rng.normal(0, 5, size=30)) + 500
        buggy = FixationEvent(t=t, x=x, y=y, viewer_distance=_VIEWER_DISTANCE_CM, pixel_size=_PIXEL_SIZE_CM)
        fixed = CorrectedFixationEvent(t=t, x=x, y=y, viewer_distance=_VIEWER_DISTANCE_CM, pixel_size=_PIXEL_SIZE_CM)
        np.testing.assert_array_equal(buggy.velocities('px'), fixed.velocities('px'))
        np.testing.assert_array_equal(buggy.accelerations('px'), fixed.accelerations('px'))


class TestSaturationFixed(unittest.TestCase):
    """ C-1: at high pixel-speeds, the buggy `deg` value asymptotes near 180 regardless of true speed - the fix
    must scale linearly with speed instead. Reuses tests/unit_tests/data_models/test_event.py::test_velocity's
    own fixture (pixel_size=viewer_distance=1, constant 5000 px/s). """

    _PS, _VD = 1, 1

    def test_corrected_velocity_scales_linearly_instead_of_saturating(self):
        t = np.arange(21)
        x = np.full(21, 40)
        y = np.hstack([np.arange(50, 0, -5), np.arange(0, 51, 5)])
        buggy = FixationEvent(t=t, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)
        fixed = CorrectedFixationEvent(t=t, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)

        buggy_deg = buggy.velocities('deg')
        fixed_deg = fixed.velocities('deg')
        self.assertTrue(np.nanmax(buggy_deg) < 180, "test assumption: the bug saturates near the 180 deg/s ceiling")

        expected_fixed = 5000 * px_to_deg_constant(self._VD, self._PS)
        self.assertGreater(expected_fixed, 180, "test assumption: the true value is well past where the bug saturates")
        np.testing.assert_allclose(fixed_deg[1:], expected_fixed, rtol=1e-9)
        self.assertGreater(fixed_deg[1], buggy_deg[1] * 10, "fixed value must not be compressed like the buggy one")

    def test_rad_unit_is_deg2rad_of_the_fixed_value(self):
        t = np.arange(21)
        x = np.full(21, 40)
        y = np.hstack([np.arange(50, 0, -5), np.arange(0, 51, 5)])
        fixed = CorrectedFixationEvent(t=t, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)
        np.testing.assert_allclose(fixed.velocities('rad'), np.deg2rad(fixed.velocities('deg')))

    def test_invalid_unit_still_raises(self):
        t = np.arange(5)
        fixed = CorrectedFixationEvent(t=t, pixel_size=self._PS, viewer_distance=self._VD)
        self.assertRaises(ValueError, fixed.velocities, 'foobar')
        self.assertRaises(ValueError, fixed.accelerations, 'foobar')


class TestMatchesNHDetectorReferenceFormula(unittest.TestCase):
    """ C-1's fix is exactly the linear-constant trick NHDetector._velocities_and_accelerations already uses for
    this same px-rate -> deg-rate conversion (see event_velocity_corrected.py's module docstring) - verify
    px_to_deg_constant reproduces NH's own reference formula call, and that a noiseless constant-velocity trial
    (where a raw finite difference and a Savitzky-Golay derivative coincide) yields the same deg/s value through
    both code paths. """

    def test_constant_matches_nhdetectors_own_formula(self):
        self.assertEqual(
            px_to_deg_constant(_VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM),
            pixels_to_visual_angle(1, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM, False),
        )

    def test_linear_motion_velocity_matches_nhdetector_away_from_first_sample(self):
        sr = 500.0
        n = 200
        t = np.arange(n) * (1000.0 / sr)
        speed_px_per_s = 2000.0
        x = 500.0 + speed_px_per_s * (t / 1000.0)  # constant-velocity ramp, no noise
        y = np.full(n, 500.0)

        nh = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        nh._sr = sr
        nh_v, _ = nh._velocities_and_accelerations(x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)

        event = CorrectedFixationEvent(t=t, x=x, y=y, viewer_distance=_VIEWER_DISTANCE_CM, pixel_size=_PIXEL_SIZE_CM)
        event_v = event.velocities(unit='deg')

        # a perfectly linear ramp's derivative is recovered exactly by both a raw finite difference and a
        # Savitzky-Golay fit (order >= 1) at every index - only Event's index 0 is unconditionally NaN.
        np.testing.assert_allclose(event_v[1:], nh_v[1:], rtol=1e-6, atol=1e-6)


class TestNothingElseChanged(unittest.TestCase):
    """ Only velocities()/accelerations() (and their dependents) should differ - every other property must be
    untouched, since it's inherited unchanged from BaseEvent. """

    def test_non_velocity_properties_match_production(self):
        t = np.arange(21)
        x = np.full(21, 40.0)
        y = np.hstack([np.arange(50, 0, -5), np.arange(0, 51, 5)]).astype(float)
        buggy = FixationEvent(t=t, x=x, y=y, viewer_distance=_VIEWER_DISTANCE_CM, pixel_size=_PIXEL_SIZE_CM)
        fixed = CorrectedFixationEvent(t=t, x=x, y=y, viewer_distance=_VIEWER_DISTANCE_CM, pixel_size=_PIXEL_SIZE_CM)
        for attr in (
                "duration", "distance", "amplitude", "azimuth", "cumulative_distance", "cumulative_amplitude",
                "x_dispersion", "y_dispersion", "dispersion", "ellipse_area", "center_pixel", "pixel_std",
                "num_samples",
        ):
            self.assertEqual(getattr(buggy, attr), getattr(fixed, attr), f"`{attr}` must be unaffected by the fix")


class TestMatchingAndAlignmentMetricsUnaffected(unittest.TestCase):
    """ C-1 only changes a value derived after an event is already fully formed (its velocity/acceleration) - it
    never touches labels or event start/end times, so anything built from those (peyes.match, and everything in
    peyes.alignment_metrics/sample_metrics, including d-prime) must be bit-identical whether or not the fix is
    applied. Verified here on synthetic data with a genuine high-speed saccade (so the fix actually changes
    peak_velocity) and a deliberate few-sample onset/offset mismatch between "gt" and "pred" (so matching has
    real work to do, not a vacuous case) - also verified against real Lund2013 data (RA vs. MN, all image
    trials with both raters, 4 matching schemes, onset/offset signal-detection metrics with 10 thresholds):
    every comparison was bit-identical, max abs diff 0.0 on every column. """

    @staticmethod
    def _build(label_seq_gt, label_seq_pred, viewer_distance=67.0, pixel_size=0.037824):
        t = np.arange(len(label_seq_gt)) * 2.0  # 500Hz
        x = np.full(len(label_seq_gt), 500.0)
        y = np.full(len(label_seq_gt), 500.0)
        x[20:26] += np.arange(6) * 200.0  # a genuine high-speed saccade segment
        pupil = np.full(len(label_seq_gt), np.nan)
        gt_buggy = peyes.create_events(label_seq_gt, t, x, y, pupil, viewer_distance, pixel_size)
        pred_buggy = peyes.create_events(label_seq_pred, t, x, y, pupil, viewer_distance, pixel_size)
        gt_fixed = create_corrected_events(label_seq_gt, t, x, y, pupil, viewer_distance, pixel_size)
        pred_fixed = create_corrected_events(label_seq_pred, t, x, y, pupil, viewer_distance, pixel_size)
        return gt_buggy, pred_buggy, gt_fixed, pred_fixed

    def test_peak_velocity_actually_differs_test_assumption(self):
        gt_buggy, _, gt_fixed, _ = self._build([1.0] * 20 + [2.0] * 6 + [1.0] * 20, [1.0] * 20 + [2.0] * 6 + [1.0] * 20)
        saccade_buggy = next(e for e in gt_buggy if e.label.value == 2)
        saccade_fixed = next(e for e in gt_fixed if e.label.value == 2)
        self.assertNotEqual(saccade_buggy.peak_velocity, saccade_fixed.peak_velocity)

    def test_match_is_bit_identical(self):
        gt_labels = [1.0] * 20 + [2.0] * 6 + [1.0] * 20
        pred_labels = [1.0] * 18 + [2.0] * 8 + [1.0] * 20  # onset/offset shifted a few samples vs. gt
        gt_buggy, pred_buggy, gt_fixed, pred_fixed = self._build(gt_labels, pred_labels)
        for match_by in ("iou", "onset", "offset", "max overlap", "window"):
            kwargs = {"max_onset_difference": 20, "max_offset_difference": 20} if match_by == "window" else {}
            m_buggy = peyes.match(gt_buggy, pred_buggy, match_by=match_by, **kwargs)
            m_fixed = peyes.match(gt_fixed, pred_fixed, match_by=match_by, **kwargs)
            sig_buggy = {(g.start_time, g.end_time): (p.start_time, p.end_time) for g, p in m_buggy.items()}
            sig_fixed = {(g.start_time, g.end_time): (p.start_time, p.end_time) for g, p in m_fixed.items()}
            self.assertEqual(sig_buggy, sig_fixed, f"match_by={match_by!r} must be unaffected by the fix")

    def test_onset_offset_detection_metrics_are_bit_identical(self):
        gt_labels = [1.0] * 20 + [2.0] * 6 + [1.0] * 20
        pred_labels = [1.0] * 18 + [2.0] * 8 + [1.0] * 20
        gt_buggy, pred_buggy, gt_fixed, pred_fixed = self._build(gt_labels, pred_labels)
        for fn_name in ("onset_detection_metrics", "offset_detection_metrics"):
            fn = getattr(peyes.alignment_metrics, fn_name)
            buggy_df = fn(gt_buggy, pred_buggy, threshold=[2, 5, 10], sampling_rate=500.0)
            fixed_df = fn(gt_fixed, pred_fixed, threshold=[2, 5, 10], sampling_rate=500.0)
            diff = (buggy_df - fixed_df).abs()
            max_diff = diff.max().max()
            self.assertTrue(
                max_diff == 0 or np.isnan(max_diff),
                f"{fn_name} (incl. d_prime/recall/precision) must be unaffected by the fix, got max diff {max_diff}",
            )


class TestCreateCorrectedEvents(unittest.TestCase):
    """ create_corrected_events must mirror peyes.create_events' dispatch (same event boundaries/count/labels,
    from raw float label codes like a dataset column would carry) and differ only in velocity/acceleration. """

    def test_same_event_boundaries_as_production_only_velocity_differs(self):
        t = np.arange(40) * 2.0
        x = np.full(40, 500.0)
        y = np.full(40, 500.0)
        x[20:] += np.arange(20) * 50.0  # a clear high-speed segment in the back half
        labels = np.array([1.0] * 20 + [2.0] * 20)  # float codes, as a dataset column would carry

        buggy = peyes.create_events(
            labels=labels, t=t, x=x, y=y, pupil=np.full(40, np.nan),
            viewer_distance=_VIEWER_DISTANCE_CM, pixel_size=_PIXEL_SIZE_CM,
        )
        fixed = create_corrected_events(
            labels=labels, t=t, x=x, y=y, pupil=np.full(40, np.nan),
            viewer_distance=_VIEWER_DISTANCE_CM, pixel_size=_PIXEL_SIZE_CM,
        )
        self.assertEqual([e.label for e in buggy], [e.label for e in fixed])
        self.assertEqual([e.num_samples for e in buggy], [e.num_samples for e in fixed])
        for b, f in zip(buggy, fixed):
            self.assertEqual(b.duration, f.duration)
        self.assertNotEqual(buggy[1].peak_velocity, fixed[1].peak_velocity, "the fast segment must actually differ")


if __name__ == "__main__":
    unittest.main()
