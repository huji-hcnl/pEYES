import unittest
import warnings

import numpy as np

import peyes._utils.constants as cnst
from peyes._DataModels.Detector import NHDetector
from peyes._DataModels.Event import (
    BaseEvent, FixationEvent, SaccadeEvent, PSOEvent, SmoothPursuitEvent, BlinkEvent
)
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.pixel_utils import pixels_to_visual_angle


class TestEvent(unittest.TestCase):
    _PS, _VD = 1, 1

    def test_init(self):
        t = np.arange(20)
        x = np.sin(np.pi * t / 10)
        y = np.cos(np.pi * t / 10)
        self.assertRaises(ValueError, FixationEvent, t=t, x=x, y=y[:-1])
        self.assertRaises(ValueError, FixationEvent, t=t, x=x, y=y, pixel_size=-self._PS)
        self.assertRaises(ValueError, FixationEvent, t=t, x=x, y=y, viewer_distance=-self._VD)
        f1 = FixationEvent(t=t)
        f2 = FixationEvent(t=t, x=None, y=None)
        f3 = FixationEvent(t=t, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)
        self.assertTrue(f1 == f2)
        self.assertFalse(f1 == f3)
        self.assertEqual(str(f1), "FIXATION(19.0ms)")

    def test_make(self):
        t = np.arange(10)
        self.assertIsNone(BaseEvent.make(EventLabelEnum.UNDEFINED, t=t))
        for label, cls in [
            (EventLabelEnum.FIXATION, FixationEvent), (EventLabelEnum.SACCADE, SaccadeEvent),
            (EventLabelEnum.PSO, PSOEvent), (EventLabelEnum.SMOOTH_PURSUIT, SmoothPursuitEvent),
            (EventLabelEnum.BLINK, BlinkEvent),
        ]:
            event = BaseEvent.make(label, t=t)
            self.assertIsInstance(event, cls)
            self.assertEqual(event.label, label)
            self.assertEqual(len(event), len(t))

    def test_make_multiple(self):
        t = np.arange(6)
        labels = np.array([
            EventLabelEnum.FIXATION, EventLabelEnum.FIXATION, EventLabelEnum.SACCADE,
            EventLabelEnum.SACCADE, EventLabelEnum.UNDEFINED, EventLabelEnum.BLINK,
        ])
        events = BaseEvent.make_multiple(labels, t=t)
        # UNDEFINED chunks are dropped, contiguous same-label samples become one event
        self.assertEqual([e.label for e in events],
                         [EventLabelEnum.FIXATION, EventLabelEnum.SACCADE, EventLabelEnum.BLINK])
        self.assertEqual([len(e) for e in events], [2, 2, 1])
        self.assertRaises(ValueError, BaseEvent.make_multiple, labels, t[:-1])

    def test_properties(self):
        fix_x, fix_y = np.full(21, 40), np.hstack([np.arange(50, 0, -5), np.arange(0, 51, 5)])
        t = np.arange(21)
        f = FixationEvent(t=t, x=fix_x, y=fix_y, pixel_size=self._PS, viewer_distance=self._VD)
        self.assertEqual(f.label, EventLabelEnum.FIXATION)
        self.assertEqual(f.duration, 20)
        self.assertEqual(f.center_pixel, (np.nanmean(fix_x), np.nanmean(fix_y)))
        self.assertEqual(f.pixel_std, (np.nanstd(fix_x), np.nanstd(fix_y)))
        self.assertEqual(f.distance, 0.0)
        self.assertEqual(f.amplitude, 0.0)
        self.assertEqual(f.azimuth, 0.0)
        self.assertEqual(f.cumulative_distance, 100)
        self.assertEqual(f.cumulative_amplitude, pixels_to_visual_angle(100, self._VD, self._PS))
        self.assertEqual(f.x_dispersion, 0.0)
        self.assertEqual(f.y_dispersion, pixels_to_visual_angle(50, self._VD, self._PS))
        self.assertEqual(f.dispersion, pixels_to_visual_angle(50, self._VD, self._PS))

    def test_velocity(self):
        t, x, y = np.arange(21), np.full(21, 40), np.hstack([np.arange(50, 0, -5), np.arange(0, 51, 5)])
        expected_px_vel = np.full_like(t, 5000, dtype=float)
        f = FixationEvent(t=t, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)
        expected_px_vel[0] = np.nan  # first velocity is undefined
        self.assertTrue(np.allclose(f.velocities('px'), expected_px_vel, equal_nan=True))
        deg_per_px = pixels_to_visual_angle(1, self._VD, self._PS, False)
        expected_deg_vel = expected_px_vel * deg_per_px
        self.assertTrue(np.allclose(f.velocities('deg'), expected_deg_vel, equal_nan=True))
        self.assertTrue(np.allclose(f.velocities('deg/s'), expected_deg_vel, equal_nan=True))
        self.assertTrue(np.allclose(f.velocities('px/s'), expected_px_vel, equal_nan=True))
        self.assertTrue(np.allclose(f.velocities('rad'), np.deg2rad(expected_deg_vel), equal_nan=True))
        self.assertTrue(np.allclose(f.velocities('rad/s'), np.deg2rad(expected_deg_vel), equal_nan=True))
        self.assertRaises(ValueError, f.velocities, 'foobar')

    def test_velocity_scales_linearly_instead_of_saturating(self):
        """ Guards C-1: angular velocity must grow linearly with pixel speed, not saturate near 180 deg/s. """
        t, x, y = np.arange(21), np.full(21, 40), np.hstack([np.arange(50, 0, -5), np.arange(0, 51, 5)])
        f = FixationEvent(t=t, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)
        expected = 5000 * pixels_to_visual_angle(1, self._VD, self._PS, False)
        self.assertGreater(expected, 180)
        np.testing.assert_allclose(f.velocities('deg')[1:], expected, rtol=1e-9)
        np.testing.assert_allclose(f.velocities('rad'), np.deg2rad(f.velocities('deg')))

    def test_acceleration_deg_uses_linear_constant(self):
        """ Guards C-1: angular acceleration is the px/s^2 value times the linear per-pixel angle constant. """
        t = np.arange(30) * 2.0
        x = np.cumsum(np.arange(30) ** 2) + 100.0
        y = np.full(30, 50.0)
        f = SaccadeEvent(t=t, x=x, y=y, pixel_size=0.04, viewer_distance=67)
        deg_per_px = pixels_to_visual_angle(1, 67, 0.04, False)
        np.testing.assert_array_equal(f.accelerations('deg'), f.accelerations('px') * deg_per_px)
        np.testing.assert_array_equal(f.accelerations('deg/s^2'), f.accelerations('px/s^2') * deg_per_px)
        np.testing.assert_allclose(f.accelerations('rad'), np.deg2rad(f.accelerations('deg')), equal_nan=True)
        np.testing.assert_allclose(f.accelerations('rad/s^2'), np.deg2rad(f.accelerations('deg')), equal_nan=True)
        self.assertRaises(ValueError, f.accelerations, 'foobar')

    def test_linear_motion_velocity_matches_nh_detector(self):
        """ Guards C-1: deg/s of a noiseless ramp equals the one NHDetector derives with the same constant. """
        sr, n, vd, ps = 500.0, 200, 67.0, 0.037824
        t = np.arange(n) * (1000.0 / sr)
        x = 500.0 + 2000.0 * (t / 1000.0)
        y = np.full(n, 500.0)
        nh = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        nh._sr = sr
        nh_v, _ = nh._velocities_and_accelerations(x, y, vd, ps)
        event_v = FixationEvent(t=t, x=x, y=y, viewer_distance=vd, pixel_size=ps).velocities('deg')
        np.testing.assert_allclose(event_v[1:], nh_v[1:], rtol=1e-6, atol=1e-6)

    def test_velocity_features_without_finite_samples_are_nan_and_silent(self):
        """ Guards the NaN reductions: an event with no finite velocity gives NaN features without a RuntimeWarning. """
        e = SaccadeEvent(t=np.array([0.0]), x=np.array([10.0]), y=np.array([10.0]), viewer_distance=self._VD,
                         pixel_size=self._PS)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            values = [e.peak_velocity, e.median_velocity, e.min_velocity, e.peak_acceleration]
        self.assertTrue(all(np.isnan(v) for v in values))

    def test_overlaps(self):
        t, x, y = np.arange(21), np.full(21, 40), np.hstack([np.arange(50, 0, -5), np.arange(0, 51, 5)])
        f1 = FixationEvent(t=t, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)
        f2 = FixationEvent(t=t+10, x=x, y=y, pixel_size=self._PS, viewer_distance=self._VD)
        self.assertFalse(f1 == f2)
        self.assertEqual(f1.time_overlap(f2, normalize=False), 10)
        self.assertEqual(f1.time_overlap(f2, normalize=True), 0.5)
        self.assertEqual(f1.time_iou(f2), 1/3)
        self.assertEqual(f1.time_l2(f2), 10 * np.sqrt(2))

    def test_duration_outliers(self):
        t = np.arange(21)
        s = SaccadeEvent(t=t)
        self.assertFalse(s.is_outlier)
        f = FixationEvent(t=t)
        self.assertTrue(f.is_outlier)
        self.assertEqual(f.get_outlier_reasons(), [cnst.MIN_DURATION_STR])

    def test_hash_and_equality_with_signed_zero_and_nan_and_zero_duration_overlap(self):
        e1 = FixationEvent(t=np.array([0.0, 10.0]), x=np.array([0.0, np.nan]), viewer_distance=float("nan"))
        e2 = FixationEvent(t=np.array([-0.0, 10.0]), x=np.array([-0.0, -np.nan]), viewer_distance=float("nan"))
        self.assertEqual(e1, e2)
        self.assertEqual(hash(e1), hash(e2))
        self.assertEqual(1, len({e1, e2}))

        z1 = PSOEvent(t=np.array([10.0]), x=np.array([50.0]), y=np.array([50.0]))
        z2 = PSOEvent(t=np.array([10.0]), x=np.array([52.0]), y=np.array([52.0]))
        z3 = PSOEvent(t=np.array([12.0]), x=np.array([52.0]), y=np.array([52.0]))
        self.assertEqual(1.0, z1.time_iou(z2))
        self.assertEqual(0.0, z1.time_iou(z3))
        self.assertEqual(1.0, z1.time_overlap(z2, normalize=True))
        self.assertEqual(0.0, z1.time_overlap(z2, normalize=False))
        self.assertEqual(0.0, z1.time_overlap(z3, normalize=True))
        self.assertEqual([], BaseEvent.make_multiple([], []))

    def test_velocity_and_acceleration_outlier_thresholds(self):
        t = np.array([0.0, 10.0, 20.0, 30.0])
        x = np.array([100.0, 150.0, 900.0, 910.0])
        y = np.full(4, 200.0)
        sac = SaccadeEvent(t=t, x=x, y=y, viewer_distance=60.0, pixel_size=0.03)
        self.assertIn(cnst.MAX_VELOCITY_STR, sac.get_outlier_reasons())
        fix = FixationEvent(t=np.linspace(0.0, 100.0, 51), x=np.r_[np.zeros(25), np.full(26, 500.0)], y=np.zeros(51))
        self.assertIn(cnst.MAX_ACCELERATION_STR, fix.get_outlier_reasons())


class TestEventSummary(unittest.TestCase):

    @staticmethod
    def _saccade():
        t = np.arange(0.0, 30.0, 2.0)
        return SaccadeEvent(
            t=t, x=np.linspace(100.0, 400.0, len(t)), y=np.linspace(200.0, 260.0, len(t)),
            pupil=np.ones_like(t), viewer_distance=60.0, pixel_size=0.0277,
        )

    def test_summary_reports_endpoints(self):
        """ Issue #24: center_pixel is the midpoint of a saccade; the endpoints were unrecoverable. """
        summary = self._saccade().summary()
        self.assertEqual(100.0, summary[cnst.START_X_STR])
        self.assertEqual(200.0, summary[cnst.START_Y_STR])
        self.assertEqual(400.0, summary[cnst.END_X_STR])
        self.assertEqual(260.0, summary[cnst.END_Y_STR])

    def test_summary_columns_matches_summary(self):
        self.assertEqual(BaseEvent.summary_columns(), list(self._saccade().summary().index))


class TestExtremumPixels(unittest.TestCase):
    """ C-8: argmin/argmax return the index of a NaN, so any missing sample poisoned these properties. """

    @staticmethod
    def _event(x, y):
        t = np.arange(len(x), dtype=float)
        return FixationEvent(t=t, x=np.asarray(x, dtype=float), y=np.asarray(y, dtype=float),
                             pupil=np.ones(len(x)), viewer_distance=60.0, pixel_size=0.0277)

    def test_ignores_nans(self):
        event = self._event([5.0, 1.0, np.nan, 9.0, 3.0], [2.0, 6.0, 7.0, 0.0, 8.0])
        self.assertEqual(1.0, event.left_pixel[0])
        self.assertEqual(9.0, event.right_pixel[0])
        self.assertEqual(0.0, event.top_pixel[1])
        self.assertEqual(8.0, event.bottom_pixel[1])

    def test_all_nan_returns_nan(self):
        event = self._event([np.nan] * 4, [np.nan] * 4)
        for pixel in (event.left_pixel, event.right_pixel, event.top_pixel, event.bottom_pixel):
            self.assertTrue(all(np.isnan(v) for v in pixel))

    def test_matches_naive_result_when_no_nans(self):
        x, y = [5.0, 1.0, 9.0, 3.0], [2.0, 6.0, 0.0, 8.0]
        event = self._event(x, y)
        self.assertEqual((x[int(np.argmin(x))], y[int(np.argmin(x))]), event.left_pixel)
        self.assertEqual((x[int(np.argmax(y))], y[int(np.argmax(y))]), event.bottom_pixel)


class TestConfigDefaultsAreResolvedLive(unittest.TestCase):
    """
    C-26: `viewer_distance` and `pixel_size` were bound as default values from cnfg at import time, so
    peyes.set_viewer_distance / set_screen_monitor silently had no effect on events built with defaults.
    """

    def setUp(self):
        import peyes._DataModels.config as cnfg
        self._cnfg = cnfg
        self._viewer_distance = cnfg.VIEWER_DISTANCE
        self._screen_monitor = dict(cnfg.SCREEN_MONITOR)

    def tearDown(self):
        self._cnfg.VIEWER_DISTANCE = self._viewer_distance
        self._cnfg.SCREEN_MONITOR.clear()
        self._cnfg.SCREEN_MONITOR.update(self._screen_monitor)

    def _set_config(self):
        import peyes
        peyes.set_viewer_distance(999)
        peyes.set_screen_monitor(width_cm=100, height_cm=50, width_px=1000, height_px=500)
        return 999, self._cnfg.SCREEN_MONITOR[cnst.PIXEL_SIZE_STR]

    def test_constructor_follows_the_setters(self):
        expected_vd, expected_ps = self._set_config()
        event = FixationEvent(t=np.arange(10, dtype=float))
        self.assertEqual(expected_vd, event._viewer_distance)
        self.assertEqual(expected_ps, event._pixel_size)

    def test_make_follows_the_setters(self):
        expected_vd, expected_ps = self._set_config()
        event = BaseEvent.make(EventLabelEnum.FIXATION, t=np.arange(10, dtype=float))
        self.assertEqual(expected_vd, event._viewer_distance)
        self.assertEqual(expected_ps, event._pixel_size)

    def test_make_multiple_follows_the_setters(self):
        expected_vd, expected_ps = self._set_config()
        events = BaseEvent.make_multiple(
            np.full(10, EventLabelEnum.FIXATION), t=np.arange(10, dtype=float)
        )
        self.assertEqual(expected_vd, events[0]._viewer_distance)
        self.assertEqual(expected_ps, events[0]._pixel_size)

    def test_explicit_arguments_still_override(self):
        self._set_config()
        event = FixationEvent(t=np.arange(10, dtype=float), viewer_distance=12.0, pixel_size=0.5)
        self.assertEqual(12.0, event._viewer_distance)
        self.assertEqual(0.5, event._pixel_size)

    def test_event_geometry_agrees_with_the_bounds_it_is_checked_against(self):
        """
        The sharper symptom: get_outlier_reasons reads the config live, so a stale pixel_size left the
        event's visual-angle geometry and its screen-bounds check on two different monitors.
        """
        _, expected_ps = self._set_config()
        event = FixationEvent(
            t=np.arange(10, dtype=float), x=np.full(10, 900.0), y=np.full(10, 400.0),
        )
        self.assertEqual(expected_ps, event._pixel_size)
        self.assertEqual(self._cnfg.SCREEN_MONITOR[cnst.RESOLUTION_STR], (1000, 500))
        self.assertNotIn("pixel_outside_screen", event.get_outlier_reasons())

    def test_default_kinematic_outlier_thresholds_flag_extreme_events(self):
        t_sac = np.arange(0.0, 22.0, 2.0)
        x_sac = np.linspace(100.0, 1800.0, len(t_sac))
        y_sac = np.full(len(t_sac), 500.0)
        sac = SaccadeEvent(t=t_sac, x=x_sac, y=y_sac)
        self.assertIn(cnst.MAX_VELOCITY_STR, sac.get_outlier_reasons())

        t_fix = np.arange(0.0, 100.0, 2.0)
        x_fix = np.where(np.arange(len(t_fix)) % 2 == 0, 500.0, 1200.0)
        y_fix = np.full(len(t_fix), 500.0)
        fix = FixationEvent(t=t_fix, x=x_fix, y=y_fix)
        self.assertIn(cnst.MAX_ACCELERATION_STR, fix.get_outlier_reasons())
