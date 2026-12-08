import unittest

import numpy as np

import peyes
from peyes._DataModels.Event import BaseEvent
from peyes._DataModels.EventLabelEnum import EventLabelEnum as L

EM = peyes.event_metrics
PX_SIZE, DISTANCE = 0.0277, 60.0


def _event(label: L, t0: float, x0: float, x1: float, y0: float = 0.0, y1: float = 0.0, n: int = 6) -> BaseEvent:
    """ n samples, 2 ms apart, moving linearly from (x0, y0) to (x1, y1); duration is 2 * (n - 1) = 10 ms. """
    return BaseEvent.make(
        label, t=t0 + np.arange(n) * 2.0, x=np.linspace(x0, x1, n), y=np.linspace(y0, y1, n),
        pupil=np.ones(n), viewer_distance=DISTANCE, pixel_size=PX_SIZE,
    )


# 100 px right (2.6447 deg, azimuth 0), 100 px down (azimuth 270), 20 px right (0.5290 deg, a micro-saccade)
SAC_RIGHT = _event(L.SACCADE, 0.0, 100, 200)
SAC_DOWN = _event(L.SACCADE, 20.0, 300, 300, 100, 200)
SAC_MICRO = _event(L.SACCADE, 40.0, 500, 520, 500, 500)
FIX = _event(L.FIXATION, 60.0, 500, 500, 500, 500)
BLINK = _event(L.BLINK, 80.0, np.nan, np.nan, np.nan, np.nan)
EVENTS = [SAC_RIGHT, SAC_DOWN, SAC_MICRO, FIX, BLINK]      # spans 0 to 90 ms


class TestFeatureWrappers(unittest.TestCase):

    def test_start_and_end_times(self):
        """ start_times/end_times return each event's onset and offset in order. """
        np.testing.assert_array_equal([0, 20, 40, 60, 80], EM.start_times(EVENTS))
        np.testing.assert_array_equal([10, 30, 50, 70, 90], EM.end_times(EVENTS))

    def test_amplitudes_are_visual_angles(self):
        """ 100 px at 0.0277 cm/px from 60 cm is 2*atan(1.385/60) = 2.6447 deg; 20 px is 0.5290 deg. """
        amps = EM.amplitudes(EVENTS[:4])
        np.testing.assert_allclose([2.6447, 2.6447, 0.5290, 0.0], amps, atol=1e-4)

    def test_azimuths_follow_screen_coordinates(self):
        """ Rightward motion is 0 deg and motion toward larger y (down on screen) is 270 deg. """
        np.testing.assert_allclose([0.0, 270.0, 0.0], EM.azimuths(EVENTS[:3]))

    def test_center_pixels_are_the_mean_coordinates(self):
        """ center_pixels returns the per-event mean (x, y) as an n-by-2 array. """
        np.testing.assert_allclose([[150, 0], [300, 150], [510, 500], [500, 500]], EM.center_pixels(EVENTS[:4]))

    def test_counts_per_label(self):
        """ counts has 3 saccades, 1 fixation, 1 blink and zeros elsewhere, with UNDEFINED dropped. """
        counts = EM.counts(EVENTS)
        self.assertNotIn(L.UNDEFINED, counts.index)
        self.assertEqual(3, counts.loc[L.SACCADE])
        self.assertEqual(1, counts.loc[L.FIXATION])
        self.assertEqual(1, counts.loc[L.BLINK])
        self.assertEqual(0, counts.loc[L.PSO])
        self.assertEqual(0, counts.loc[L.SMOOTH_PURSUIT])


class TestRates(unittest.TestCase):

    def test_blink_rate(self):
        """ One blink over a 90 ms span is 1 / 0.09 s = 11.11 Hz. """
        self.assertAlmostEqual(1 / 0.09, EM.blink_rate(EVENTS))

    def test_saccade_rate(self):
        """ Three saccades over a 90 ms span is 3 / 0.09 s = 33.33 Hz. """
        self.assertAlmostEqual(3 / 0.09, EM.saccade_rate(EVENTS))

    def test_microsaccade_rate_and_ratio_default_threshold(self):
        """ Only the 0.53 deg saccade is below the default 1 deg: rate 1 / 0.09 s, ratio 1/3. """
        self.assertAlmostEqual(1 / 0.09, EM.microsaccade_rate(EVENTS))
        self.assertAlmostEqual(1 / 3, EM.microsaccade_ratio(EVENTS))

    def test_microsaccade_threshold_is_respected(self):
        """ A 3 deg threshold makes every saccade a micro-saccade; a 0.1 deg threshold makes none. """
        self.assertAlmostEqual(3 / 0.09, EM.microsaccade_rate(EVENTS, max_amplitude=3.0))
        self.assertEqual(1.0, EM.microsaccade_ratio(EVENTS, max_amplitude=3.0))
        self.assertEqual(0.0, EM.microsaccade_rate(EVENTS, max_amplitude=0.1))
        self.assertEqual(0.0, EM.microsaccade_ratio(EVENTS, max_amplitude=0.1))

    def test_microsaccade_ratio_without_saccades_returns_zero_division_value(self):
        """ No saccades gives NaN by default and the caller's `zero_division` otherwise. """
        self.assertTrue(np.isnan(EM.microsaccade_ratio([FIX, BLINK])))
        self.assertEqual(-1.0, EM.microsaccade_ratio([FIX, BLINK], zero_division=-1.0))

    def test_non_positive_microsaccade_threshold_is_rejected(self):
        """ max_amplitude <= 0 raises ValueError for both micro-saccade metrics. """
        with self.assertRaises(ValueError):
            EM.microsaccade_rate(EVENTS, max_amplitude=0)
        with self.assertRaises(ValueError):
            EM.microsaccade_ratio(EVENTS, max_amplitude=-1)

    def test_rates_over_empty_events_are_rejected(self):
        """ A rate over no events has no duration and raises ValueError. """
        with self.assertRaises(ValueError):
            EM.blink_rate([])

    def test_rate_does_not_depend_on_the_recording_clock_origin(self):
        """ Shifting every timestamp by 1000 ms leaves the rate unchanged. """
        shifted = [_event(L.SACCADE, 1000.0, 100, 200), _event(L.BLINK, 1080.0, np.nan, np.nan, np.nan, np.nan)]
        unshifted = [_event(L.SACCADE, 0.0, 100, 200), _event(L.BLINK, 80.0, np.nan, np.nan, np.nan, np.nan)]
        self.assertAlmostEqual(EM.blink_rate(unshifted), EM.blink_rate(shifted))


class TestEventTransitionMatrix(unittest.TestCase):

    SEQ = [SAC_RIGHT, SAC_DOWN, SAC_MICRO, FIX, BLINK]      # S S S F B

    def test_counts(self):
        """ S,S,S,F,B has S->S twice, S->F once and F->B once, in a 6x6 enum-ordered frame. """
        tm = EM.transition_matrix(self.SEQ)
        self.assertEqual((6, 6), tm.shape)
        self.assertEqual(list(L), list(tm.index))
        self.assertEqual(2, tm.loc[L.SACCADE, L.SACCADE])
        self.assertEqual(1, tm.loc[L.SACCADE, L.FIXATION])
        self.assertEqual(1, tm.loc[L.FIXATION, L.BLINK])
        self.assertEqual(4, tm.values.sum())

    def test_row_normalisation(self):
        """ Normalised saccade row is 2/3 stay and 1/3 to fixation; the fixation row is all blink. """
        tm = EM.transition_matrix(self.SEQ, normalize_rows=True)
        self.assertAlmostEqual(2 / 3, tm.loc[L.SACCADE, L.SACCADE])
        self.assertAlmostEqual(1 / 3, tm.loc[L.SACCADE, L.FIXATION])
        self.assertEqual(1.0, tm.loc[L.FIXATION, L.BLINK])


if __name__ == "__main__":
    unittest.main()
