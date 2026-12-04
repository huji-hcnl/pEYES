import unittest

import numpy as np
from scipy.stats import norm

import peyes
from peyes._DataModels.Event import BaseEvent
from peyes._DataModels.EventLabelEnum import EventLabelEnum as L

MM = peyes.match_metrics


def _event(label: L, t0: float, x0: float, x1: float, y0: float = 0.0, y1: float = 0.0, n: int = 6) -> BaseEvent:
    """ n samples, 2 ms apart, moving linearly from (x0, y0) to (x1, y1). """
    return BaseEvent.make(
        label, t=t0 + np.arange(n) * 2.0, x=np.linspace(x0, x1, n), y=np.linspace(y0, y1, n),
        pupil=np.ones(n), viewer_distance=60.0, pixel_size=0.0277,
    )


class TestPairwiseDifferences(unittest.TestCase):
    """ One matched pair: GT saccade 0-10 ms (100 px right) vs. prediction 2-14 ms (50 px right). """

    GT = _event(L.SACCADE, 0.0, 100, 200)
    PRED = _event(L.SACCADE, 2.0, 100, 150, n=7)

    def setUp(self) -> None:
        self.matches = peyes.match([self.GT], [self.PRED], "onset")

    def test_one_pair_is_matched(self):
        """ Sanity check of the fixture: onset matching pairs the two events. """
        self.assertEqual(1, len(self.matches))

    def test_timing_differences_are_prediction_minus_gt(self):
        """ duration is 12 - 10 = +2 ms, and onset/offset lags (pred - gt) are 2 - 0 = 2 and 14 - 10 = 4. """
        np.testing.assert_allclose([2.0], MM.duration_difference(self.matches))
        np.testing.assert_allclose([2.0], MM.onset_difference(self.matches))
        np.testing.assert_allclose([4.0], MM.offset_difference(self.matches))

    def test_amplitude_difference(self):
        """ Prediction 50 px (1.3225 deg) minus ground truth 100 px (2.6447 deg) is -1.3222 deg. """
        np.testing.assert_allclose([-1.3222], MM.amplitude_difference(self.matches), atol=1e-4)

    def test_azimuth_difference(self):
        """ Two rightward saccades differ by 0 deg; pred downward (270) minus gt rightward (0) wraps to -90 deg, and pred
        rightward minus gt downward wraps to +90 deg, in (-180, 180]. """
        self.assertEqual([0.0], list(MM.azimuth_difference(self.matches)))
        down = _event(L.SACCADE, 0.0, 100, 100, 0, 100)
        matches = peyes.match([_event(L.SACCADE, 0.0, 100, 200)], [down], "onset")
        self.assertEqual([-90.0], list(MM.azimuth_difference(matches)))
        reversed_matches = peyes.match([down], [_event(L.SACCADE, 0.0, 100, 200)], "onset")
        self.assertEqual([90.0], list(MM.azimuth_difference(reversed_matches)))

    def test_center_pixel_distance(self):
        """ Centers (150, 0) and (125, 0) are 25 px apart. """
        np.testing.assert_allclose([25.0], MM.center_pixel_distance(self.matches))

    def test_time_overlap_is_normalised_by_gt_duration(self):
        """ [0, 10] and [2, 14] overlap by 8 ms, i.e. 0.8 of the ground-truth duration. """
        np.testing.assert_allclose([0.8], MM.time_overlap(self.matches))

    def test_time_iou(self):
        """ Intersection 8 ms over union 14 ms. """
        np.testing.assert_allclose([8 / 14], MM.time_iou(self.matches))

    def test_time_l2(self):
        """ The L2 norm of the onset (2) and offset (4) differences is sqrt(20). """
        np.testing.assert_allclose([np.sqrt(20)], MM.time_l2(self.matches))

    def test_no_matches_gives_an_empty_array(self):
        """ An empty match dict yields an empty result rather than an error. """
        self.assertEqual(0, len(MM.time_iou({})))


class TestMatchEvaluation(unittest.TestCase):
    """
    GT: saccades at 0, 100, 200 ms and fixations at 300, 400 ms. Prediction: saccades at 2 and 102 ms (hits),
    a saccade at 500 ms (false alarm) and a fixation at 302 ms (hit). Positive class is "saccade":
    P=3, N=2, PP=3, TP=2.
    """

    GT = [_event(L.SACCADE, 0.0, 100, 200), _event(L.SACCADE, 100.0, 100, 200), _event(L.SACCADE, 200.0, 100, 200),
          _event(L.FIXATION, 300.0, 500, 500, 500, 500), _event(L.FIXATION, 400.0, 500, 500, 500, 500)]
    PRED = [_event(L.SACCADE, 2.0, 100, 200), _event(L.SACCADE, 102.0, 100, 200), _event(L.SACCADE, 500.0, 100, 200),
            _event(L.FIXATION, 302.0, 500, 500, 500, 500)]

    def setUp(self) -> None:
        self.matches = peyes.match(self.GT, self.PRED, "onset", max_onset_difference=10)

    def test_fixture_has_three_matched_pairs(self):
        """ Sanity check of the fixture: two saccade hits and one fixation hit. """
        self.assertEqual(3, len(self.matches))

    def test_false_alarm_rate(self):
        """ One unmatched predicted saccade over two negative GT events is 0.5. """
        self.assertAlmostEqual(0.5, MM.false_alarm_rate(self.GT, self.PRED, self.matches, "saccade"))

    def test_d_prime_and_criterion(self):
        """ Hit-rate 2/3 and false-alarm rate 1/2 give d' = z(2/3) and c = -z(2/3) / 2. """
        d_prime, criterion = MM.d_prime_and_criterion(self.GT, self.PRED, self.matches, "saccade")
        self.assertAlmostEqual(norm.ppf(2 / 3), d_prime)
        self.assertAlmostEqual(-0.5 * norm.ppf(2 / 3), criterion)
        self.assertAlmostEqual(0.43073, d_prime, places=4)

    def test_positive_label_is_required(self):
        """ No default positive class exists for the false-alarm rate or d-prime. """
        with self.assertRaises(ValueError):
            MM.false_alarm_rate(self.GT, self.PRED, self.matches, None)
        with self.assertRaises(ValueError):
            MM.d_prime_and_criterion(self.GT, self.PRED, self.matches, None)

    def test_false_alarm_rate_without_negative_gt_events_is_nan(self):
        """ With no negative GT events the false-alarm rate is undefined (NaN). """
        gt = self.GT[:3]
        matches = peyes.match(gt, self.PRED[:3], "onset", max_onset_difference=10)
        self.assertTrue(np.isnan(MM.false_alarm_rate(gt, self.PRED[:3], matches, "saccade")))


if __name__ == "__main__":
    unittest.main()
