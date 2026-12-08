import unittest

import numpy as np
from scipy.stats import norm

import peyes

CM = peyes.channel_metrics
F, S = "fixation", "saccade"

# onsets (non-undefined chunk starts): GT at 0, 3, 7; PRED at 0, 4, 8
# offsets (chunk ends):                 GT at 2, 6, 9; PRED at 3, 7, 9
GT = [F, F, F, S, S, S, S, F, F, F]
PRED = [F, F, F, F, S, S, S, S, F, F]


class TestTimingDifferences(unittest.TestCase):

    def test_onset_differences_are_prediction_minus_ground_truth(self):
        """ Matched onsets (0,0), (3,4), (7,8) differ by 0, 1 and 1 samples. """
        np.testing.assert_array_equal([0, 1, 1], CM.onset_differences(GT, PRED))

    def test_offset_differences_are_prediction_minus_ground_truth(self):
        """ Matched offsets (2,3), (6,7), (9,9) differ by 1, 1 and 0 samples. """
        np.testing.assert_array_equal([1, 1, 0], CM.offset_differences(GT, PRED))

    def test_swapping_arguments_flips_the_sign(self):
        """ Differences are signed: a late prediction is positive, an early one negative. """
        np.testing.assert_array_equal([0, -1, -1], CM.onset_differences(PRED, GT))

    def test_max_diff_drops_distant_matches(self):
        """ With max_diff=0 only the exactly aligned onset survives. """
        np.testing.assert_array_equal([0], CM.onset_differences(GT, PRED, max_diff=0))

    def test_identical_sequences_have_zero_differences(self):
        """ Perfectly aligned channels differ by 0 everywhere. """
        self.assertEqual([0, 0, 0], list(CM.offset_differences(GT, GT)))

    def test_event_inputs_match_label_inputs(self):
        """ Event objects, converted with a sampling rate, give the same differences as the labels they came from. """
        t = np.arange(10) * 2.0
        zeros = np.zeros(10)
        gt_events = peyes.create_events(
            [peyes.parse_label(l) for l in GT], t=t, x=zeros, y=zeros, pupil=np.ones(10),
            viewer_distance=60.0, pixel_size=0.0277,
        )
        pred_events = peyes.create_events(
            [peyes.parse_label(l) for l in PRED], t=t, x=zeros, y=zeros, pupil=np.ones(10),
            viewer_distance=60.0, pixel_size=0.0277,
        )
        np.testing.assert_array_equal(
            CM.onset_differences(GT, PRED),
            CM.onset_differences(gt_events, pred_events, sampling_rate=500.0, min_num_samples=10),
        )


class TestDetectionMetrics(unittest.TestCase):
    """ Both channels have 3 positives (P=PP=3) over 10 samples, with matched offsets 1, 1, 0 and onsets 0, 1, 1. """

    def _check(self, metrics_fn) -> None:
        result = metrics_fn(GT, PRED, threshold=[0, 1])
        self.assertEqual([0, 1], list(result.index))
        strict, lenient = result.loc[0], result.loc[1]
        # threshold 0: one exact match; N = (10 - 1*3) / 1 = 7
        self.assertEqual((3, 3, 1), (strict["P"], strict["PP"], strict["TP"]))
        self.assertAlmostEqual(7.0, strict["N"])
        self.assertAlmostEqual(1 / 3, strict["recall"])
        self.assertAlmostEqual(1 / 3, strict["precision"])
        self.assertAlmostEqual(1 / 3, strict["f1"])
        self.assertAlmostEqual(2 / 7, strict["false_alarm_rate"])
        self.assertAlmostEqual(norm.ppf(1 / 3) - norm.ppf(2 / 7), strict["d_prime"])
        self.assertAlmostEqual(-0.5 * (norm.ppf(1 / 3) + norm.ppf(2 / 7)), strict["criterion"])
        # threshold 1: all three match; N = (10 - 3*3) / 3 = 1/3
        self.assertEqual(3, lenient["TP"])
        self.assertAlmostEqual(1 / 3, lenient["N"])
        self.assertEqual((1.0, 1.0, 1.0, 0.0), (lenient["recall"], lenient["precision"], lenient["f1"],
                                                lenient["false_alarm_rate"]))

    def test_offset_detection_metrics(self):
        """ Offset detection yields the hand-computed contingency counts and SDT values at thresholds 0 and 1. """
        self._check(CM.offset_detection_metrics)

    def test_onset_detection_metrics(self):
        """ Onset detection (differences 0, 1, 1) yields the same hand-computed values at thresholds 0 and 1. """
        self._check(CM.onset_detection_metrics)

    def test_scalar_threshold_gives_one_row(self):
        """ An int threshold produces a single-row frame. """
        self.assertEqual([1], list(CM.offset_detection_metrics(GT, PRED, threshold=1).index))

    def test_empty_threshold_is_rejected(self):
        """ An empty threshold list raises ValueError. """
        with self.assertRaises(ValueError):
            CM.offset_detection_metrics(GT, PRED, threshold=[])

    def test_shifted_event_sequences_share_origin_and_zero_tp_gives_zero_f1(self):
        gt_ev = [peyes.create_events("fixation", t=np.array([100.0, 110.0]))]
        pred_ev = [peyes.create_events("fixation", t=np.array([106.0, 116.0]))]
        np.testing.assert_array_equal([3], CM.onset_differences(gt_ev, pred_ev, sampling_rate=500.0))
        res = CM.onset_detection_metrics(gt_ev, pred_ev, threshold=[0, 3], sampling_rate=500.0)
        self.assertEqual(0.0, res.loc[0, "f1"])
        self.assertEqual(1.0, res.loc[3, "f1"])


if __name__ == "__main__":
    unittest.main()
