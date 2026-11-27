import unittest

from peyes._utils.event_utils import *
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._DataModels.Event import BaseEvent


class TestEventUtils(unittest.TestCase):

    def test_calculate_sampling_rate(self):
        t = np.arange(10)
        self.assertEqual(calculate_sampling_rate(t), cnst.MILLISECONDS_PER_SECOND)
        t = np.arange(0, 11, 2)
        self.assertEqual(calculate_sampling_rate(t), cnst.MILLISECONDS_PER_SECOND / 2)
        t = np.arange(10) * cnst.MILLISECONDS_PER_SECOND
        self.assertEqual(calculate_sampling_rate(t), 1)
        t = np.setdiff1d(np.arange(10), [2, 5, 8])
        self.assertEqual(calculate_sampling_rate(t), round(cnst.MILLISECONDS_PER_SECOND / 1.5, 1))
        t = np.round(np.arange(5000) * 2.000404, 3)      # 500 Hz, +202 ppm clock drift, 1 us: the effective rate
        self.assertEqual(calculate_sampling_rate(t), 499.9)
        t = np.floor(np.arange(1000) * 1000 / 300)       # 300 Hz, 1 ms timestamps: a median would give 333.3
        self.assertEqual(calculate_sampling_rate(t), 300)
        t = np.concatenate([np.arange(500) * 2.0, 3000 + np.arange(500) * 2.0])  # 2 s gap: the plain mean gives 249.9
        self.assertEqual(calculate_sampling_rate(t), 500)
        t = np.delete(np.arange(1000) * 2.0, [100, 400, 401, 700])  # 2 single drops (rows) and a 3-interval gap
        self.assertEqual(calculate_sampling_rate(t), 499.0)
        t = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 1008.0])                        # 9 samples, then a 1 s gap
        self.assertEqual(calculate_sampling_rate(t), 1000)
        for rate in (480, 600, 900, 1200, 2000, 3000):   # 1 ms timestamps (a 1.5x cutoff misreads 480, 900)
            t = (np.arange(10 * rate + 1) * 1000 // rate).astype(float)
            self.assertAlmostEqual(calculate_sampling_rate(t), rate, delta=0.1)
            self.assertAlmostEqual(calculate_sampling_rate(np.concatenate([t, t[-1] + 2000 + t])), rate, delta=0.1)
        t = np.repeat(np.arange(1000) * 2.0, 2)[:-1]     # every row twice: zero intervals count, 1000 rows per second
        self.assertEqual(calculate_sampling_rate(t), 1000)
        self.assertRaises(RuntimeError, calculate_sampling_rate, np.zeros(5))
        self.assertRaises(RuntimeError, calculate_sampling_rate, np.arange(10)[::-1].astype(float))
        self.assertRaises(ValueError, calculate_sampling_rate, np.array([0, 2, np.nan, 6]))
        self.assertRaises(ValueError, calculate_sampling_rate, np.array([0.0]))

    def test_calculate_num_samples(self):
        self.assertEqual(calculate_num_samples(0, 1000, 1000), 1000)
        self.assertEqual(calculate_num_samples(0, 1000.1, 1000), 1001)
        self.assertEqual(calculate_num_samples(500, 1000, 600), 300)
        self.assertEqual(calculate_num_samples(500, 1000, 600, 400), 400)
        self.assertRaises(ValueError, calculate_num_samples, 0, 1000, 0)
        self.assertRaises(ValueError, calculate_num_samples, 0, 1000, np.inf)
        self.assertRaises(ValueError, calculate_num_samples, np.nan, 1000, 100)

    def test_parse_label(self):
        self.assertEqual(parse_label(EventLabelEnum.FIXATION), EventLabelEnum.FIXATION)
        self.assertEqual(parse_label(BaseEvent.make(EventLabelEnum.FIXATION, np.arange(10))), EventLabelEnum.FIXATION)
        self.assertEqual(parse_label(1), EventLabelEnum.FIXATION)
        self.assertEqual(parse_label("fixation"), EventLabelEnum.FIXATION)
        self.assertEqual(parse_label(1.0), EventLabelEnum.FIXATION)
        self.assertRaises(ValueError, parse_label, 1.5, safe=False)
        self.assertEqual(parse_label(1.5, safe=True), EventLabelEnum.UNDEFINED)
        self.assertRaises(KeyError, parse_label, "foo", safe=False)
        self.assertEqual(parse_label("foo", safe=True), EventLabelEnum.UNDEFINED)
        self.assertRaises(TypeError, parse_label, None, safe=False)
        self.assertEqual(parse_label(None, safe=True), EventLabelEnum.UNDEFINED)
