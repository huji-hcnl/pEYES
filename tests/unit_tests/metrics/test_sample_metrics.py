import unittest

import peyes


class TestCalculate(unittest.TestCase):
    """ M-10: calculate() used to return a bare float for one metric and a dict for several. """

    GT = ["fixation", "fixation", "saccade", "saccade"]
    PRED = ["fixation", "saccade", "saccade", "saccade"]

    def test_single_metric_still_returns_a_dict(self):
        result = peyes.sample_metrics.calculate(self.GT, self.PRED, "accuracy")
        self.assertIsInstance(result, dict)
        self.assertEqual({"accuracy"}, set(result.keys()))

    def test_multiple_metrics_return_a_dict(self):
        result = peyes.sample_metrics.calculate(self.GT, self.PRED, "accuracy", "balanced_accuracy")
        self.assertIsInstance(result, dict)
        self.assertEqual({"accuracy", "balanced_accuracy"}, set(result.keys()))

    def test_named_wrapper_still_returns_a_bare_float(self):
        """ Per-metric convenience functions (e.g. accuracy) must keep returning a plain float. """
        result = peyes.sample_metrics.accuracy(self.GT, self.PRED)
        self.assertIsInstance(result, float)
        self.assertEqual(0.75, result)

    def test_dprime_alias_none_kwargs_and_normalized_transition_absent_rows(self):
        res = peyes.sample_metrics.calculate(
            self.GT, self.PRED, "d'", "recall", pos_labels="saccade", average=None, correction=None
        )
        self.assertIn("d'", res)
        tm = peyes.sample_metrics.transition_matrix(self.GT, normalize_rows=True)
        self.assertTrue(tm.loc[peyes.parse_label("blink")].isna().all())


if __name__ == "__main__":
    unittest.main()
