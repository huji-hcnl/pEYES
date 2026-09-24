"""
Checks the statistical helpers of article_reproduction/posthoc.py against independent computations: the exact
Hodges-Lehmann interval must be the set of shifts the signed-rank test does not reject, and the Holm adjustment must
match its textbook definition. Diagnostic-only code, not part of the `tests/` suite of the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_posthoc
"""
import unittest

import numpy as np
import pandas as pd
import scipy.stats as st

from analysis._phase_e.article_reproduction.posthoc import (
    _signed_rank_cdf, hodges_lehmann, holm, pair_stats,
)


class TestSignedRankDistribution(unittest.TestCase):

    def test_n3_matches_enumeration(self):
        # subsets of {1, 2, 3} by sum: 0:1, 1:1, 2:1, 3:2, 4:1, 5:1, 6:1  (8 in total)
        expected = np.cumsum([1, 1, 1, 2, 1, 1, 1]) / 8.0
        np.testing.assert_allclose(_signed_rank_cdf(3), expected)

    def test_agrees_with_scipy_exact_p_values(self):
        n = 10
        cdf = _signed_rank_cdf(n)
        rng = np.random.default_rng(0)
        d = rng.normal(0.3, 1.0, n)
        ranks = st.rankdata(np.abs(d))
        t = int(min(ranks[d > 0].sum(), ranks[d < 0].sum()))
        two_sided = st.wilcoxon(d, method="exact").pvalue
        self.assertAlmostEqual(min(1.0, 2 * cdf[t]), two_sided, places=10)


class TestHodgesLehmann(unittest.TestCase):

    def test_estimate_is_median_of_walsh_averages(self):
        d = np.array([1.0, 2.0, 4.0])
        walsh = sorted([1.0, 1.5, 2.5, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(hodges_lehmann(d, 0.95)[0], float(np.median(walsh)))

    def test_interval_is_the_set_of_shifts_the_signed_rank_test_does_not_reject(self):
        rng = np.random.default_rng(1)
        for n in (10, 14, 20):
            for _ in range(5):
                d = rng.normal(0.2, 1.0, n)
                for confidence in (0.90, 0.95):
                    _, lo, hi = hodges_lehmann(d, confidence)
                    eps = 1e-7
                    reject = lambda shift: st.wilcoxon(d - shift, method="exact").pvalue <= 1 - confidence  # noqa: E731
                    self.assertFalse(reject(lo + eps), f"n={n} inside the lower end")
                    self.assertFalse(reject(hi - eps), f"n={n} inside the upper end")
                    self.assertTrue(reject(lo - eps), f"n={n} outside the lower end")
                    self.assertTrue(reject(hi + eps), f"n={n} outside the upper end")

    def test_narrower_confidence_gives_narrower_interval(self):
        d = np.random.default_rng(2).normal(0, 1, 12)
        _, lo95, hi95 = hodges_lehmann(d, 0.95)
        _, lo90, hi90 = hodges_lehmann(d, 0.90)
        self.assertGreaterEqual(lo90, lo95)
        self.assertLessEqual(hi90, hi95)


class TestHolm(unittest.TestCase):

    def test_textbook_example(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_caps_at_one_and_keeps_order(self):
        adjusted = holm([0.9, 0.5, 0.001])
        self.assertEqual(adjusted[2], 0.003)
        self.assertTrue(all(0 <= a <= 1 for a in adjusted))


class TestPairStats(unittest.TestCase):

    def test_consistently_higher_detector(self):
        rng = np.random.default_rng(3)
        base = rng.normal(2.0, 0.5, 12)
        matrix = pd.DataFrame({"engbert": base + 0.8 + rng.normal(0, 0.05, 12), "nh": base})
        stats = pair_stats(matrix, "engbert", "nh")
        self.assertEqual(stats["r"], 1.0)
        self.assertLess(stats["p_direct"], 0.01)
        self.assertGreater(stats["ci95"][0], 0.0)
        self.assertAlmostEqual(stats["hl"], 0.8, delta=0.1)

    def test_zero_difference_reports_robustness_variants(self):
        matrix = pd.DataFrame({"engbert": [1.0, 2.0, 3.5, 4.0, 5.2, 6.0], "nh": [1.0, 1.7, 3.0, 4.6, 4.9, 6.5]})
        stats = pair_stats(matrix, "engbert", "nh")
        self.assertEqual(stats["n_zero"], 1)
        self.assertEqual(set(stats["p_direct_variants"]), {"exact_pratt", "wilcox"})
        self.assertLessEqual(stats["p_direct_smallest"], stats["p_direct"])

    def test_identical_detectors_are_indistinguishable(self):
        matrix = pd.DataFrame({"engbert": [1.0, 2.0, 3.0, 4.0], "nh": [1.0, 2.0, 3.0, 4.0]})
        stats = pair_stats(matrix, "engbert", "nh")
        self.assertEqual(stats["p_direct"], 1.0)
        self.assertEqual(stats["equivalence_margin"], 0.0)


if __name__ == "__main__":
    unittest.main()
