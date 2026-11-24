"""
Checks the statistical helpers of article_reproduction/posthoc.py and article_claims.py against independent
computations: the exact Hodges-Lehmann interval must be the set of shifts the signed-rank test does not reject, the
Holm adjustment must match its textbook definition, the from-scratch Nemenyi implementations must equal the library's,
and the procedure contrast / claim evaluation must classify hand-built cases correctly. Diagnostic-only code, not part of
the `tests/` suite of the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_posthoc
"""
import unittest

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import scipy.stats as st

from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.article_claims import CLAIMS, FIG2, claim_outcome, evaluate_claims
from analysis._phase_e.article_reproduction.posthoc import (
    DETECTORS, _order, _signed_rank_cdf, contrast_counts, hodges_lehmann, holm, independent_block_nemenyi,
    independent_pooled_nemenyi, pair_stats, procedure_contrast, range_sf,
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



def scores_with_ties(n: int = 14, k: int = 7, seed: int = 0) -> np.ndarray:
    """ Recordings x detectors, large between-recording spread, detectors 0 and 1 identical in some recordings. """
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 3.0, size=(n, 1)) + rng.normal(0, 0.4, size=(n, k)) + np.linspace(0, 1.5, k)
    values[::3, 1] = values[::3, 0]
    return values


class TestNemenyiFromScratch(unittest.TestCase):

    def test_range_sf_agrees_with_scipy_studentized_range(self):
        for k in (3, 7):
            for w in (1.5, 3.5, 4.8):
                self.assertAlmostEqual(range_sf(w, k), float(st.studentized_range.sf(w, k, np.inf)), places=9)

    def test_block_variant_equals_the_library(self):
        values = scores_with_ties()
        np.testing.assert_allclose(independent_block_nemenyi(values), sp.posthoc_nemenyi_friedman(values).to_numpy(), atol=1e-10)

    def test_pooled_variant_equals_the_library(self):
        values = scores_with_ties(seed=1)
        library = sp.posthoc_nemenyi(a=[values[:, j] for j in range(values.shape[1])]).to_numpy()
        np.testing.assert_allclose(independent_pooled_nemenyi(values), library, atol=1e-10)

    def test_tie_correction_can_only_lower_the_p_values(self):
        values = scores_with_ties(seed=2)
        untied = independent_block_nemenyi(values, exact_range=False)
        corrected = independent_block_nemenyi(values, tie_correct=True, exact_range=False)
        self.assertTrue(np.all(corrected <= untied + 1e-12))
        self.assertTrue(np.any(corrected < untied - 1e-6))


def synthetic_row(item: str, measure_key: str, gt: str, shifts, seed: int = 0, event=None, channel=None) -> dict:
    """ A Friedman row shaped like the report bundles': both post-hoc matrices are the library's, on data whose
    recordings differ a lot from one another and whose detectors differ by `shifts` within each recording. """
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 3.0, size=(12, 1)) + np.asarray(shifts, dtype=float) + rng.normal(0, 0.2, size=(12, len(DETECTORS)))
    matrix = pd.DataFrame(values, columns=DETECTORS)
    q, p = st.friedmanchisquare(*[matrix[c].to_numpy() for c in DETECTORS])
    article = pd.DataFrame(sp.posthoc_nemenyi(a=[matrix[c].to_numpy() for c in DETECTORS]).to_numpy(), index=DETECTORS, columns=DETECTORS)
    block = pd.DataFrame(sp.posthoc_nemenyi_friedman(values).to_numpy(), index=DETECTORS, columns=DETECTORS)
    res = rc.friedman_arm_result(matrix, q, p, article, block)
    return {"test": "Friedman", "dataset": "lund2013", "item": item, "measure": measure_key, "measure_key": measure_key,
            "gt": gt, "event": event, "channel": channel, "arms": {"pub": res, "new": res}}


TOP_OVER_BOTTOM = [1.5, 1.5, 0.0, 0.0, 1.5, 0.75, 0.75]         # ivt, ivvt, idt, idvt, engbert, nh, remodnav


class TestProcedureContrast(unittest.TestCase):

    def setUp(self):
        self.row = synthetic_row(FIG2, "cohen's_kappa", "RA", TOP_OVER_BOTTOM)

    def test_order_classification(self):
        self.assertEqual(_order(1.0, -0.2), "flip")
        self.assertEqual(_order(1.0, 0.0), "tie")
        self.assertIsNone(_order(1.0, 0.3))
        self.assertIsNone(_order(0.0, 0.0))

    def test_ignoring_the_pairing_loses_significant_pairs_and_never_invents_any(self):
        counts = contrast_counts(procedure_contrast([self.row])["cells"])
        self.assertEqual(counts["cells"], 2 * 21)                 # both arms
        self.assertGreater(counts["ns_to_sig"], 0)
        self.assertEqual(counts["sig_to_ns"], 0)
        self.assertGreater(counts["sig_block"], counts["sig_article"])

    def test_cells_carry_both_procedures_p_values(self):
        cell = next(c for c in procedure_contrast([self.row])["cells"] if c["pair"] == ("ivt", "idt") and c["arm"] == "pub")
        self.assertAlmostEqual(cell["p_article"], float(self.row["arms"]["pub"]["posthoc_article"].loc["ivt", "idt"]))
        self.assertAlmostEqual(cell["p_block"], float(self.row["arms"]["pub"]["posthoc_block"].loc["ivt", "idt"]))
        self.assertEqual(cell["kind"], "ns_to_sig")


class TestClaims(unittest.TestCase):

    def test_a_statement_that_holds_only_with_the_correct_test(self):
        rows = [synthetic_row(FIG2, "cohen's_kappa", gt, TOP_OVER_BOTTOM, seed=i) for i, gt in enumerate(("RA", "MN"))]
        entries = {(e["key"], e["gt"]): e for e in evaluate_claims("lund2013", rows)}
        c1 = entries[("C1", "RA")]
        self.assertEqual(c1["block"]["ok"], c1["block"]["n"])
        self.assertLess(c1["article"]["ok"], c1["article"]["n"])
        self.assertEqual(claim_outcome(c1), "only_correct")

    def test_only_claims_with_all_their_tests_present_are_evaluated(self):
        rows = [synthetic_row(FIG2, "cohen's_kappa", "RA", TOP_OVER_BOTTOM)]
        keys = {(e["key"], e["gt"]) for e in evaluate_claims("lund2013", rows)}
        self.assertEqual(keys, {("C1", "RA"), ("C2", "RA")})

    def test_every_claim_names_a_known_dataset_and_detectors(self):
        for claim in CLAIMS:
            self.assertIn(claim.dataset, ("lund2013", "hfc"))
            for rule in claim.rules:
                self.assertTrue(set(rule.subject + rule.objects) <= set(DETECTORS))


if __name__ == "__main__":
    unittest.main()
