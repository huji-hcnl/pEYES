"""
Checks that the block-aware Friedman post-hoc replacement (posthoc_corrected.py) changes the post-hoc result and nothing
else of the article's `friedman_nemenyi`. Diagnostic-only code, not part of the `tests/` suite of the installed `peyes`
package.

Run directly: python -m unittest analysis._phase_e.test_posthoc_corrected
"""
import unittest
from typing import Sequence

import numpy as np
import pandas as pd
import scikit_posthocs as sp

import peyes
import analysis.statistics._helpers as h
import analysis.statistics.sample_metrics as sm
import analysis.utils as u
from analysis._phase_e.posthoc_corrected import (
    block_aware_friedman_posthoc, block_nemenyi, complete_recordings, friedman_nemenyi_corrected,
)

DETECTORS = ["ivt", "engbert", "nh", "remodnav"]


def make_frame(values: np.ndarray, detectors: Sequence[str] = DETECTORS, gt: str = "RA") -> pd.DataFrame:
    """ One metric, columns (trial, gt, pred) as the article's statistics functions expect. """
    trials = list(range(values.shape[0]))
    columns = pd.MultiIndex.from_product([trials, [gt], list(detectors)], names=[peyes.constants.TRIAL_ID_STR, u.GT_STR, u.PRED_STR])
    return pd.DataFrame([values.ravel()], index=pd.Index(["metric"]), columns=columns)


def random_scores(n: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    recording_level = rng.normal(0, 2.0, size=(n, 1))
    return recording_level + rng.normal(0, 0.3, size=(n, len(DETECTORS))) + np.array([0.0, 0.6, 0.3, 0.1])


class TestBlockNemenyi(unittest.TestCase):

    def test_uses_only_recordings_present_for_every_detector(self):
        scores = random_scores()
        with_gaps = scores.copy()
        with_gaps[2, 1] = np.nan
        with_gaps[7, 3] = np.nan
        vals = [with_gaps[:, j] for j in range(with_gaps.shape[1])]
        self.assertEqual(complete_recordings(vals).shape[0], 10)
        expected = sp.posthoc_nemenyi_friedman(np.delete(scores, [2, 7], axis=0))
        np.testing.assert_allclose(block_nemenyi(vals).to_numpy(), expected.to_numpy())

    def test_compares_detectors_within_recordings(self):
        # every recording ranks A < B < C, but the recordings differ by orders of magnitude
        base = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
        vals = [base, base + 1, base + 2]
        within = block_nemenyi(vals)
        pooled = sp.posthoc_nemenyi(a=list(vals))
        self.assertLess(within.iloc[0, 2], 0.01)
        self.assertGreater(pooled.iloc[0, 2], 0.5)


class TestDropIn(unittest.TestCase):

    def setUp(self):
        self.frame = make_frame(random_scores(n=14, seed=3))

    def test_changes_only_the_post_hoc_result(self):
        original = h.friedman_nemenyi(self.frame, ["RA"])
        corrected = friedman_nemenyi_corrected(self.frame, ["RA"])
        for a, b in zip(original[:2] + original[3:], corrected[:2] + corrected[3:]):        # statistic, p-value, Ns
            pd.testing.assert_frame_equal(a, b)
        old_post, new_post = original[2].loc["metric", "RA"], corrected[2].loc["metric", "RA"]
        self.assertEqual(old_post.shape, new_post.shape)
        self.assertEqual(list(old_post.index), list(new_post.index))
        self.assertFalse(np.allclose(old_post.to_numpy(), new_post.to_numpy()))

    def test_post_hoc_matches_the_direct_call_on_the_recordings_matrix(self):
        corrected = friedman_nemenyi_corrected(self.frame, ["RA"])[2].loc["metric", "RA"]
        recordings = self.frame.loc["metric"].xs("RA", level=u.GT_STR).unstack()[DETECTORS]
        expected = pd.DataFrame(sp.posthoc_nemenyi_friedman(recordings.to_numpy(dtype=float)).to_numpy(),
                                index=DETECTORS, columns=DETECTORS)
        np.testing.assert_allclose(corrected.to_numpy(), expected.loc[corrected.index, corrected.columns].to_numpy())

    def test_context_manager_redirects_the_wrappers_and_restores_the_original(self):
        original = sm.friedman_nemenyi(self.frame, ["RA"])[2].loc["metric", "RA"].to_numpy()
        with block_aware_friedman_posthoc():
            inside = sm.friedman_nemenyi(self.frame, ["RA"])[2].loc["metric", "RA"].to_numpy()
        after = sm.friedman_nemenyi(self.frame, ["RA"])[2].loc["metric", "RA"].to_numpy()
        expected = friedman_nemenyi_corrected(self.frame, ["RA"])[2].loc["metric", "RA"].to_numpy()
        np.testing.assert_allclose(inside, expected)
        np.testing.assert_allclose(after, original)
        self.assertFalse(np.allclose(inside, original))


if __name__ == "__main__":
    unittest.main()
