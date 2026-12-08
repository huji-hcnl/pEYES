import unittest

import numpy as np
import sklearn.metrics as skm
from scipy.stats import norm

import peyes
from peyes._DataModels.EventLabelEnum import EventLabelEnum as L

# confusion (rows=GT, cols=pred, order F, S): [[4, 1], [2, 3]]
GT = ["fixation", "fixation", "fixation", "saccade", "saccade", "saccade", "fixation", "fixation", "saccade", "saccade"]
PRED = ["fixation", "fixation", "saccade", "saccade", "saccade", "fixation", "fixation", "fixation", "saccade", "fixation"]
SM = peyes.sample_metrics


class TestLabelCountsAndConfusion(unittest.TestCase):

    def test_label_counts_has_one_entry_per_label(self):
        """ label_counts returns 5 fixations, 5 saccades and zero for every unused label, in enum order. """
        counts = SM.label_counts(GT)
        self.assertEqual(list(L), list(counts.index))
        self.assertEqual([0, 5, 5, 0, 0, 0], list(counts.values))

    def test_label_counts_of_none_is_all_zeros(self):
        """ label_counts(None) is a zero count for every label. """
        counts = SM.label_counts(None)
        self.assertEqual(list(L), list(counts.index))
        self.assertTrue((counts.values == 0).all())

    def test_confusion_matrix_matches_hand_count_and_sklearn(self):
        """ confusion_matrix over (fixation, saccade) is [[4, 1], [2, 3]] and equals sklearn's. """
        conf = SM.confusion_matrix(GT, PRED, labels=["saccade", "fixation"])
        self.assertEqual([L.FIXATION, L.SACCADE], list(conf.index))   # enum order, not argument order
        np.testing.assert_array_equal([[4, 1], [2, 3]], conf.values)
        expected = skm.confusion_matrix([L.FIXATION if g == "fixation" else L.SACCADE for g in GT],
                                        [L.FIXATION if p == "fixation" else L.SACCADE for p in PRED],
                                        labels=[L.FIXATION, L.SACCADE])
        np.testing.assert_array_equal(expected, conf.values)

    def test_confusion_matrix_default_covers_every_label(self):
        """ Without `labels`, confusion_matrix is 6x6 with its only mass in the fixation and saccade cells. """
        conf = SM.confusion_matrix(GT, PRED)
        self.assertEqual((6, 6), conf.shape)
        self.assertEqual(10, conf.values.sum())
        self.assertEqual(4, conf.loc[L.FIXATION, L.FIXATION])
        self.assertEqual(3, conf.loc[L.SACCADE, L.SACCADE])


class TestSampleScores(unittest.TestCase):

    def test_cohen_kappa(self):
        """ Kappa is (0.7 - 0.5) / (1 - 0.5) = 0.4 for the reference sequences. """
        self.assertAlmostEqual(0.4, SM.cohen_kappa(GT, PRED))

    def test_mcc(self):
        """ MCC is (3*4 - 1*2) / sqrt(4*5*5*6) for the reference sequences. """
        self.assertAlmostEqual(10 / np.sqrt(600), SM.mcc(GT, PRED))

    def test_complement_nld_counts_edits_relative_to_ground_truth(self):
        """ 1-NLD is 0.75 for one substitution in 4 samples and 0 when all 4 samples need editing. """
        self.assertAlmostEqual(0.75, SM.complement_nld(["fixation", "fixation", "saccade", "saccade"],
                                                       ["fixation", "saccade", "saccade", "saccade"]))
        self.assertAlmostEqual(0.0, SM.complement_nld(["fixation", "fixation", "saccade", "saccade"],
                                                      ["saccade", "saccade", "fixation", "fixation"]))

    def test_complement_nld_is_one_for_identical_sequences(self):
        """ Identical sequences have zero edit distance. """
        self.assertEqual(1.0, SM.complement_nld(GT, GT))

    def test_precision_recall_f1_for_saccades(self):
        """ Saccade precision 3/4, recall 3/5 and F1 2*0.75*0.6/1.35, matching sklearn. """
        self.assertAlmostEqual(0.75, SM.precision(GT, PRED, "saccade"))
        self.assertAlmostEqual(0.6, SM.recall(GT, PRED, "saccade"))
        self.assertAlmostEqual(0.9 / 1.35, SM.f1_score(GT, PRED, "saccade"))
        gt_int = [L.FIXATION if g == "fixation" else L.SACCADE for g in GT]
        pr_int = [L.FIXATION if p == "fixation" else L.SACCADE for p in PRED]
        self.assertAlmostEqual(skm.precision_score(gt_int, pr_int, pos_label=L.SACCADE), SM.precision(GT, PRED, "saccade"))
        self.assertAlmostEqual(skm.recall_score(gt_int, pr_int, pos_label=L.SACCADE), SM.recall(GT, PRED, "saccade"))
        self.assertAlmostEqual(skm.f1_score(gt_int, pr_int, pos_label=L.SACCADE), SM.f1_score(GT, PRED, "saccade"))

    def test_precision_accepts_a_sequence_of_positive_labels(self):
        """ pos_labels may be a list; one saccade-only entry equals the string form. """
        self.assertEqual(SM.precision(GT, PRED, "saccade"), SM.precision(GT, PRED, ["saccade"]))

    def test_d_prime_and_criterion(self):
        """ With hit-rate 3/5 and false-alarm rate 1/5: d' = z(0.6) - z(0.2) and c = -(z(0.6) + z(0.2)) / 2. """
        z_hit, z_fa = norm.ppf(0.6), norm.ppf(0.2)
        self.assertAlmostEqual(z_hit - z_fa, SM.d_prime(GT, PRED, "saccade"))
        self.assertAlmostEqual(-0.5 * (z_hit + z_fa), SM.criterion(GT, PRED, "saccade"))
        self.assertAlmostEqual(1.09497, SM.d_prime(GT, PRED, "saccade"), places=4)

    def test_d_prime_requires_positive_labels(self):
        """ d-prime without pos_labels is rejected rather than silently NaN (M-7). """
        with self.assertRaises(ValueError):
            SM.d_prime(GT, PRED, None)
        with self.assertRaises(ValueError):
            SM.criterion(GT, PRED, None)

    def test_length_mismatch_is_rejected(self):
        """ Unequal ground-truth and prediction lengths raise ValueError. """
        with self.assertRaises(ValueError):
            SM.cohen_kappa(GT, PRED[:-1])


if __name__ == "__main__":
    unittest.main()
