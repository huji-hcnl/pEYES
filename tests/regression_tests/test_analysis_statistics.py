import copy
import importlib
import unittest

import numpy as np
import pandas as pd
import scikit_posthocs as sp

import peyes
import peyes._DataModels.config as cnfg
import analysis.utils as u
import analysis.statistics._helpers as stats_helpers
import analysis.statistics.channel_sdt as csdt
import analysis.statistics.matched_sdt as msdt


class TestAnalysisHelpersAndIsolation(unittest.TestCase):

    def setUp(self) -> None:
        self._saved_event_mapping = copy.deepcopy(cnfg.EVENT_MAPPING)

    def tearDown(self) -> None:
        cnfg.EVENT_MAPPING.clear()
        cnfg.EVENT_MAPPING.update(copy.deepcopy(self._saved_event_mapping))

    def test_importing_analysis_utils_does_not_mutate_event_mapping(self) -> None:
        before = copy.deepcopy(cnfg.EVENT_MAPPING)
        importlib.reload(u)
        self.assertEqual(before, cnfg.EVENT_MAPPING)
        u.configure_article_outlier_bounds()
        self.assertTrue(np.isnan(cnfg.EVENT_MAPPING[peyes.parse_label("saccade")][peyes.constants.MAX_VELOCITY_STR]))
        self.assertTrue(
            np.isnan(cnfg.EVENT_MAPPING[peyes.parse_label("fixation")][peyes.constants.MAX_ACCELERATION_STR])
        )

    def test_friedman_nemenyi_uses_paired_blocks_and_excludes_annotators(self) -> None:
        trials = [1, 2, 3, 4, 5, 6]
        cols = pd.MultiIndex.from_product(
            [trials, ["RA"], ["MN", "IVTDetector", "IDTDetector", "NHDetector"]],
            names=[peyes.constants.TRIAL_ID_STR, u.GT_STR, u.PRED_STR],
        )
        rng = np.random.default_rng(42)
        base = np.linspace(0.2, 0.7, len(trials))
        row_vals = []
        for t_idx in range(len(trials)):
            row_vals.extend([
                0.95,
                base[t_idx] + 0.25 + 0.01 * rng.normal(),
                base[t_idx] - 0.15 + 0.01 * rng.normal(),
                np.nan if t_idx == 5 else (base[t_idx] + 0.05 + 0.01 * rng.normal()),
            ])
        df = pd.DataFrame([row_vals], index=pd.Index([peyes.constants.F1_STR], name=peyes.constants.METRIC_STR), columns=cols)

        q_stat, p_vals, nemenyi_p_vals, ns = stats_helpers.friedman_nemenyi(df, ("RA",))
        self.assertTrue(np.isfinite(q_stat.loc[peyes.constants.F1_STR, "RA"]))
        self.assertTrue(np.isfinite(p_vals.loc[peyes.constants.F1_STR, "RA"]))

        post_df = nemenyi_p_vals.loc[peyes.constants.F1_STR, "RA"]
        self.assertNotIn("MN", post_df.index)
        self.assertEqual(list(post_df.index), ["IVTDetector", "IDTDetector", "NHDetector"])

        expected_blocks = pd.DataFrame({
            det: [df.loc[peyes.constants.F1_STR, (tr, "RA", det)] for tr in trials]
            for det in ["IVTDetector", "IDTDetector", "NHDetector"]
        }).dropna(axis=0, how="any")
        expected_nemenyi = sp.posthoc_nemenyi_friedman(expected_blocks)
        np.testing.assert_allclose(post_df.values, expected_nemenyi.values, rtol=1e-12, atol=1e-12)
        self.assertEqual(int(ns.loc[peyes.constants.F1_STR, ("RA", "NHDetector")]), 5)

    def test_wilcoxon_and_calc_error_bars_handle_nans(self) -> None:
        trials = [1, 2, 3, 4, 5, 6]
        cols = pd.MultiIndex.from_product(
            [trials, ["RA"], ["IVTDetector", "IDTDetector"]],
            names=[peyes.constants.TRIAL_ID_STR, u.GT_STR, u.PRED_STR],
        )
        vals = []
        for i in range(len(trials)):
            vals.extend([float(i + 1), np.nan if i == 0 else float(i + 3)])
        df = pd.DataFrame([vals], index=pd.Index(["onset_difference"], name=peyes.constants.METRIC_STR), columns=cols)
        w_stats, p_vals, _ = stats_helpers.wilcoxon(df, ["RA"])
        self.assertTrue(np.isfinite(w_stats.loc["onset_difference", "RA"]))
        self.assertTrue(np.isfinite(p_vals.loc["onset_difference", "RA"]))

        ci_data = pd.DataFrame(
            [[1.0, 2.0, np.nan, 4.0], [5.0, np.nan, np.nan, np.nan]],
            index=[0, 1],
        )
        ci = stats_helpers.calc_error_bars(ci_data, error_bars="ci")
        self.assertTrue(np.isfinite(ci.loc[0]))
        self.assertGreater(ci.loc[0], 0.0)
        self.assertTrue(np.isnan(ci.loc[1]))

    def test_channel_and_matched_sdt_figures_handle_zero_threshold_and_hide_other_gt(self) -> None:
        idx = pd.MultiIndex.from_product(
            [["onset"], [peyes.constants.D_PRIME_STR], [0, 5]],
            names=[peyes.constants.CHANNEL_TYPE_STR, peyes.constants.METRIC_STR, peyes.constants.THRESHOLD_STR],
        )
        cols = pd.MultiIndex.from_tuples(
            [
                (1, "RA", "MN"), (1, "RA", "IVTDetector"),
                (1, "MN", "RA"), (1, "MN", "IVTDetector"),
            ],
            names=[peyes.constants.TRIAL_ID_STR, u.GT_STR, u.PRED_STR],
        )
        csdt_df = pd.DataFrame(np.ones((len(idx), len(cols))), index=idx, columns=cols)

        sub_zero = csdt._extract_sdt_subframe(csdt_df, channel_type="onset", threshold=0)
        self.assertEqual(list(sub_zero.index.get_level_values(peyes.constants.THRESHOLD_STR).unique()), [0])

        c_figs = csdt.multi_threshold_figures(csdt_df, "onset", show_other_gt=False)
        self.assertIn("GT: RA", c_figs["RA"].layout.title.text)
        self.assertIn("GT: MN", c_figs["MN"].layout.title.text)
        self.assertTrue(all(tr.name != "Other GT" for tr in c_figs["RA"].data))

        m_idx = pd.MultiIndex.from_product(
            [["window_0", "window_5"], [peyes.constants.F1_STR]],
            names=[u.MATCHING_SCHEME_STR, peyes.constants.METRIC_STR],
        )
        msdt_df = pd.DataFrame(np.full((len(m_idx), len(cols)), 0.8), index=m_idx, columns=cols)
        m_figs = msdt.multi_threshold_figures(msdt_df, "window", show_other_gt=False)
        self.assertIn("GT: RA", m_figs["RA"].layout.title.text)
        self.assertIn("GT: MN", m_figs["MN"].layout.title.text)
        self.assertTrue(all(tr.name != "Other GT" for tr in m_figs["RA"].data))


if __name__ == "__main__":
    unittest.main()
