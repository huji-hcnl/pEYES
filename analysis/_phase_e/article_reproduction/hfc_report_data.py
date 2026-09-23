"""
Extracts every HFC-image result in scope (omnibus tests only, fixation-only throughout - HFC has no saccade
ground truth) from the merged article-reproduction pipeline cache, comparing OLD (real, published) vs. NEW
(all-Phase-E-fixes-merged) detector sets. Mirrors lund2013_report_data.py's approach, reusing the same
analysis/statistics/ functions - see each section for the specific HFC notebook it corresponds to.

Table 3/Fig 1-equivalents don't exist for HFC (confirmed no such notebook exists under
analysis/_article_results/hfc/ - not an oversight, see this session's own plan).

Prerequisite: hfc_run_processing.py must have been run first (under the floor-pinned venv). Requires PYTHONPATH
pointed at this worktree - see this repo's CLAUDE.md on the editable-install trap.

Run: python -m analysis._phase_e.article_reproduction.hfc_report_data
"""
import os
import pickle

import numpy as np
import pandas as pd
import peyes
from scipy.stats import wilcoxon

import analysis.utils as u
import analysis.statistics.sample_metrics as sm
import analysis.statistics.channel_sdt as ch_sdt
import analysis.statistics.channel_time_diffs as ctd
from analysis._phase_e.article_reproduction.hfc_helpers import (
    DATASET_NAME, PROCESSED_DATA_DIR, STIMULUS_TYPE, GT1, GT2, OLD_KEYS, NEW_KEYS,
)

FIXATION_LABEL = 1
THRESHOLD = 5


def _restrict(df: pd.DataFrame, keys) -> pd.DataFrame:
    return df.T[df.T.index.get_level_values(u.PRED_STR).isin(list(keys) + [GT1, GT2])].T


def section_appendixI2_sample_agreement_and_sensitivity() -> dict:
    """ Appendix I2: kappa/MCC/1-NLD sample agreement + fixation sample-level sensitivity (d'/f1), Friedman.
    Mirrors analysis/_article_results/hfc/analysis/sample_by_sample.ipynb (combines both in one notebook,
    unlike lund2013 which splits these across fig2/AppendixE). """
    print("\n=== Appendix I2: sample agreement (kappa/MCC/1-NLD) + fixation sensitivity (d'/f1), Friedman ===")
    global_measures = sm.load_global_metrics(
        DATASET_NAME, PROCESSED_DATA_DIR, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1
    )
    fixation_sdt = sm.load_sdt(
        DATASET_NAME, PROCESSED_DATA_DIR, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1
    )
    fixation_sdt = fixation_sdt.loc[[peyes.constants.D_PRIME_STR, peyes.constants.F1_STR]]

    result = {}
    for data_name, data in (("agreement", global_measures), ("fixation_sensitivity", fixation_sdt)):
        result[data_name] = {}
        for variant, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
            sub = _restrict(data, keys)
            stats_, pvals, _, _ = sm.friedman_nemenyi(sub, [GT1, GT2])
            print(f"-- {data_name} / {variant} --")
            print(pd.concat([stats_, pvals], axis=1, keys=["Q", "p"]))
            result[data_name][variant] = {"Q": stats_, "p": pvals}
    return result


def section_appendixJ1_temporal_alignment() -> dict:
    """ Appendix J1: fixation-only hit-rate/RTO/RTD (+ Kruskal-Wallis omnibus, if the underlying cache supports
    it - HFC has no saccade ground truth, so only the fixation channel exists here).
    Mirrors analysis/_article_results/hfc/analysis/temporal_alignment.ipynb. """
    print("\n=== Appendix J1: fixation temporal alignment (hit-rate/RTO/RTD), Kruskal-Wallis ===")
    result = {}
    for channel in ("onset", "offset"):
        time_diffs = ctd.load(
            DATASET_NAME, PROCESSED_DATA_DIR, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, channel_type=channel
        )
        key = f"fixation_{channel}"
        result[key] = {}
        for variant, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
            sub = _restrict(time_diffs, keys)
            try:
                stats_, pvals, _, _ = ctd.kruskal_wallis_dunns(sub, [GT1, GT2])
                print(f"-- {key} / {variant} --")
                print(pd.concat([stats_, pvals], axis=1, keys=["H", "p"]))
                result[key][variant] = {"H": stats_, "p": pvals}
            except Exception as e:  # noqa: BLE001 - report and continue rather than aborting the whole run
                print(f"{key}/{variant}: Kruskal-Wallis FAILED or not applicable ({e})")
            rto = sub.map(lambda vals: np.nanmean(vals) if len(vals) else np.nan)
            rtd = sub.map(lambda vals: np.nanstd(vals) if len(vals) else np.nan)
            result[key].setdefault(variant, {})
            result[key][variant]["RTO"] = rto
            result[key][variant]["RTD"] = rtd
    return result


def section_appendixK3_fixation_boundary_sensitivity() -> dict:
    """ Appendix K3: fixation boundary sensitivity (d') Friedman omnibus test at threshold=5.
    Mirrors analysis/_article_results/hfc/analysis/fixation_sensitivity.ipynb. """
    print(f"\n=== Appendix K3: fixation boundary sensitivity (d') at threshold={THRESHOLD}, Friedman ===")
    sdt = ch_sdt.load(
        DATASET_NAME, PROCESSED_DATA_DIR, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, channel_type=None
    )
    result = {}
    for channel in ("onset", "offset"):
        result[channel] = {}
        for variant, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
            sub = _restrict(sdt, keys)
            stats_, pvals, _, _ = ch_sdt.friedman_nemenyi(
                sub, channel, THRESHOLD, [GT1, GT2], metrics=peyes.constants.D_PRIME_STR
            )
            print(f"-- {channel} / {variant} --")
            print(pd.concat([stats_, pvals], axis=1, keys=["Q", "p"]))
            result[channel][variant] = {"Q": stats_, "p": pvals}
    return result


def section_appendixL_onset_offset_wilcoxon() -> dict:
    """ Appendix L (HFC fixation rows of Table 32): fixation onset-vs-offset d' Wilcoxon signed-rank, pooled
    across all (non-human) detectors - same formula as lund2013's fig6 (see lund2013_report_data.py's own
    docstring for the exact mechanics), fixation-only since HFC has no saccade ground truth. Mirrors
    analysis/_article_results/hfc/analysis/onset_offset_comparison.ipynb. """
    print("\n=== Appendix L: fixation onset-vs-offset d' Wilcoxon signed-rank ===")
    metrics = ch_sdt.load(
        dataset_name=DATASET_NAME, output_dir=PROCESSED_DATA_DIR, label=FIXATION_LABEL,
        stimulus_type=STIMULUS_TYPE, threshold=THRESHOLD, channel_type=None,
    )
    d_prime = metrics.xs(peyes.constants.D_PRIME_STR, level=peyes.constants.METRIC_STR, axis=0, drop_level=True).T
    d_prime.columns.name = None
    result = {}
    for variant, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
        d_prime_algs = d_prime[d_prime.index.get_level_values(u.PRED_STR).isin(keys)]
        all_diffs = np.round(
            d_prime_algs[peyes.constants.ONSET_STR] - d_prime_algs[peyes.constants.OFFSET_STR], decimals=3
        )
        result[variant] = {}
        for gt in (GT1, GT2):
            diffs = all_diffs.xs(gt, level=u.GT_STR).dropna()
            w_stat, p_val = wilcoxon(diffs.values, alternative="less", zero_method="pratt")
            print(f"{variant}/GT={gt}: W={w_stat:.1f} p={p_val:.6f} N={len(diffs)} mean_diff={diffs.mean():.3f}")
            result[variant][gt] = {"W": w_stat, "p": p_val, "N": len(diffs), "mean_diff": diffs.mean()}
    return result


def main():
    output_dir = os.path.join(PROCESSED_DATA_DIR, DATASET_NAME)
    bundle = {
        "appendixI2": section_appendixI2_sample_agreement_and_sensitivity(),
        "appendixJ1": section_appendixJ1_temporal_alignment(),
        "appendixK3": section_appendixK3_fixation_boundary_sensitivity(),
        "appendixL": section_appendixL_onset_offset_wilcoxon(),
    }
    out_path = os.path.join(output_dir, "report_bundle.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved report bundle to {out_path}")


if __name__ == "__main__":
    main()
