"""
Extracts every Lund2013 result in scope (see docs/CODE_REVIEW.md and this session's own plan) from the merged
article-reproduction pipeline cache, comparing the OLD (real, published) detector set against the NEW
(all-Phase-E-fixes-merged) set. Reuses the exact statistics functions the article's own notebooks call - see
each section below for the specific notebook/cell this mirrors. Omnibus tests only (Friedman/Kruskal-Wallis),
per the finalized report scope - no individual pairwise post-hoc cells.

Prerequisite: lund2013_run_processing.py must have been run first (under the floor-pinned venv). Requires
PYTHONPATH pointed at this worktree - see this repo's CLAUDE.md on the editable-install trap.

Run: python -m analysis._phase_e.article_reproduction.lund2013_report_data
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
from analysis._phase_e.article_reproduction.lund2013_helpers import (
    DATASET_NAME, PROCESSED_DATA_DIR, STIMULUS_TYPE, GT1, GT2, OLD_KEYS, NEW_KEYS,
)
from analysis._phase_e.event_velocity_corrected import create_corrected_events
from analysis._phase_e.event_velocity_impact import (
    ORIG_THRESHOLDS, ANDERSSON_EXTENDED_THRESHOLDS, BIRAWO_THRESHOLDS, _load_image_events_series,
    _calc_threshold_percentiles,
)

FIXATION_LABEL, SACCADE_LABEL = 1, 2
THRESHOLD = 5  # samples; matches the article's own Delta_t<=5 convention throughout

# Published reference values (from the article's own main text / AppendixE's committed notebook output),
# used only as a sanity check that this harness's OLD side reproduces them - not hardcoded into any comparison.
PUBLISHED_REFERENCE = {
    "fig2_kappa_friedman": {"RA": (76.5, None), "MN": (61.6, None)},
    "appendixE_fixation_dprime_friedman": {"RA": (70.502712, 3.224626e-13), "MN": (53.953548, 7.537991e-10)},
    "appendixE_saccade_dprime_friedman": {"RA": (78.646900, 6.798216e-15), "MN": (56.205656, 2.645147e-10)},
    "fig3_fixation_onset_kruskal": {"RA": (997.7, None), "MN": (751.9, None)},
    "fig3_fixation_offset_kruskal": {"RA": (2070.3, None), "MN": (1394.4, None)},
    "fig3_saccade_onset_kruskal": {"RA": (2375.9, None), "MN": (1527.6, None)},
    "fig3_saccade_offset_kruskal": {"RA": (1301.5, None), "MN": (793.3, None)},
    "fig4_fixation_onset_friedman_ra": 84.6,
    "fig4_fixation_offset_friedman_ra": 79.4,
    "fig5_saccade_onset_friedman_ra": 86.9,
    "fig5_saccade_offset_friedman_ra": 73.7,
    "fig6_saccade_onset_offset_wilcoxon": {"RA": (9348, 0.001), "MN": (4671, 0.001)},
}


def _restrict(df: pd.DataFrame, keys) -> pd.DataFrame:
    """ Restrict a labeler-columned DataFrame to `keys` plus GT1/GT2 (needed so friedman_nemenyi/
    kruskal_wallis_dunns compare exactly one 7-detector group at a time, not old+new pooled together). """
    return df.T[df.T.index.get_level_values(u.PRED_STR).isin(list(keys) + [GT1, GT2])].T


def section_table2_raw_annotation_stats() -> dict:
    """ Table 2: raw annotation descriptive stats (sample/event % per label) - expected unaffected by any Phase
    E fix (pure label counts from raw annotations, no detector or velocity involved), but verified empirically
    here rather than assumed, per instruction: computed once (there is only one "version" - RA/MN's own raw
    annotations never go through any detector code at all), and separately cross-checked against
    create_corrected_events to confirm C-1 doesn't change label/event *counts* either (only derived velocity
    values, which this table doesn't report). """
    print("\n=== Table 2: raw annotation descriptive stats (sanity check, not old-vs-new) ===")
    dataset = u.load_dataset(DATASET_NAME, verbose=False)
    trial_ids = dataset[peyes.constants.TRIAL_ID_STR].unique()
    result = {}
    for annot in (GT1, GT2):
        counts_buggy, counts_fixed = {}, {}
        for tr in trial_ids:
            trial = dataset[dataset[peyes.constants.TRIAL_ID_STR] == tr]
            if annot not in trial.columns:
                continue
            t = trial[peyes.constants.T].values
            x = trial[peyes.constants.X].values
            y = trial[peyes.constants.Y].values
            pu = trial[peyes.constants.PUPIL].values
            vd = trial[peyes.constants.VIEWER_DISTANCE_STR].iloc[0]
            ps = trial[peyes.constants.PIXEL_SIZE_STR].iloc[0]
            labels = trial[annot].values
            buggy_events = peyes.create_events(labels, t, x, y, pu, vd, ps)
            fixed_events = create_corrected_events(labels, t, x, y, pu, vd, ps)
            for e in buggy_events:
                counts_buggy[e.label] = counts_buggy.get(e.label, 0) + 1
            for e in fixed_events:
                counts_fixed[e.label] = counts_fixed.get(e.label, 0) + 1
        identical = counts_buggy == counts_fixed
        print(f"{annot}: event counts per label identical old-vs-new: {identical}")
        print(f"  old: {counts_buggy}")
        print(f"  new: {counts_fixed}")
        result[annot] = {"old": counts_buggy, "new": counts_fixed, "identical": identical}
    return result


def section_fig2_sample_agreement() -> dict:
    """ Fig 2 + Appendix D2: Cohen's kappa/MCC/1-NLD sample agreement, Friedman omnibus test.
    Mirrors analysis/_article_results/lund2013/detector_analysis/fig2-sample_level_agreement.ipynb. """
    print("\n=== Fig 2 + Appendix D2: sample-level agreement (Cohen's kappa/MCC/1-NLD), Friedman ===")
    global_measures = sm.load_global_metrics(
        DATASET_NAME, PROCESSED_DATA_DIR, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1
    )
    result = {}
    for label, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
        sub = _restrict(global_measures, keys)
        stats_, pvals, _, _ = sm.friedman_nemenyi(sub, [GT1, GT2])
        print(f"-- {label} --")
        print(pd.concat([stats_, pvals], axis=1, keys=["Q", "p"]))
        result[label] = {"Q": stats_, "p": pvals}
    ref = PUBLISHED_REFERENCE["fig2_kappa_friedman"]
    print(f"Published reference (kappa, RA/MN): {ref} - compare against 'old' Q above")
    return result


def section_appendixE_sample_sensitivity() -> dict:
    """ Appendix E2: sample-level fixation/saccade sensitivity (d'/f1), Friedman omnibus test.
    Mirrors analysis/_article_results/lund2013/detector_analysis/AppendixE-discriminability_sample_level.ipynb. """
    print("\n=== Appendix E2: sample-level fixation/saccade sensitivity (d'/f1), Friedman ===")
    fixation_sdt = sm.load_sdt(
        DATASET_NAME, PROCESSED_DATA_DIR, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1
    )
    fixation_sdt = fixation_sdt.loc[[peyes.constants.D_PRIME_STR, peyes.constants.F1_STR]]
    fixation_sdt = fixation_sdt.rename(index=lambda idx: f"fixation_{idx}")
    saccade_sdt = sm.load_sdt(
        DATASET_NAME, PROCESSED_DATA_DIR, label=SACCADE_LABEL, stimulus_type=STIMULUS_TYPE, metric=None
    )
    saccade_sdt = saccade_sdt.loc[[peyes.constants.D_PRIME_STR, peyes.constants.F1_STR]]
    saccade_sdt = saccade_sdt.rename(index=lambda idx: f"saccade_{idx}")
    fixation_saccade_sdt = pd.concat([fixation_sdt, saccade_sdt], axis=0)

    result = {}
    for label, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
        sub = _restrict(fixation_saccade_sdt, keys)
        stats_, pvals, _, _ = sm.friedman_nemenyi(sub, [GT1, GT2])
        print(f"-- {label} --")
        print(pd.concat([stats_, pvals], axis=1, keys=["Q", "p"]))
        result[label] = {"Q": stats_, "p": pvals}
    print(f"Published reference: {PUBLISHED_REFERENCE['appendixE_fixation_dprime_friedman']} (fixation d')")
    print(f"Published reference: {PUBLISHED_REFERENCE['appendixE_saccade_dprime_friedman']} (saccade d')")
    return result


def section_fig3_table4_temporal_alignment() -> dict:
    """ Table 4 + Fig 3 + Appendix F2: hit-rate/RTO/RTD + Kruskal-Wallis omnibus on temporal misalignment.
    Mirrors analysis/_article_results/lund2013/detector_analysis/fig3-temporal_alignment.ipynb. """
    print("\n=== Table 4 + Fig 3 + Appendix F2: temporal alignment (hit-rate/RTO/RTD), Kruskal-Wallis ===")
    result = {}
    for event_name, label in (("fixation", FIXATION_LABEL), ("saccade", SACCADE_LABEL)):
        for channel in ("onset", "offset"):
            # ctd.load's own `label` param selects the right per-pos_labels cache file directly (fixation vs.
            # saccade time-diffs were cached separately, matching run_processing.py's 3 full_pipeline calls) -
            # no further label-level slicing needed on the returned frame.
            time_diffs = ctd.load(
                DATASET_NAME, PROCESSED_DATA_DIR, label=label, stimulus_type=STIMULUS_TYPE, channel_type=channel
            )
            key = f"{event_name}_{channel}"
            result[key] = {}
            for variant, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
                sub = _restrict(time_diffs, keys)
                try:
                    stats_, pvals, _, _ = ctd.kruskal_wallis_dunns(sub, [GT1, GT2])
                except Exception as e:  # noqa: BLE001 - report and continue rather than aborting the whole run
                    print(f"{key}/{variant}: FAILED ({e})")
                    continue
                print(f"-- {key} / {variant} --")
                print(pd.concat([stats_, pvals], axis=1, keys=["H", "p"]))
                result[key][variant] = {"H": stats_, "p": pvals}
                # hit-rate/RTO/RTD themselves (Table 4's actual printed numbers): each cell of `sub` holds an
                # array of matched time-differences (onset/offset latency per matched pair) - RTO/RTD are just
                # that array's mean/std, matching calculate_alignment_metrics()'s own rto/rtd definitions.
                rto = sub.map(lambda vals: np.nanmean(vals) if len(vals) else np.nan)
                rtd = sub.map(lambda vals: np.nanstd(vals) if len(vals) else np.nan)
                result[key][variant]["RTO"] = rto
                result[key][variant]["RTD"] = rtd
    for k in ("fixation_onset", "fixation_offset", "saccade_onset", "saccade_offset"):
        ref_key = f"fig3_{k}_kruskal"
        if ref_key in PUBLISHED_REFERENCE:
            print(f"Published reference ({k}): {PUBLISHED_REFERENCE[ref_key]}")
    return result


def section_fig4_fig5_boundary_sensitivity() -> dict:
    """ Fig 4 + Appendix G2 (fixation) and Fig 5 + Appendix H2 (saccade): boundary sensitivity (d') Friedman
    omnibus test at threshold=5. Mirrors fig4-fixation_sensitivity.ipynb / fig5-saccade_sensitivity.ipynb. """
    print(f"\n=== Fig 4/5 + Appendix G2/H2: boundary sensitivity (d') at threshold={THRESHOLD}, Friedman ===")
    result = {}
    for event_name, label in (("fixation", FIXATION_LABEL), ("saccade", SACCADE_LABEL)):
        sdt = ch_sdt.load(DATASET_NAME, PROCESSED_DATA_DIR, label=label, stimulus_type=STIMULUS_TYPE, channel_type=None)
        for channel in ("onset", "offset"):
            key = f"{event_name}_{channel}"
            result[key] = {}
            for variant, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
                sub = _restrict(sdt, keys)
                stats_, pvals, _, _ = ch_sdt.friedman_nemenyi(
                    sub, channel, THRESHOLD, [GT1, GT2], metrics=peyes.constants.D_PRIME_STR
                )
                print(f"-- {key} / {variant} --")
                print(pd.concat([stats_, pvals], axis=1, keys=["Q", "p"]))
                result[key][variant] = {"Q": stats_, "p": pvals}
    print(f"Published reference (fixation onset, RA): {PUBLISHED_REFERENCE['fig4_fixation_onset_friedman_ra']}")
    print(f"Published reference (fixation offset, RA): {PUBLISHED_REFERENCE['fig4_fixation_offset_friedman_ra']}")
    print(f"Published reference (saccade onset, RA): {PUBLISHED_REFERENCE['fig5_saccade_onset_friedman_ra']}")
    print(f"Published reference (saccade offset, RA): {PUBLISHED_REFERENCE['fig5_saccade_offset_friedman_ra']}")
    return result


def section_fig1_event_features() -> dict:
    """ Fig 1: per-labeler event count/duration/amplitude distributions - summary stats only, not a
    significance test. Mirrors fig1-detector_feature_comparisons.ipynb (COUNT/DURATION/AMPLITUDE features). """
    print("\n=== Fig 1: event count/duration/amplitude summary stats ===")
    output_dir = os.path.join(PROCESSED_DATA_DIR, DATASET_NAME)
    events = pd.read_pickle(os.path.join(output_dir, f"{peyes.constants.EVENTS_STR}.pkl"))
    stim_trial_ids = u.get_trials_for_stimulus_type(DATASET_NAME, STIMULUS_TYPE)
    events = events.loc[:, events.columns.get_level_values(peyes.constants.TRIAL_ID_STR).isin(stim_trial_ids)]
    events = events.xs(1, level=peyes.constants.ITERATION_STR, axis=1)

    result = {}
    for key in OLD_KEYS + NEW_KEYS + [GT1, GT2]:
        try:
            col = events.xs(key, level=peyes.constants.LABELER_STR, axis=1)
        except KeyError:
            continue
        flat = [e for c in col.columns for e in col[c].dropna()]
        for lbl_name, lbl_val in (("fixation", 1), ("saccade", 2)):
            subset = [e for e in flat if e.label.value == lbl_val]
            result[(key, lbl_name)] = {
                "n_events": len(subset),
                "median_duration": float(np.median([e.duration for e in subset])) if subset else np.nan,
                "median_amplitude": float(np.median([e.amplitude for e in subset])) if subset else np.nan,
            }
    for key in OLD_KEYS:
        for lbl_name in ("fixation", "saccade"):
            old_v, new_v = result.get((key, lbl_name)), result.get((f"{key}_new", lbl_name))
            if old_v and new_v:
                print(f"{key}/{lbl_name}: old={old_v} new={new_v}")
    return result


def section_table3_threshold_coverage() -> dict:
    """ Table 3: threshold-coverage percentages for RA/MN's own annotated events - only C-1-affected (no
    detector involved at all, per this session's own earlier confirmation that event-features.ipynb builds
    events directly from raw annotation labels). Directly reuses event_velocity_impact.py's already-built and
    already-validated harness (its own sanity check reproduces the notebook's committed number exactly, 0.0
    difference) rather than reimplementing it. """
    print("\n=== Table 3: threshold-coverage percentages (RA/MN annotated events) ===")
    buggy_series = _load_image_events_series(peyes.create_events)
    fixed_series = _load_image_events_series(create_corrected_events)
    result = {}
    for name, thresholds in (
            ("orig_thresholds", ORIG_THRESHOLDS),
            ("andersson_extended_thresholds", ANDERSSON_EXTENDED_THRESHOLDS),
            ("birawo_thresholds", BIRAWO_THRESHOLDS),
    ):
        old_pct = _calc_threshold_percentiles(buggy_series, thresholds)
        new_pct = _calc_threshold_percentiles(fixed_series, thresholds)
        velocity_cols = [c for c in old_pct.columns if c[0] in ("peak_velocity", "min_velocity")]
        diff = (new_pct[velocity_cols] - old_pct[velocity_cols]).round(2)
        print(f"-- {name}: new minus old (percentage points) --")
        print(diff.to_string())
        result[name] = {"old": old_pct, "new": new_pct, "diff": diff}
    return result


def section_fig6_onset_offset_wilcoxon() -> dict:
    """ Fig 6 + Appendix L3: onset-vs-offset d' Wilcoxon signed-rank, pooled across all (non-human) detectors.
    Mirrors fig6-onset_offset_comparison.ipynb's exact formula: d_prime_no_humans = d_prime.drop([GT1,GT2],
    level=PRED_STR); all_diffs = d_prime_no_humans[onset] - d_prime_no_humans[offset]; per-GT Wilcoxon on
    all_diffs.xs(gt, level=GT_STR), zero_method="pratt" (direct scipy call, not analysis/statistics/'s wrapper -
    preserved exactly since a different zero_method could itself change the p-value independent of any Phase E
    fix). Saccade: alternative="greater" (onset easier than offset); fixation: alternative="less" (offset easier). """
    print("\n=== Fig 6 + Appendix L3: onset-vs-offset d' Wilcoxon signed-rank ===")
    result = {}
    for event_name, label, alternative in (("saccade", SACCADE_LABEL, "greater"), ("fixation", FIXATION_LABEL, "less")):
        metrics = ch_sdt.load(
            dataset_name=DATASET_NAME, output_dir=PROCESSED_DATA_DIR, label=label,
            stimulus_type=STIMULUS_TYPE, threshold=THRESHOLD, channel_type=None,
        )
        d_prime = metrics.xs(peyes.constants.D_PRIME_STR, level=peyes.constants.METRIC_STR, axis=0, drop_level=True).T
        d_prime.columns.name = None
        result[event_name] = {}
        for variant, keys in (("old", OLD_KEYS), ("new", NEW_KEYS)):
            d_prime_algs = d_prime[d_prime.index.get_level_values(u.PRED_STR).isin(keys)]
            all_diffs = np.round(
                d_prime_algs[peyes.constants.ONSET_STR] - d_prime_algs[peyes.constants.OFFSET_STR], decimals=3
            )
            result[event_name][variant] = {}
            for gt in (GT1, GT2):
                diffs = all_diffs.xs(gt, level=u.GT_STR).dropna()
                w_stat, p_val = wilcoxon(diffs.values, alternative=alternative, zero_method="pratt")
                print(f"{event_name}/{variant}/GT={gt}: W={w_stat:.1f} p={p_val:.6f} N={len(diffs)} "
                      f"mean_diff={diffs.mean():.3f}")
                result[event_name][variant][gt] = {"W": w_stat, "p": p_val, "N": len(diffs), "mean_diff": diffs.mean()}
    print(f"Published reference: {PUBLISHED_REFERENCE['fig6_saccade_onset_offset_wilcoxon']}")
    return result


def main():
    output_dir = os.path.join(PROCESSED_DATA_DIR, DATASET_NAME)
    bundle = {
        "table2": section_table2_raw_annotation_stats(),
        "table3": section_table3_threshold_coverage(),
        "fig1": section_fig1_event_features(),
        "fig2_appendixD2": section_fig2_sample_agreement(),
        "appendixE2": section_appendixE_sample_sensitivity(),
        "fig3_table4_appendixF2": section_fig3_table4_temporal_alignment(),
        "fig4_fig5_appendixG2H2": section_fig4_fig5_boundary_sensitivity(),
        "fig6_appendixL3": section_fig6_onset_offset_wilcoxon(),
    }
    out_path = os.path.join(output_dir, "report_bundle.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved report bundle to {out_path}")


if __name__ == "__main__":
    main()
