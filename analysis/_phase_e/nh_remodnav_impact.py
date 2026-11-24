"""
Phase E, item 2: quantifies D-2/D-5/D-6/D-7/D-8's (NHDetector) and D-5/D-24's (REMoDNaVDetector) real-world
impact, bundled per detector rather than checked one bug at a time. Compares each detector's corrected variant
against its shipped ("buggy") variant, both at the article's real hyperparameters, on the full real Lund2013
dataset. Mirrors engbert_formula_impact.py's structure/mechanism (D-16's precedent), extended to two detector
pairs plus a check that nothing else drifted and a reproduction of the article's own Engbert-vs-REMoDNaV
headline comparison.

Prerequisite: analysis/_phase_e/nh_remodnav_run_processing.py must have been run first (populates the pipeline
cache this script reads from). Requires PEYES_ANALYSIS_BASE_DIR + PYTHONPATH set - see that script's docstring.

Structured as `# %%`-delimited cells (this repo's convention for interactive analysis scripts) - run cell-by-cell
in an interactive Python console/IDE, or top-to-bottom as a plain script.
"""
import os

import numpy as np
import pandas as pd
import plotly.io as pio
from scipy.stats import mannwhitneyu

import peyes
import analysis.utils as u
import analysis.process.preprocess as preprocess
import analysis.process.match_metrics as match_metrics
import analysis.process.sample_metrics as proc_sm
import analysis.statistics.sample_metrics as sm
import analysis.statistics.channel_sdt as ch_sdt

from analysis._phase_e.nh_remodnav_helpers import DATASET_NAME, PROCESSED_DATA_DIR, FIGURES_DIR, GT1, GT2

pio.renderers.default = "browser"

GLOBAL_METRICS = [
    peyes.constants.ACCURACY_STR, peyes.constants.BALANCED_ACCURACY_STR, peyes.constants.COHENS_KAPPA_STR,
    peyes.constants.MCC_STR, peyes.constants.COMPLEMENT_NLD_STR,
]
ONSET_OFFSET_THRESHOLD = 5  # samples; matches engbert_formula_impact.py's / engbert_lambdas.py's precedent
FIXATION_LABEL, SACCADE_LABEL = 1, 2
output_dir = os.path.join(PROCESSED_DATA_DIR, DATASET_NAME)

labels = pd.read_pickle(os.path.join(output_dir, f"{peyes.constants.LABELS_STR}.pkl"))
events = pd.read_pickle(os.path.join(output_dir, f"{peyes.constants.EVENTS_STR}.pkl"))


def _dprime_means(sdt: pd.DataFrame, channel: str, gt: str) -> pd.Series:
    """ Mean d' across trials for each pred labeler, at ONSET_OFFSET_THRESHOLD, for one channel type and GT. """
    row = sdt.xs(channel, level="channel_type").xs("d_prime", level="metric").xs(ONSET_OFFSET_THRESHOLD)
    row = row.xs(gt, level=u.GT_STR)
    return row.groupby(level=u.PRED_STR).mean()


def _dprime_per_trial(sdt: pd.DataFrame, channel: str, gt: str, pred: str) -> np.ndarray:
    """ Raw per-trial d' values (not just the mean) for one pred labeler - needed for the Mann-Whitney test. """
    row = sdt.xs(channel, level="channel_type").xs("d_prime", level="metric").xs(ONSET_OFFSET_THRESHOLD)
    row = row.xs(gt, level=u.GT_STR).xs(pred, level=u.PRED_STR)
    return row.dropna().values.astype(float)


def compare_detector_pair(buggy: str, corrected: str, label: str) -> dict:
    """ Sections (1)-(6) of the Engbert/D-16 precedent, run for one buggy/corrected detector-name pair. """
    print(f"\n{'=' * 80}\n{label}: {buggy} vs {corrected}\n{'=' * 80}")
    result = {}

    # (1) direct drift, sample-level, no GT involved
    direct_drift = proc_sm.calculate_global_sample_metrics(
        labels, gt_labelers=[buggy], pred_labelers=[corrected], metrics=GLOBAL_METRICS
    )
    print(f"=== (1) Direct sample-level agreement: {buggy} vs {corrected} (63 trials, per-trial stats) ===")
    print(direct_drift.T.describe().loc[["mean", "std", "min", "max"]])

    buggy_labels = labels.xs(buggy, axis=1, level=peyes.constants.LABELER_STR).xs(1, axis=1, level=peyes.constants.ITERATION_STR)
    corrected_labels = labels.xs(corrected, axis=1, level=peyes.constants.LABELER_STR).xs(1, axis=1, level=peyes.constants.ITERATION_STR)
    buggy_flat = buggy_labels.values.flatten()
    corrected_flat = corrected_labels.values.flatten()
    valid = ~(pd.isna(buggy_flat) | pd.isna(corrected_flat))
    confusion = peyes.sample_metrics.confusion_matrix(buggy_flat[valid], corrected_flat[valid])
    print(f"\n=== Pooled confusion matrix, all samples all trials (rows={buggy}, cols={corrected}) ===")
    print(confusion)

    # (2) vs-GT sample metrics + paired Wilcoxon
    global_metrics = sm.load_global_metrics(DATASET_NAME, PROCESSED_DATA_DIR, metric=None, iteration=1)
    global_metrics_pair = global_metrics.T[
        global_metrics.T.index.get_level_values(u.PRED_STR).isin([buggy, corrected])
    ].T
    global_stats, global_pvalues, global_Ns = sm.wilcoxon(global_metrics_pair, [GT1, GT2], method="exact")
    print(f"\n=== (2) Sample-level agreement with human raters (mean across 63 trials): {buggy} vs {corrected} ===")
    for gt in [GT1, GT2]:
        sub = global_metrics.T.xs(gt, level=u.GT_STR).groupby(level=u.PRED_STR).mean(numeric_only=True).T
        print(f"\n-- GT={gt} --")
        print(sub[[buggy, corrected]])
    print("\nWilcoxon p-values (paired across trials, per metric x GT):")
    print(global_pvalues)

    global_fig = sm.global_metrics_distributions_figure(global_metrics_pair, GT1, GT2)
    global_fig.write_html(os.path.join(FIGURES_DIR, f"{label}_global_sample_metrics_buggy_vs_corrected.html"))

    # (3)/(4) vs-GT fixation/saccade onset-offset d'
    fixation_sdt = ch_sdt.load(DATASET_NAME, PROCESSED_DATA_DIR, label=FIXATION_LABEL, channel_type=None)
    saccade_sdt = ch_sdt.load(DATASET_NAME, PROCESSED_DATA_DIR, label=SACCADE_LABEL, channel_type=None)

    def _pair_only(sdt: pd.DataFrame) -> pd.DataFrame:
        # wilcoxon needs exactly 2 pred groups - sdt as loaded has all 9 detectors, so restrict columns first
        return sdt.loc[:, sdt.columns.get_level_values(u.PRED_STR).isin([buggy, corrected])]

    def _dprime_wilcoxon_pvalue(sdt_pair: pd.DataFrame, channel: str, gt: str) -> float:
        # metrics="d_prime" only - the only one this report uses, and some of the others (e.g. N, a plain
        # sample count) are identical for buggy vs corrected on every trial, which scipy's wilcoxon (with the
        # default zero_method='wilcox') refuses to test at all - and even d_prime itself can legitimately tie
        # across all 63 trials for one specific channel/GT (a real, valid outcome: this fix genuinely made no
        # difference there), which needs the same graceful handling, not a crash.
        try:
            _, p, _ = ch_sdt.wilcoxon(sdt_pair, channel, ONSET_OFFSET_THRESHOLD, [gt], metrics="d_prime", method="exact")
            return float(p.loc["d_prime", gt])
        except ValueError as e:
            if "zero for all elements" not in str(e):
                raise
            return float("nan")  # identical on every trial - no paired test is possible, not an error

    dprime_pvalues = {}
    for event_name, sdt in [("FIXATION", fixation_sdt), ("SACCADE", saccade_sdt)]:
        print(f"\n=== ({'3' if event_name == 'FIXATION' else '4'}) {event_name} onset/offset d' @ threshold={ONSET_OFFSET_THRESHOLD} samples, {buggy} vs {corrected} ===")
        sdt_pair = _pair_only(sdt)
        for channel in ["onset", "offset"]:
            pvals = {}
            for gt in [GT1, GT2]:
                means = _dprime_means(sdt, channel, gt)
                print(f"{channel}/{gt}: buggy={means.get(buggy, float('nan')):.4f}  corrected={means.get(corrected, float('nan')):.4f}")
                pvals[gt] = _dprime_wilcoxon_pvalue(sdt_pair, channel, gt)
            dprime_pvalues[(event_name, channel)] = pvals
        print("\nWilcoxon p-values (d', NaN = identical on every trial, no test possible):")
        print(f"onset:  {dprime_pvalues[(event_name, 'onset')]}")
        print(f"offset: {dprime_pvalues[(event_name, 'offset')]}")

    fixation_fig = ch_sdt.multi_channel_figure(fixation_sdt, metric=peyes.constants.D_PRIME_STR, yaxis_title="d'")
    fixation_fig.write_html(os.path.join(FIGURES_DIR, f"{label}_fixation_dprime_buggy_vs_corrected.html"))
    saccade_fig = ch_sdt.multi_channel_figure(saccade_sdt, metric=peyes.constants.D_PRIME_STR, yaxis_title="d'")
    saccade_fig.write_html(os.path.join(FIGURES_DIR, f"{label}_saccade_dprime_buggy_vs_corrected.html"))

    # (5) event-level counts + direct match
    def _variant_event_counts(variant_name: str) -> dict:
        variant_events = events.xs(variant_name, axis=1, level=peyes.constants.LABELER_STR).xs(
            1, axis=1, level=peyes.constants.ITERATION_STR
        )
        flat = [e for col in variant_events.columns for e in variant_events[col].dropna()]
        return {
            "n_events": len(flat),
            "n_saccades": sum(1 for e in flat if e.label == peyes.parse_label(SACCADE_LABEL)),
            "n_fixations": sum(1 for e in flat if e.label == peyes.parse_label(FIXATION_LABEL)),
        }

    print(f"\n=== (5) Event counts, pooled across 63 trials ===")
    print(f"{buggy}:    ", _variant_event_counts(buggy))
    print(f"{corrected}:", _variant_event_counts(corrected))

    direct_matches = preprocess.match_events(
        events, gt_labelers=[buggy], pred_labelers=[corrected], matching_schemes=preprocess.DEFAULT_MATCHING_SCHEMES
    )
    direct_matched_features = match_metrics.calculate_matched_features(direct_matches)
    direct_matched_sdt = match_metrics.calculate_event_sdt_measures(events, direct_matches, pos_labels=None)
    print(f"\n=== Direct event match_ratio: fraction of {buggy} events matched by {corrected} ===")
    print(direct_matched_sdt.xs(peyes.constants.MATCH_RATIO_STR, level=peyes.constants.METRIC_STR).T.describe())

    print(f"\n=== Matched-pair differences (iou scheme) - pooled across all matched pairs ===")
    iou_features = direct_matched_features.xs("iou", level=u.MATCHING_SCHEME_STR)
    for feature in iou_features.index:
        pooled = np.concatenate([np.asarray(v, dtype=float).ravel() for v in iou_features.loc[feature].dropna()])
        if len(pooled) == 0:
            continue
        print(f"{feature}: n={len(pooled)}  mean={np.nanmean(pooled):.3f}  median={np.nanmedian(pooled):.3f}  std={np.nanstd(pooled):.3f}")

    result.update(dict(
        direct_drift=direct_drift, confusion_matrix=confusion, global_metrics_vs_gt=global_metrics_pair,
        global_pvalues=global_pvalues, fixation_sdt=fixation_sdt, saccade_sdt=saccade_sdt,
        dprime_pvalues=dprime_pvalues, direct_matched_features=direct_matched_features,
        direct_matched_sdt=direct_matched_sdt,
    ))
    return result


# %%
# (0) SANITY LOAD-CHECK: ivt/ivvt/idt/idvt/engbert and the GT columns are present and non-degenerate.
#
# NOT a before/after drift check - unlike the rejected in-place-fix plan, this diagnostic mechanism runs every
# detector exactly ONCE in one pipeline pass (nh/remodnav buggy+corrected alongside the untouched detectors), so
# there is no separate "before" run of ivt/ivvt/idt/idvt/engbert to diff against. They're included so section (7)
# has real Engbert numbers to compare REMoDNaV against - this just confirms they loaded into the cache sanely.

UNTOUCHED = ["ivt", "ivvt", "idt", "idvt", "engbert", GT1, GT2]
print("=== (0) Sanity load-check: labels for the detectors/annotators these fixes don't touch ===")
for name in UNTOUCHED:
    col = labels.xs(name, axis=1, level=peyes.constants.LABELER_STR)
    n_nan = int(col.isna().sum().sum())
    print(f"{name}: shape={col.shape}, n_nan={n_nan}")

# %%
# (1)-(6) NH: D-2/D-5/D-6/D-7/D-8's combined impact

nh_results = compare_detector_pair("nh_buggy", "nh_corrected", "NH")

# %%
# (1)-(6) REMoDNaV: D-5/D-24's combined impact

remodnav_results = compare_detector_pair("remodnav_buggy", "remodnav_corrected", "REMoDNaV")

# %%
# (7) HEADLINE: reproduce fig6-onset_offset_comparison.ipynb's "Engbert vs. REMoDNaV" Mann-Whitney on saccade d',
# holding Engbert fixed (untouched by these fixes) and swapping in REMoDNaV-buggy vs. REMoDNaV-corrected

ALPHA_BONF = 0.05 / 3  # matches fig6's own Bonferroni correction for 3 comparisons (onset/offset/diffs)
headline_results = {}
saccade_sdt = remodnav_results["saccade_sdt"]
for gt in [GT1, GT2]:
    print(f"\n=== (7) Engbert vs. REMoDNaV saccade d', GT={gt} - buggy vs. corrected REMoDNaV ===")
    engbert_onset = _dprime_per_trial(saccade_sdt, "onset", gt, "engbert")
    engbert_offset = _dprime_per_trial(saccade_sdt, "offset", gt, "engbert")
    for remodnav_variant in ["remodnav_buggy", "remodnav_corrected"]:
        remodnav_onset = _dprime_per_trial(saccade_sdt, "onset", gt, remodnav_variant)
        remodnav_offset = _dprime_per_trial(saccade_sdt, "offset", gt, remodnav_variant)
        onset_test = mannwhitneyu(remodnav_onset, engbert_onset, alternative="two-sided")
        offset_test = mannwhitneyu(remodnav_offset, engbert_offset, alternative="two-sided")
        print(f"-- {remodnav_variant} vs engbert --")
        print(f"   onset:  U={onset_test.statistic:.1f}  p={onset_test.pvalue:.4f}  {'SIGNIFICANT' if onset_test.pvalue <= ALPHA_BONF else 'n.s.'}")
        print(f"   offset: U={offset_test.statistic:.1f}  p={offset_test.pvalue:.4f}  {'SIGNIFICANT' if offset_test.pvalue <= ALPHA_BONF else 'n.s.'}")
        headline_results[(gt, remodnav_variant)] = dict(onset=onset_test, offset=offset_test)

# %%
# (8) SAVE a compact results bundle for the writeup

results_bundle = {"nh": nh_results, "remodnav": remodnav_results, "headline_engbert_vs_remodnav": headline_results}
pd.to_pickle(results_bundle, os.path.join(PROCESSED_DATA_DIR, "impact_summary_bundle.pkl"))
print(f"\nSaved results bundle to {os.path.join(PROCESSED_DATA_DIR, 'impact_summary_bundle.pkl')}")
print(f"Saved figures to {FIGURES_DIR}")
