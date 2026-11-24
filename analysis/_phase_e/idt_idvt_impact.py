"""
Phase E: quantifies D-10's (IDTDetector/IDVTDetector) and D-11's (IDVTDetector) real-world impact, bundled
together per the maintainer's instruction rather than checked one bug at a time. Compares each detector's
corrected variant against its shipped ("buggy") variant, both at the article's real hyperparameters, on the
full real Lund2013 dataset. Mirrors nh_remodnav_impact.py's structure/mechanism (sections 1-6 of the
Engbert/D-16 precedent) - no headline-comparison section here, since unlike REMoDNaV-vs-Engbert in fig6, IDT/
IDVT don't occupy one single obviously-relevant pairwise slot in the article's own figures (they appear
across fig1-fig6 as two of nine detectors in a broad multi-detector comparison, not a specific pairwise one).

Prerequisite: analysis/_phase_e/idt_idvt_run_processing.py must have been run first (populates the pipeline
cache this script reads from). Requires PEYES_ANALYSIS_BASE_DIR + PYTHONPATH set - see that script's docstring.

Structured as `# %%`-delimited cells (this repo's convention for interactive analysis scripts) - run cell-by-cell
in an interactive Python console/IDE, or top-to-bottom as a plain script.
"""
import os

import numpy as np
import pandas as pd
import plotly.io as pio

import peyes
import analysis.utils as u
import analysis.process.preprocess as preprocess
import analysis.process.match_metrics as match_metrics
import analysis.process.sample_metrics as proc_sm
import analysis.statistics.sample_metrics as sm
import analysis.statistics.channel_sdt as ch_sdt

from analysis._phase_e.idt_idvt_helpers import DATASET_NAME, PROCESSED_DATA_DIR, FIGURES_DIR, GT1, GT2

pio.renderers.default = "browser"

GLOBAL_METRICS = [
    peyes.constants.ACCURACY_STR, peyes.constants.BALANCED_ACCURACY_STR, peyes.constants.COHENS_KAPPA_STR,
    peyes.constants.MCC_STR, peyes.constants.COMPLEMENT_NLD_STR,
]
ONSET_OFFSET_THRESHOLD = 5  # samples; matches engbert_formula_impact.py's / nh_remodnav_impact.py's precedent
FIXATION_LABEL, SACCADE_LABEL, SMOOTH_PURSUIT_LABEL = 1, 2, 4
output_dir = os.path.join(PROCESSED_DATA_DIR, DATASET_NAME)

labels = pd.read_pickle(os.path.join(output_dir, f"{peyes.constants.LABELS_STR}.pkl"))
events = pd.read_pickle(os.path.join(output_dir, f"{peyes.constants.EVENTS_STR}.pkl"))


def _dprime_means(sdt: pd.DataFrame, channel: str, gt: str) -> pd.Series:
    """ Mean d' across trials for each pred labeler, at ONSET_OFFSET_THRESHOLD, for one channel type and GT. """
    row = sdt.xs(channel, level="channel_type").xs("d_prime", level="metric").xs(ONSET_OFFSET_THRESHOLD)
    row = row.xs(gt, level=u.GT_STR)
    return row.groupby(level=u.PRED_STR).mean()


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
        # wilcoxon needs exactly 2 pred groups - sdt as loaded has both detectors in this run, so restrict
        # columns first regardless (defensive - matches nh_remodnav_impact.py's precedent).
        return sdt.loc[:, sdt.columns.get_level_values(u.PRED_STR).isin([buggy, corrected])]

    def _dprime_wilcoxon_pvalue(sdt_pair: pd.DataFrame, channel: str, gt: str) -> float:
        # some metrics (or even d_prime itself, for one specific channel/GT) can legitimately tie across all 63
        # trials - scipy's wilcoxon (default zero_method='wilcox') refuses "x - y is zero for all elements" in
        # that case, which is a real, valid outcome (no measurable difference), not an error to crash on.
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
            # relevant specifically to D-11 (IDVT's smooth-pursuit fallback) - always 0 for IDT, which has no SP.
            "n_smooth_pursuits": sum(1 for e in flat if e.label == peyes.parse_label(SMOOTH_PURSUIT_LABEL)),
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
# (1)-(6) IDT: D-10's impact

idt_results = compare_detector_pair("idt_buggy", "idt_corrected", "IDT")

# %%
# (1)-(6) IDVT: D-10 + D-11's combined impact

idvt_results = compare_detector_pair("idvt_buggy", "idvt_corrected", "IDVT")

# %%
# SAVE a compact results bundle for the writeup

results_bundle = {"idt": idt_results, "idvt": idvt_results}
pd.to_pickle(results_bundle, os.path.join(PROCESSED_DATA_DIR, "impact_summary_bundle.pkl"))
print(f"\nSaved results bundle to {os.path.join(PROCESSED_DATA_DIR, 'impact_summary_bundle.pkl')}")
print(f"Saved figures to {FIGURES_DIR}")
