"""
Phase E, item 1: quantifies D-16's real-world impact. Compares engbert_corrected (the formula as actually
published by Engbert & Kliegl, 2003) against engbert_buggy (pEYES's shipped formula), both at lambda_param=6
(the article's real hyperparameters), on the full real Lund2013 dataset. Two questions, since raw drift alone
can't say whether the fix is an improvement:
    (1) how much do the two variants directly disagree with each other?
    (2) does the corrected formula agree BETTER with the real human raters (RA, MN) - and is any difference
        statistically significant, not just numerically different?

Prerequisite: analysis/_phase_e/run_processing.py must have been run first (populates the pipeline cache this
script reads from). Requires PEYES_ANALYSIS_BASE_DIR + PYTHONPATH set - see run_processing.py's docstring.

Structured as `# %%`-delimited cells (this repo's convention for interactive analysis scripts, e.g.
analysis/_parameter_exploration/engbert_lambdas.py) - run cell-by-cell in an interactive Python console/IDE,
or top-to-bottom as a plain script.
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

from analysis._phase_e._helpers import DATASET_NAME, PROCESSED_DATA_DIR, FIGURES_DIR, GT1, GT2

pio.renderers.default = "browser"

BUGGY, CORRECTED = "engbert_buggy", "engbert_corrected"
GLOBAL_METRICS = [
    peyes.constants.ACCURACY_STR, peyes.constants.BALANCED_ACCURACY_STR, peyes.constants.COHENS_KAPPA_STR,
    peyes.constants.MCC_STR, peyes.constants.COMPLEMENT_NLD_STR,
]
ONSET_OFFSET_THRESHOLD = 5  # samples; matches analysis/_parameter_exploration/engbert_lambdas.py's precedent
output_dir = os.path.join(PROCESSED_DATA_DIR, DATASET_NAME)


def _dprime_means(sdt: pd.DataFrame, channel: str, gt: str) -> pd.Series:
    """ Mean d' across trials for each pred labeler, at ONSET_OFFSET_THRESHOLD, for one channel type and GT. """
    row = sdt.xs(channel, level="channel_type").xs("d_prime", level="metric").xs(ONSET_OFFSET_THRESHOLD)
    row = row.xs(gt, level=u.GT_STR)  # columns go from (trial, gt, pred) to (trial, pred)
    return row.groupby(level=u.PRED_STR).mean()

# %%
# (1) DIRECT DRIFT: engbert_buggy vs engbert_corrected, sample-level, no GT involved

labels = pd.read_pickle(os.path.join(output_dir, f"{peyes.constants.LABELS_STR}.pkl"))

direct_drift = proc_sm.calculate_global_sample_metrics(
    labels, gt_labelers=[BUGGY], pred_labelers=[CORRECTED], metrics=GLOBAL_METRICS
)
print("=== (1) Direct sample-level agreement: engbert_buggy vs engbert_corrected (63 trials, per-trial stats) ===")
print(direct_drift.T.describe().loc[["mean", "std", "min", "max"]])

buggy_labels = labels.xs(BUGGY, axis=1, level=peyes.constants.LABELER_STR).xs(1, axis=1, level=peyes.constants.ITERATION_STR)
corrected_labels = labels.xs(CORRECTED, axis=1, level=peyes.constants.LABELER_STR).xs(1, axis=1, level=peyes.constants.ITERATION_STR)
buggy_flat = buggy_labels.values.flatten()
corrected_flat = corrected_labels.values.flatten()
valid = ~(pd.isna(buggy_flat) | pd.isna(corrected_flat))
confusion = peyes.sample_metrics.confusion_matrix(buggy_flat[valid], corrected_flat[valid])
print("\n=== Pooled confusion matrix, all samples all trials (rows=engbert_buggy, cols=engbert_corrected) ===")
print(confusion)

# %%
# (2) VS-GT: does the corrected formula agree BETTER with human raters than the buggy one does?

global_metrics = sm.load_global_metrics(DATASET_NAME, PROCESSED_DATA_DIR, metric=None, iteration=1)
global_stats, global_pvalues, global_Ns = sm.wilcoxon(global_metrics, [GT1, GT2], method="exact")
print("=== (2) Sample-level agreement with human raters (mean across 63 trials): buggy vs corrected ===")
for gt in [GT1, GT2]:
    sub = global_metrics.T.xs(gt, level=u.GT_STR).groupby(level=u.PRED_STR).mean(numeric_only=True).T
    print(f"\n-- GT={gt} --")
    print(sub[[BUGGY, CORRECTED]])
print("\nWilcoxon p-values (engbert_buggy vs engbert_corrected, paired across trials, per metric x GT):")
print(global_pvalues)

global_fig = sm.global_metrics_distributions_figure(global_metrics, GT1, GT2)
global_fig.write_html(os.path.join(FIGURES_DIR, "global_sample_metrics_buggy_vs_corrected.html"))

# %%
# (3) VS-GT: FIXATION onset/offset discriminability (d')

FIXATION_LABEL = 1  # EventLabelEnum.FIXATION.value
fixation_sdt = ch_sdt.load(DATASET_NAME, PROCESSED_DATA_DIR, label=FIXATION_LABEL, channel_type=None)
fix_onset_stat, fix_onset_p, fix_onset_N = ch_sdt.wilcoxon(
    fixation_sdt, "onset", ONSET_OFFSET_THRESHOLD, [GT1, GT2], method="exact"
)
fix_offset_stat, fix_offset_p, fix_offset_N = ch_sdt.wilcoxon(
    fixation_sdt, "offset", ONSET_OFFSET_THRESHOLD, [GT1, GT2], method="exact"
)
print("=== (3) FIXATION onset/offset d' @ threshold=5 samples, buggy vs corrected ===")
for channel in ["onset", "offset"]:
    for gt in [GT1, GT2]:
        means = _dprime_means(fixation_sdt, channel, gt)
        print(f"{channel}/{gt}: buggy={means.get(BUGGY, float('nan')):.4f}  corrected={means.get(CORRECTED, float('nan')):.4f}")
print("\nWilcoxon p-values:")
print("onset:\n", fix_onset_p)
print("offset:\n", fix_offset_p)

fixation_dprime_fig = ch_sdt.multi_channel_figure(fixation_sdt, metric=peyes.constants.D_PRIME_STR, yaxis_title="d'")
fixation_dprime_fig.write_html(os.path.join(FIGURES_DIR, "fixation_dprime_buggy_vs_corrected.html"))

# %%
# (4) VS-GT: SACCADE onset/offset discriminability (d')

SACCADE_LABEL = 2  # EventLabelEnum.SACCADE.value
saccade_sdt = ch_sdt.load(DATASET_NAME, PROCESSED_DATA_DIR, label=SACCADE_LABEL, channel_type=None)
sac_onset_stat, sac_onset_p, sac_onset_N = ch_sdt.wilcoxon(
    saccade_sdt, "onset", ONSET_OFFSET_THRESHOLD, [GT1, GT2], method="exact"
)
sac_offset_stat, sac_offset_p, sac_offset_N = ch_sdt.wilcoxon(
    saccade_sdt, "offset", ONSET_OFFSET_THRESHOLD, [GT1, GT2], method="exact"
)
print("=== (4) SACCADE onset/offset d' @ threshold=5 samples, buggy vs corrected ===")
for channel in ["onset", "offset"]:
    for gt in [GT1, GT2]:
        means = _dprime_means(saccade_sdt, channel, gt)
        print(f"{channel}/{gt}: buggy={means.get(BUGGY, float('nan')):.4f}  corrected={means.get(CORRECTED, float('nan')):.4f}")
print("\nWilcoxon p-values:")
print("onset:\n", sac_onset_p)
print("offset:\n", sac_offset_p)

saccade_dprime_fig = ch_sdt.multi_channel_figure(saccade_sdt, metric=peyes.constants.D_PRIME_STR, yaxis_title="d'")
saccade_dprime_fig.write_html(os.path.join(FIGURES_DIR, "saccade_dprime_buggy_vs_corrected.html"))

# %%
# (5) EVENT-LEVEL: counts side by side (cached, vs-GT), and a direct buggy-vs-corrected event match

events = pd.read_pickle(os.path.join(output_dir, f"{peyes.constants.EVENTS_STR}.pkl"))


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


print("=== (5) Event counts, pooled across 63 trials ===")
print("engbert_buggy:    ", _variant_event_counts(BUGGY))
print("engbert_corrected:", _variant_event_counts(CORRECTED))

direct_matches = preprocess.match_events(
    events, gt_labelers=[BUGGY], pred_labelers=[CORRECTED], matching_schemes=preprocess.DEFAULT_MATCHING_SCHEMES
)
direct_matched_features = match_metrics.calculate_matched_features(direct_matches)
direct_matched_sdt = match_metrics.calculate_event_sdt_measures(events, direct_matches, pos_labels=None)
print("\n=== Direct event match_ratio: fraction of engbert_buggy events matched by engbert_corrected ===")
print(direct_matched_sdt.xs(peyes.constants.MATCH_RATIO_STR, level=peyes.constants.METRIC_STR).T.describe())

print("\n=== Matched-pair differences (iou scheme), buggy vs corrected - pooled across all matched pairs ===")
# each cell of direct_matched_features is itself an array of per-matched-pair values for that trial, so pool
# (flatten + concatenate) before describing - a per-trial-array .describe() would just report object dtype stats
iou_features = direct_matched_features.xs("iou", level=u.MATCHING_SCHEME_STR)
for feature in iou_features.index:
    pooled = np.concatenate([np.asarray(v, dtype=float).ravel() for v in iou_features.loc[feature].dropna()])
    print(
        f"{feature}: n={len(pooled)}  mean={np.nanmean(pooled):.3f}  "
        f"median={np.nanmedian(pooled):.3f}  std={np.nanstd(pooled):.3f}"
    )

# %%
# (6) SAVE a compact results bundle for the writeup

results_bundle = {
    "direct_drift": direct_drift,
    "confusion_matrix": confusion,
    "global_metrics_vs_gt": global_metrics,
    "global_pvalues": global_pvalues,
    "fixation_sdt": fixation_sdt,
    "fix_onset_pvalues": fix_onset_p,
    "fix_offset_pvalues": fix_offset_p,
    "saccade_sdt": saccade_sdt,
    "sac_onset_pvalues": sac_onset_p,
    "sac_offset_pvalues": sac_offset_p,
    "direct_matched_features": direct_matched_features,
    "direct_matched_sdt": direct_matched_sdt,
}
pd.to_pickle(results_bundle, os.path.join(PROCESSED_DATA_DIR, "impact_summary_bundle.pkl"))
print(f"\nSaved results bundle to {os.path.join(PROCESSED_DATA_DIR, 'impact_summary_bundle.pkl')}")
print(f"Saved figures to {FIGURES_DIR}")
