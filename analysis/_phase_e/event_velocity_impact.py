"""
Real-data impact quantification for C-1 (docs/CODE_REVIEW.md) - see event_velocity_corrected.py's module
docstring for the fix itself. Unlike every other Phase E item, C-1 never touches labels/events/matching, only a
value derived after the fact from an event's already-fixed x/y/t samples - so there's no detection/matching to
re-run here, just the same real Lund2013 data built into events twice (once via the shipped, buggy
`peyes.create_events`, once via `create_corrected_events`) and compared.

Sections 1-2 below deliberately mirror `analysis/_article_results/lund2013/rater_analysis/event-features.ipynb`'s
own already-published, already-executed cells (`labels_to_events`, `events_df_to_series`, the per-event-type
feature-quantile loop, and `calc_threshold_percentile` with its three literature threshold tables) as closely as
possible, so the "buggy" run can be checked against that notebook's own committed output before trusting the
"corrected" run at all. Sections 3-4 are new: a distribution-level paired comparison, and a check of whether
fixing C-1 unmasks outlier thresholds that C-6 found "blocked on C-1" (currently dormant).

Requires PEYES_ANALYSIS_BASE_DIR to point at a directory containing datasets/Lund2013.pkl (see analysis/utils.py)
and PYTHONPATH pointed at this worktree specifically - see this repo's CLAUDE.md on the editable-install trap.

Run: python -m analysis._phase_e.event_velocity_impact
"""
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore as percentile_score

import peyes
import analysis.utils as u
from peyes._DataModels.config import EVENT_MAPPING
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils import constants as cnst
from analysis._phase_e.event_velocity_corrected import create_corrected_events

QUANTILES = [0.001, 0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99, 0.999]
VELOCITY_FEATURES = ["peak_velocity", "min_velocity"]  # median_velocity is never used in analysis/ - see research

OUTPUT_DIR = os.path.join(u.BASE_DIR, "phase_e_c1_event_velocity")

# The three literature threshold tables event-features.ipynb builds and reports, copied verbatim (event label
# values: 1=FIXATION, 2=SACCADE, 3=PSO, 4=SMOOTH_PURSUIT, 5=BLINK).
ORIG_THRESHOLDS = pd.DataFrame.from_dict({
    1: {('duration', 'min'): 55, ('dispersion', 'max'): 2.7, ('peak_velocity', 'max'): 45},
    2: {('dispersion', 'min'): 2.7, ('peak_velocity', 'min'): 45, ('min_velocity', 'min'): 45},
}).sort_index().T
ANDERSSON_EXTENDED_THRESHOLDS = pd.DataFrame.from_dict({
    1: {('duration', 'min'): 55, ('duration', 'max'): 2500, ('dispersion', 'max'): 2.7, ('peak_velocity', 'max'): 45},
    2: {
        ('duration', 'min'): 10, ('duration', 'max'): 150, ('dispersion', 'min'): 2.7,
        ('peak_velocity', 'min'): 45, ('peak_velocity', 'max'): 1000, ('min_velocity', 'min'): 45,
    },
    3: {('duration', 'min'): 4, ('duration', 'max'): 40},
    4: {('duration', 'min'): 40, ('duration', 'max'): 5000, ('min_velocity', 'min'): 26, ('peak_velocity', 'max'): 45},
    5: {('duration', 'min'): 20, ('duration', 'max'): 2500},
}).sort_index().T
BIRAWO_THRESHOLDS = pd.DataFrame.from_dict({
    1: {('dispersion', 'max'): 0.1, ('peak_velocity', 'max'): 16.5},
    2: {('dispersion', 'min'): 0.1, ('peak_velocity', 'min'): 16.5, ('peak_velocity', 'max'): 1000, ('min_velocity', 'min'): 16.5},
}).sort_index().T

# event-features.ipynb's own already-committed, already-executed output for the one ad-hoc cell it prints before
# building the threshold tables (SACCADE min_velocity vs. the 45 deg/s Andersson et al. 2016 threshold, raw
# percentile rank - not yet inverted into a "pass rate" the way calc_threshold_percentile's "min" op does).
NOTEBOOK_SACCADE_MIN_VELOCITY_45_PERCENTILE = pd.Series({"MN": 72.944297, "RA": 79.166667, "both": 76.641550})


def _labels_to_events(dataframe: pd.DataFrame, create_fn) -> pd.DataFrame:
    """ Mirrors event-features.ipynb's own `labels_to_events`, parameterized by which event-construction function
    builds the events (`peyes.create_events` for buggy, `create_corrected_events` for fixed) - everything else
    (which trials, which annotators, which samples) is byte-identical between the two calls. """
    trial_ids = dataframe[cnst.TRIAL_ID_STR].unique()
    annotators = set(dataframe.columns).intersection(
        set(ann for annots in u.DATASET_ANNOTATORS.values() for ann in annots)
    )
    event_dict = {}
    for trial_id in trial_ids:
        trial_data = dataframe[dataframe[cnst.TRIAL_ID_STR] == trial_id]
        stim_type, stim_name = trial_data[[cnst.STIMULUS_TYPE_STR, cnst.STIMULUS_NAME_STR]].values[0]
        t = trial_data[cnst.T].values
        x = trial_data[cnst.X].values
        y = trial_data[cnst.Y].values
        pupil = trial_data[cnst.PUPIL].values
        ps = trial_data[cnst.PIXEL_SIZE_STR].values[0]
        vd = trial_data[cnst.VIEWER_DISTANCE_STR].values[0]
        for annotator in annotators:
            if annotator not in trial_data.columns:
                continue
            evnts = create_fn(
                labels=trial_data[annotator].values, t=t, x=x, y=y, pupil=pupil, pixel_size=ps, viewer_distance=vd,
            )
            event_dict[(trial_id, stim_type, stim_name, annotator)] = pd.Series(evnts, name=(trial_id, annotator))
    event_df = pd.DataFrame(event_dict).T.dropna(axis=0, how='all')
    event_df.index.names = [cnst.TRIAL_ID_STR, cnst.STIMULUS_TYPE_STR, cnst.STIMULUS_NAME_STR, "annotator"]
    return event_df


def _events_df_to_series(events_df: pd.DataFrame, min_num_samples: int = 2) -> pd.Series:
    """ Mirrors event-features.ipynb's own `events_df_to_series` exactly. """
    events_as_series = events_df.groupby(level=np.arange(events_df.index.nlevels).tolist()).apply(
        lambda sub: pd.Series(sub.values.flatten()).dropna()
    )
    events_as_series = events_as_series[events_as_series.map(lambda x: x.num_samples >= min_num_samples)]
    return events_as_series


def _feature_quantiles(image_events_series: pd.Series) -> pd.DataFrame:
    """ Mirrors event-features.ipynb's own event_quantiles loop, restricted to the 2 velocity features it
    actually reports (peak_velocity, min_velocity) - duration/dispersion/num_samples are unaffected by C-1. """
    per_label = {}
    for label in EventLabelEnum:
        if label == EventLabelEnum.UNDEFINED:
            continue
        series = image_events_series[image_events_series.apply(lambda e, lbl=label: e.label == lbl)]
        if series.empty:
            continue
        counts = series.groupby(level="annotator").size().rename("")
        counts.loc["both"] = counts.sum()
        blocks = {"counts": counts}
        for feat in VELOCITY_FEATURES:
            per_q = pd.concat([
                series.groupby(level="annotator").apply(
                    lambda sub, f=feat, qq=q: sub.apply(lambda e: getattr(e, f)).quantile(qq)
                ).rename(f"{100 * q}%") for q in QUANTILES
            ], axis=1)
            per_q.loc["both"] = [series.apply(lambda e, f=feat: getattr(e, f)).quantile(q) for q in QUANTILES]
            blocks[feat] = per_q
        per_label[label.name] = pd.concat(blocks, axis=1)
    return pd.concat(per_label, axis=0, names=[cnst.EVENT_STR])


def _calc_threshold_percentiles(image_events_series: pd.Series, thresholds: pd.DataFrame) -> pd.DataFrame:
    """ Near-verbatim copy of event-features.ipynb's own `calc_threshold_percentile` (the `event_quantiles.index`
    reindex there is purely cosmetic display ordering for the notebook - dropped here since nothing downstream
    depends on row order). """
    percentiles = {}
    for idx in sorted(thresholds.index.unique()):
        label = peyes.parse_label(idx)
        series = image_events_series[image_events_series.apply(lambda e, i=idx: e.label == i)]
        counts = series.groupby(level="annotator").size().rename("total")
        counts.loc["both"] = counts.sum()
        percentiles[(label.name, "counts", "")] = counts
        for feat, op in thresholds.columns:
            threshold = thresholds.loc[idx, (feat, op)]
            if pd.isna(threshold):
                continue
            feature_data = series.map(lambda e, f=feat: round(getattr(e, f), 1))
            prntl = feature_data.groupby(level="annotator").apply(
                lambda sub, thr=threshold: percentile_score(sub, thr, kind='weak')
            ).rename((feat, op))
            prntl.loc["both"] = percentile_score(feature_data, threshold, kind='weak')
            if op == "min":
                prntl = 100 - prntl
            percentiles[(label.name, feat, op)] = prntl
    result = pd.concat(percentiles, axis=1).stack(0, future_stack=True).reorder_levels([1, 0])
    return result[sorted(result.columns)]


def _load_image_events_series(create_fn) -> pd.Series:
    dataset = peyes.datasets.lund2013(directory=u.DATASETS_DIR, save=False, verbose=False)
    events = _labels_to_events(dataset, create_fn)
    events_series = _events_df_to_series(events, min_num_samples=2)
    return events_series.xs(cnst.IMAGE_STR, level=cnst.STIMULUS_TYPE_STR)


def _section1_feature_quantiles(buggy_series: pd.Series, fixed_series: pd.Series) -> pd.DataFrame:
    buggy_q = _feature_quantiles(buggy_series)
    fixed_q = _feature_quantiles(fixed_series)
    diff = (fixed_q - buggy_q).round(2)
    print("\n=== Section 1: peak/min velocity quantiles, corrected minus buggy (deg/s) ===")
    print(diff.to_string())
    return diff


def _section2_threshold_tables(buggy_series: pd.Series, fixed_series: pd.Series) -> dict:
    print("\n=== Section 2: literature threshold pass-rates, buggy vs. corrected ===")
    saccade_buggy = buggy_series[buggy_series.apply(lambda e: e.label == EventLabelEnum.SACCADE)]
    feature_data = saccade_buggy.map(lambda e: round(e.min_velocity, 1))
    reproduced = feature_data.groupby(level="annotator").apply(
        lambda sub: percentile_score(sub, 45, kind='weak')
    )
    reproduced.loc["both"] = percentile_score(feature_data, 45, kind='weak')
    print("Sanity check - reproducing the notebook's own committed ad-hoc cell "
          "(SACCADE min_velocity vs. 45 deg/s, raw percentile rank, buggy detector):")
    print(f"  reproduced: {reproduced.to_dict()}")
    print(f"  notebook:   {NOTEBOOK_SACCADE_MIN_VELOCITY_45_PERCENTILE.to_dict()}")
    max_abs_diff = (reproduced.reindex(NOTEBOOK_SACCADE_MIN_VELOCITY_45_PERCENTILE.index)
                     - NOTEBOOK_SACCADE_MIN_VELOCITY_45_PERCENTILE).abs().max()
    print(f"  max abs difference: {max_abs_diff:.6f} (should be ~0 - confirms the harness reproduces the notebook)")

    results = {}
    for name, thresholds in (
            ("orig_thresholds", ORIG_THRESHOLDS),
            ("andersson_extended_thresholds", ANDERSSON_EXTENDED_THRESHOLDS),
            ("birawo_thresholds", BIRAWO_THRESHOLDS),
    ):
        buggy_pct = _calc_threshold_percentiles(buggy_series, thresholds)
        fixed_pct = _calc_threshold_percentiles(fixed_series, thresholds)
        velocity_cols = [c for c in buggy_pct.columns if c[0] in ("peak_velocity", "min_velocity")]
        diff = (fixed_pct[velocity_cols] - buggy_pct[velocity_cols]).round(2)
        print(f"\n--- {name}: corrected minus buggy pass-rate (percentage points) ---")
        print(diff.to_string())
        results[name] = {"buggy": buggy_pct, "fixed": fixed_pct, "diff": diff}
    return results


def _section3_distribution_comparison(buggy_series: pd.Series, fixed_series: pd.Series) -> pd.DataFrame:
    print("\n=== Section 3: paired per-event peak/min velocity, buggy vs. corrected (deg/s) ===")
    rows = []
    for label in EventLabelEnum:
        if label == EventLabelEnum.UNDEFINED:
            continue
        b = buggy_series[buggy_series.apply(lambda e, lbl=label: e.label == lbl)]
        f = fixed_series.reindex(b.index)
        if b.empty:
            continue
        for feat in VELOCITY_FEATURES:
            b_vals = b.apply(lambda e, ft=feat: getattr(e, ft)).to_numpy()
            f_vals = f.apply(lambda e, ft=feat: getattr(e, ft)).to_numpy()
            ratio = f_vals / b_vals
            rows.append({
                "label": label.name, "feature": feat, "n": len(b_vals),
                "buggy_median": np.nanmedian(b_vals), "fixed_median": np.nanmedian(f_vals),
                "buggy_max": np.nanmax(b_vals), "fixed_max": np.nanmax(f_vals),
                "median_ratio_fixed_over_buggy": np.nanmedian(ratio),
                "max_ratio_fixed_over_buggy": np.nanmax(ratio[np.isfinite(ratio)]),
            })
    summary = pd.DataFrame(rows).set_index(["label", "feature"])
    print(summary.round(3).to_string())
    return summary


def _section4_outlier_threshold_interaction(buggy_series: pd.Series, fixed_series: pd.Series) -> pd.DataFrame:
    """ C-6 (docs/CODE_REVIEW.md) found the shipped velocity/acceleration outlier checks in
    `get_outlier_reasons()` "can't fire yet, blocked on C-1" - the only two live bounds in the shipped package
    are SACCADE's max_velocity=1000 deg/s and FIXATION's max_acceleration=50000 deg/s^2
    (peyes/_DataModels/config.py). Checks how many real events flip from within-bounds to flagged once C-1 is
    fixed. Hardcoded here rather than read from `EVENT_MAPPING` live: `analysis/utils.py` NaNs both out at
    import time (also because of C-6, unrelated to C-1) so the rest of analysis/ keeps its old duration-only
    outlier behavior - reading them live here would always see NaN. """
    print("\n=== Section 4: outlier-threshold interaction (C-6 cross-reference) ===")
    assert pd.isna(EVENT_MAPPING[EventLabelEnum.SACCADE].get(cnst.MAX_VELOCITY_STR)), \
        "expected analysis/utils.py to have NaN'd this out - update the hardcoded bound below if that changed"
    assert pd.isna(EVENT_MAPPING[EventLabelEnum.FIXATION].get(cnst.MAX_ACCELERATION_STR)), \
        "expected analysis/utils.py to have NaN'd this out - update the hardcoded bound below if that changed"
    checks = [
        (EventLabelEnum.SACCADE, "peak_velocity", 1000.0),
        (EventLabelEnum.FIXATION, "peak_acceleration", 50000.0),
    ]
    rows = []
    for label, feat, bound in checks:
        b = buggy_series[buggy_series.apply(lambda e, lbl=label: e.label == lbl)]
        f = fixed_series.reindex(b.index)
        b_over = b.apply(lambda e, ft=feat, bnd=bound: getattr(e, ft) > bnd)
        f_over = f.apply(lambda e, ft=feat, bnd=bound: getattr(e, ft) > bnd)
        rows.append({
            "label": label.name, "feature": feat, "bound": bound,
            "n": len(b), "buggy_flagged": int(b_over.sum()), "fixed_flagged": int(f_over.sum()),
            "buggy_max": b.apply(lambda e, ft=feat: getattr(e, ft)).max(),
            "fixed_max": f.apply(lambda e, ft=feat: getattr(e, ft)).max(),
        })
    result = pd.DataFrame(rows).set_index(["label", "feature"])
    print(result.to_string())
    return result


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading real Lund2013 data and building events (buggy: peyes.create_events)...")
    buggy_series = _load_image_events_series(peyes.create_events)
    print("Building events (corrected: create_corrected_events)...")
    fixed_series = _load_image_events_series(create_corrected_events)
    print(f"Buggy/corrected event counts match: {len(buggy_series) == len(fixed_series)} ({len(buggy_series)} events)")

    section1 = _section1_feature_quantiles(buggy_series, fixed_series)
    section2 = _section2_threshold_tables(buggy_series, fixed_series)
    section3 = _section3_distribution_comparison(buggy_series, fixed_series)
    section4 = _section4_outlier_threshold_interaction(buggy_series, fixed_series)

    with open(os.path.join(OUTPUT_DIR, "results.pkl"), "wb") as fh:
        pickle.dump({
            "section1_quantile_diff": section1, "section2_threshold_tables": section2,
            "section3_distribution": section3, "section4_outlier_interaction": section4,
        }, fh)
    print(f"\nSaved results to {os.path.join(OUTPUT_DIR, 'results.pkl')}")


if __name__ == "__main__":
    main()
