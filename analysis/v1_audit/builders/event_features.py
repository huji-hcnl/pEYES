"""
Event-feature helpers of the Lund2013 report (Tables 2 and 3): the rater events built from the raw annotations, and the
threshold-coverage percentiles of event-features.ipynb. Moved here verbatim from `event_velocity_impact.py` (parameter
`create_fn` kept) so that the report no longer depends on the C-1 drop-in modules.
"""
import numpy as np
import pandas as pd
from scipy.stats import percentileofscore as percentile_score

import peyes
import analysis.utils as u
from peyes._utils import constants as cnst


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


def _labels_to_events(dataframe: pd.DataFrame, create_fn) -> pd.DataFrame:
    """ Mirrors event-features.ipynb's own `labels_to_events`, parameterized by the event-construction function. """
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

