"""
Shared pipeline logic for the dependency-drift regression test (`test_dependency_drift.py`) and the golden
fixture generator (`fixtures/generate_golden.py`). Both call the exact same code so the comparison catches
silent numerical drift across NumPy/Pandas/SciPy/Python versions.

Exercises all seven detectors (`ivt`, `ivvt`, `idt`, `idvt`, `engbert`, `nh`, `remodnav`), event kinematic
summaries, event matching (`iou` and `window_10`), matched-event geometric/timing features, and all seven
event-level SDT measures (`match_ratio`, `precision`, `recall`, `f1`, `false_alarm_rate`, `d_prime`,
`criterion`).
"""
from typing import Dict

import numpy as np
import pandas as pd

import peyes
from peyes._DataModels.Detector import BaseDetector
import analysis.process.preprocess as preprocess
import analysis.process.match_metrics as match_metrics

GT_LABELERS = ["RA", "MN"]

MATCHING_SCHEMES = {
    "iou": {"match_by": "iou", "min_iou": 1 / 3},
    "window_10": {"match_by": "window", "max_onset_difference": 10, "max_offset_difference": 10},
}

_DEFAULT_DETECTOR_PARAMS = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)
_KINEMATIC_COLS = [
    "label",
    peyes.constants.DURATION_STR,
    peyes.constants.AMPLITUDE_STR,
    peyes.constants.AZIMUTH_STR,
    peyes.constants.DISPERSION_STR,
    peyes.constants.PEAK_VELOCITY_STR,
    peyes.constants.MEDIAN_VELOCITY_STR,
    peyes.constants.PEAK_ACCELERATION_STR,
]


def build_detectors() -> Dict[str, BaseDetector]:
    detectors = {
        "ivt": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **_DEFAULT_DETECTOR_PARAMS),
        "ivvt": peyes.create_detector(
            algorithm="ivvt",
            saccade_velocity_threshold=45,
            smooth_pursuit_velocity_threshold=12,
            **_DEFAULT_DETECTOR_PARAMS,
        ),
        "idt": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **_DEFAULT_DETECTOR_PARAMS),
        "idvt": peyes.create_detector(algorithm="idvt", dispersion_threshold=2.7, **_DEFAULT_DETECTOR_PARAMS),
        "engbert": peyes.create_detector(algorithm="engbert", lambda_param=6, **_DEFAULT_DETECTOR_PARAMS),
        "nh": peyes.create_detector(algorithm="nh", **_DEFAULT_DETECTOR_PARAMS),
        "remodnav": peyes.create_detector(algorithm="remodnav", show_warnings=False, **_DEFAULT_DETECTOR_PARAMS),
    }
    for key, det in detectors.items():
        det.name = key
    return detectors


def _summarize_event_kinematics(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    index_tuples = []
    for col in events.columns:
        col_events = events[col].dropna().tolist()
        for ev_idx, ev in enumerate(col_events):
            index_tuples.append((*col, ev_idx))
            rows.append([
                int(ev.label),
                float(ev.duration),
                float(ev.amplitude),
                float(ev.azimuth),
                float(ev.dispersion),
                float(ev.peak_velocity),
                float(ev.median_velocity),
                float(ev.peak_acceleration),
            ])
    idx = pd.MultiIndex.from_tuples(
        index_tuples,
        names=[
            peyes.constants.TRIAL_ID_STR,
            peyes.constants.LABELER_STR,
            peyes.constants.ITERATION_STR,
            peyes.constants.EVENT_STR,
        ],
    )
    return pd.DataFrame(rows, index=idx, columns=_KINEMATIC_COLS)


def run_slice(dataset: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Runs the detect -> events -> match -> metrics pipeline on the synthetic dataset slice and returns
    DataFrame-only results for exact/tolerant golden comparison.
    """
    detectors = build_detectors()
    labels, _metadata, events = preprocess.detect_labels_and_events(
        dataset, list(detectors.values()), GT_LABELERS, num_iterations=1, verbose=False
    )
    matches = preprocess.match_events(
        events, GT_LABELERS, matching_schemes=dict(MATCHING_SCHEMES), allow_xmatch=False
    )
    matched_features = match_metrics.calculate_matched_features(matches)
    pos_labels = [peyes.parse_label("fixation"), peyes.parse_label("saccade")]
    sdt_measures = match_metrics.calculate_event_sdt_measures(events, matches, pos_labels=pos_labels)
    event_kinematics = _summarize_event_kinematics(events)
    return {
        "labels": labels,
        "event_kinematics": event_kinematics,
        "matched_features": matched_features,
        "sdt_measures": sdt_measures,
    }
