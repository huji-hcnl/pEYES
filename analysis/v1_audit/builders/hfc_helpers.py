"""
Detector config for the HFC-image article reproduction - see lund2013_helpers.py's module docstring for the arms (PUB =
frozen caches of the article's code, "_new" suffix = the v1.0 package built with plain `peyes.create_detector`).
Mirrors `analysis/_article_results/hfc/_helpers.py` exactly, including its own smaller `MATCHING_SCHEMES` subset (not the
generic ~26-scheme default); the raw dataset lives at `<PEYES_ANALYSIS_BASE_DIR>/datasets/HFC.pkl`.

`full_pipeline()` (`analysis/process/full_pipeline.py`) has HFC-specific handling applied automatically,
regardless of which detector classes are passed in: since HFC's own ground truth is binary fixation/non-fixation
only, every non-FIXATION label (across detectors AND annotators) is collapsed to UNDEFINED before any metric is
computed - `events.pkl` still keeps each detector's real multi-label event boundaries, only `labels.pkl` (and
everything computed from it) is binarized.

Requires the floor-pinned venv for the `nh_new` step specifically: `NHDetector` crashes under this shared
venv's current/latest scipy on 1 of HFC-image's 10 real trials (trial 4).
"""
import os

import numpy as np
import peyes

import analysis.utils as u

u.configure_article_outlier_bounds()

DATASET_NAME = "hfc"
STIMULUS_TYPE = "free_viewing"
GT1, GT2 = "RA", "MN"
MULTI_COMP = "bonferroni"
ALPHA, MARGINAL_ALPHA = 0.05, 0.075

_PHASE_E_STR = "phase_e"
_REPRO_STR = "merged_article_reproduction"
_AUDIT_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
_BASE_DIR = os.environ.get("PEYES_ANALYSIS_BASE_DIR") or u.BASE_DIR
_OUTPUT_DIR = os.path.join(_BASE_DIR, peyes.constants.OUTPUT_STR)
_LOCAL_V1 = os.path.join(_AUDIT_DATA_DIR, "v1_release")
_LOCAL_P0 = os.path.join(_AUDIT_DATA_DIR, "frozen_p0")
PROCESSED_DATA_DIR = os.environ.get("PEYES_V1_DATA_DIR") or (
    _LOCAL_V1 if os.path.isdir(_LOCAL_V1) else os.path.join(_OUTPUT_DIR, _PHASE_E_STR, "v1_release")
)
FROZEN_MAIN_DIR = os.path.join(_OUTPUT_DIR, _PHASE_E_STR, _REPRO_STR)
FROZEN_PUB_DIR = os.path.join(_OUTPUT_DIR, _PHASE_E_STR, f"{_REPRO_STR}_pub")
FROZEN_P0_DIR = _LOCAL_P0 if os.path.isdir(_LOCAL_P0) else os.path.join(_BASE_DIR, "frozen_p0")

# matches analysis/_article_results/hfc/_helpers.py exactly.
_default_detector_params = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)

DETECTORS = {
    "ivt_new": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **_default_detector_params),
    "ivvt_new": peyes.create_detector(
        algorithm="ivvt", saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26,
        **_default_detector_params
    ),
    "idt_new": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **_default_detector_params),
    "idvt_new": peyes.create_detector(algorithm="idvt", dispersion_threshold=2.7, **_default_detector_params),
    "engbert_new": peyes.create_detector(algorithm="engbert", lambda_param=6, **_default_detector_params),
    "nh_new": peyes.create_detector(algorithm="nh", **_default_detector_params),
    "remodnav_new": peyes.create_detector(algorithm="remodnav", show_warnings=False, **_default_detector_params),
}
for key, detector in DETECTORS.items():
    detector.name = key

HEAD_KEYS = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
PUB_KEYS = ["ivt", "ivvt", "idt_pub", "idvt_pub", "engbert", "nh", "remodnav"]
NEW_KEYS = [f"{k}_new" for k in HEAD_KEYS]

_MATCH_BY_STR = "match_by"
MATCHING_SCHEMES = {
    'l2': {_MATCH_BY_STR: 'l2', 'max_l2': 15},
    **{f"window_{w}": {
        _MATCH_BY_STR: 'window', 'max_onset_difference': w, 'max_offset_difference': w} for w in np.arange(0, 21, 5)
    },
}
