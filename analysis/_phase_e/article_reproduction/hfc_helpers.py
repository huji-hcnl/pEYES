"""
Detector config for the merged-fix HFC-image article reproduction - see lund2013_helpers.py's module docstring
for the general approach (two arms: PUB = published-equivalent, "_new" suffix = all six still-deferred Phase E
fixes merged; the unsuffixed keys are what `peyes.create_detector` builds today, D-10 included, and only their five
unchanged detectors serve as PUB columns). Mirrors `analysis/_article_results/hfc/_helpers.py` exactly, including its
own smaller `MATCHING_SCHEMES` subset (not the generic ~26-scheme default) - HFC was never processed at all
before this session; the raw dataset now lives at `<PEYES_ANALYSIS_BASE_DIR>/datasets/HFC.pkl`.

`full_pipeline()` (`analysis/process/full_pipeline.py`) has HFC-specific handling applied automatically,
regardless of which detector classes are passed in: since HFC's own ground truth is binary fixation/non-fixation
only, every non-FIXATION label (across detectors AND annotators) is collapsed to UNDEFINED before any metric is
computed - `events.pkl` still keeps each detector's real multi-label event boundaries, only `labels.pkl` (and
everything computed from it) is binarized. This matches the real HFC pipeline's own behavior exactly, since nothing
about the collapse depends on which detector produced a label.

Requires the floor-pinned venv for the `nh`/`nh_new` steps specifically: `NHDetector` crashes under this shared
venv's current/latest scipy on 1 of HFC-image's 10 real trials (trial 4) - confirmed directly.
"""
import os

import numpy as np
import peyes

import analysis.utils as u
from analysis._phase_e.merged_corrected import (
    CorrectedEngbertDetector, CorrectedIVTDetector, CorrectedIVVTDetector, CorrectedNHDetector,
    CorrectedREMoDNaVDetector, MergedIDVTDetector,
)
from analysis._phase_e.article_reproduction.published_detectors import PublishedIDTDetector, PublishedIDVTDetector

DATASET_NAME = "hfc"
STIMULUS_TYPE = "free_viewing"
GT1, GT2 = "RA", "MN"
MULTI_COMP = "bonferroni"
ALPHA, MARGINAL_ALPHA = 0.05, 0.075

_PHASE_E_STR = "phase_e"
_REPRO_STR = "merged_article_reproduction"
PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _REPRO_STR)
PUB_PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, f"{_REPRO_STR}_pub")
FIGURES_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _REPRO_STR, DATASET_NAME, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# matches analysis/_article_results/hfc/_helpers.py exactly.
_default_detector_params = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)
_default_detector_params_raw = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)

DETECTORS = {
    # HEAD - what peyes.create_detector builds today (identical to the article except IDT/IDVT, see PUB_DETECTORS).
    "ivt": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **_default_detector_params),
    "ivvt": peyes.create_detector(
        algorithm="ivvt", saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26,
        **_default_detector_params
    ),
    "idt": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **_default_detector_params),
    "idvt": peyes.create_detector(algorithm="idvt", dispersion_threshold=2.7, **_default_detector_params),
    "engbert": peyes.create_detector(algorithm="engbert", lambda_param=6, **_default_detector_params),
    "nh": peyes.create_detector(algorithm="nh", **_default_detector_params),
    "remodnav": peyes.create_detector(algorithm="remodnav", show_warnings=False, **_default_detector_params),

    # NEW - all six still-deferred Phase E fixes merged, same real hyperparameters.
    "ivt_new": CorrectedIVTDetector(saccade_velocity_threshold=45, **_default_detector_params_raw),
    "ivvt_new": CorrectedIVVTDetector(
        saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26, **_default_detector_params_raw
    ),
    "idt_new": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **_default_detector_params),
    "idvt_new": MergedIDVTDetector(dispersion_threshold=2.7, **_default_detector_params_raw),
    "engbert_new": CorrectedEngbertDetector(lambda_param=6, **_default_detector_params_raw),
    "nh_new": CorrectedNHDetector(**_default_detector_params_raw),
    "remodnav_new": CorrectedREMoDNaVDetector(show_warnings=False, **_default_detector_params_raw),
}
for key, detector in DETECTORS.items():
    detector.name = key

PUB_DETECTORS = {
    "idt_pub": PublishedIDTDetector(dispersion_threshold=2.7, **_default_detector_params_raw),
    "idvt_pub": PublishedIDVTDetector(dispersion_threshold=2.7, **_default_detector_params_raw),
}
for key, detector in PUB_DETECTORS.items():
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
