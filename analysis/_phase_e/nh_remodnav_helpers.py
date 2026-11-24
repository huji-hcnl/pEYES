import os

import numpy as np
import peyes

import analysis.utils as u
from analysis._phase_e.nh_remodnav_corrected import CorrectedNHDetector, CorrectedREMoDNaVDetector

DATASET_NAME = "lund2013"
GT1, GT2 = "RA", "MN"

_PHASE_E_STR = "phase_e"
_NH_REMODNAV_STR = "nh_remodnav_impact"
PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _NH_REMODNAV_STR)
FIGURES_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _NH_REMODNAV_STR, DATASET_NAME, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# matches every real article call site (analysis/_article_results/{lund2013,hfc}/_helpers.py) exactly - both
# detectors at default algorithm params aside from REMoDNaV's show_warnings=False.
_default_detector_params = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)

DETECTORS = {
    "nh_buggy": peyes.create_detector(algorithm="nh", **_default_detector_params),
    "nh_corrected": CorrectedNHDetector(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],  # constructor's real kwarg name
    ),
    "remodnav_buggy": peyes.create_detector(
        algorithm="remodnav", show_warnings=False, **_default_detector_params
    ),
    "remodnav_corrected": CorrectedREMoDNaVDetector(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],
        show_warnings=False,
    ),
}
for key, detector in DETECTORS.items():
    detector.name = key

# also include ivt/ivvt/idt/idvt/engbert (untouched by these fixes) at the real article's own hyperparameters,
# so run_processing.py's cache reflects the SAME 7-detector set the real article pipeline uses - needed for the
# fig6-style Engbert-vs-REMoDNaV headline comparison, and to positively confirm nothing else drifted.
DETECTORS.update({
    "ivt": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **_default_detector_params),
    "ivvt": peyes.create_detector(
        algorithm="ivvt", saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26,
        **_default_detector_params
    ),
    "idt": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **_default_detector_params),
    "idvt": peyes.create_detector(algorithm="idvt", dispersion_threshold=2.7, **_default_detector_params),
    "engbert": peyes.create_detector(algorithm="engbert", lambda_param=6, **_default_detector_params),
})
for key in ("ivt", "ivvt", "idt", "idvt", "engbert"):
    DETECTORS[key].name = key
