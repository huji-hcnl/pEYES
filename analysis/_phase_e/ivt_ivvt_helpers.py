import os

import numpy as np
import peyes

import analysis.utils as u
from analysis._phase_e.ivt_ivvt_corrected import CorrectedIVTDetector, CorrectedIVVTDetector, CorrectedIDVTDetectorD29

DATASET_NAME = "lund2013"
GT1, GT2 = "RA", "MN"

_PHASE_E_STR = "phase_e"
_IVT_IVVT_STR = "ivt_ivvt_impact"
PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _IVT_IVVT_STR)
FIGURES_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _IVT_IVVT_STR, DATASET_NAME, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# matches every real article call site (analysis/_article_results/{lund2013,hfc}/_helpers.py) exactly.
_default_detector_params = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)

DETECTORS = {
    "ivt_buggy": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **_default_detector_params),
    "ivt_corrected": CorrectedIVTDetector(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],  # constructor's real kwarg name
        saccade_velocity_threshold=45,
    ),
    "ivvt_buggy": peyes.create_detector(
        algorithm="ivvt", saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26,
        **_default_detector_params
    ),
    "ivvt_corrected": CorrectedIVVTDetector(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],
        saccade_velocity_threshold=45,
        smooth_pursuit_velocity_threshold=26,
    ),
    "idvt_buggy": peyes.create_detector(algorithm="idvt", dispersion_threshold=2.7, **_default_detector_params),
    "idvt_corrected": CorrectedIDVTDetectorD29(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],
        dispersion_threshold=2.7,
    ),
}
for key, detector in DETECTORS.items():
    detector.name = key

# also include idt/engbert (untouched by D-29) at the real article's own hyperparameters, for cache parity -
# mirrors nh_remodnav_helpers.py's own rationale. Deliberately excludes nh/remodnav: both hit D-28 (already
# documented, unrelated to D-29) - NHDetector's savgol_filter crashes on 5/63 real trials under this shared
# venv's current/latest scipy, and REMoDNaV has the identical unresolved crash reported upstream. Neither is
# needed here anyway - compare_detector_pair() below only ever reads the buggy/corrected labeler columns it's
# explicitly given, never "nh"/"remodnav".
DETECTORS.update({
    "idt": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **_default_detector_params),
    "engbert": peyes.create_detector(algorithm="engbert", lambda_param=6, **_default_detector_params),
})
for key in ("idt", "engbert"):
    DETECTORS[key].name = key
