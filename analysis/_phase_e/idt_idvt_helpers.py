import os

import numpy as np
import peyes

import analysis.utils as u
from analysis._phase_e.idt_idvt_corrected import CorrectedIDTDetector, CorrectedIDVTDetector

DATASET_NAME = "lund2013"
GT1, GT2 = "RA", "MN"

_PHASE_E_STR = "phase_e"
_IDT_IDVT_STR = "idt_idvt_impact"
PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _IDT_IDVT_STR)
FIGURES_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _IDT_IDVT_STR, DATASET_NAME, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# matches the real article call site (analysis/_article_results/lund2013/_helpers.py) exactly - both detectors
# at default algorithm params aside from dispersion_threshold=2.7.
_default_detector_params = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)
_DISPERSION_THRESHOLD = 2.7

DETECTORS = {
    "idt_buggy": peyes.create_detector(
        algorithm="idt", dispersion_threshold=_DISPERSION_THRESHOLD, **_default_detector_params
    ),
    "idt_corrected": CorrectedIDTDetector(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],  # constructor's real kwarg name
        dispersion_threshold=_DISPERSION_THRESHOLD,
    ),
    "idvt_buggy": peyes.create_detector(
        algorithm="idvt", dispersion_threshold=_DISPERSION_THRESHOLD, **_default_detector_params
    ),
    "idvt_corrected": CorrectedIDVTDetector(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],
        dispersion_threshold=_DISPERSION_THRESHOLD,
    ),
}
for key, detector in DETECTORS.items():
    detector.name = key
