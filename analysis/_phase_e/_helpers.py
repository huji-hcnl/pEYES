import os

import numpy as np
import peyes

import analysis.utils as u
from analysis._phase_e.engbert_corrected import CorrectedEngbertDetector

DATASET_NAME = "lund2013"
GT1, GT2 = "RA", "MN"

_PHASE_E_STR = "phase_e"
_ENGBERT_FORMULA_STR = "engbert_formula_impact"
PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _ENGBERT_FORMULA_STR)
FIGURES_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _ENGBERT_FORMULA_STR, DATASET_NAME, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# lambda_param=6 (not EngbertDetector's own class default of 5) matches every real article call site
# (analysis/_article_results/{lund2013,hfc}/_helpers.py, tests/regression_tests/_harness.py) - this is how
# Engbert actually ran for the published results, so it's what "same hyperparameters" must mean here.
_default_detector_params = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)

DETECTORS = {
    "engbert_buggy": peyes.create_detector(
        algorithm="engbert", lambda_param=6, **_default_detector_params
    ),
    "engbert_corrected": CorrectedEngbertDetector(
        missing_value=_default_detector_params["missing_value"],
        min_event_duration=_default_detector_params["min_event_duration"],
        pad_blinks_ms=_default_detector_params["pad_blinks_time"],  # constructor's real kwarg name
        lambda_param=6,
    ),
}
for key, detector in DETECTORS.items():
    detector.name = key
