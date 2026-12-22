"""
Detector config for the Lund2013 article reproduction (see CHANGELOG.md). Two arms are compared, both at the
article's real hyperparameters:

    PUB - the published arm (the article's code, tag v0.2.2 with D-10 undone). It no longer exists as code: its pipeline
          outputs are read from two frozen caches, `FROZEN_MAIN_DIR` (columns `ivt/ivvt/engbert/nh/remodnav`) and
          `FROZEN_PUB_DIR` (`idt_pub/idvt_pub`), and its velocity-derived report values from `FROZEN_P0_DIR`.
    NEW - "_new" suffixed keys: the v1.0 package itself, plain `peyes.create_detector`. `lund2013_run_processing.py`
          writes its pipeline caches to `PROCESSED_DATA_DIR` (override: env var PEYES_V1_DATA_DIR).

Requires the floor-pinned venv for the `nh_new` step specifically: `NHDetector` crashes under this shared venv's
current/latest scipy on 3 of Lund2013's 20 real image-stimulus trials (32, 42, 44).
"""
import os

import numpy as np
import peyes

import analysis.utils as u

u.configure_article_outlier_bounds()

DATASET_NAME = "lund2013"
STIMULUS_TYPE = peyes.constants.IMAGE_STR
GT1, GT2 = "RA", "MN"
MULTI_COMP = "bonferroni"
ALPHA, MARGINAL_ALPHA = 0.05, 0.075
NON_500HZ_TRIALS = [33, 34, 39, 44, 54, 58, 63]     # matches analysis/_article_results/lund2013/_helpers.py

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

# matches analysis/_article_results/lund2013/_helpers.py exactly.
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
