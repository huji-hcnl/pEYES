"""
Detector config for the merged-fix Lund2013 article reproduction (see docs/CODE_REVIEW.md and this session's own
Phase E history). Two arms are compared, both at the article's real hyperparameters:

    PUB - the published-equivalent detectors: `ivt/ivvt/engbert/nh/remodnav` exactly as
          `analysis/_article_results/lund2013/_helpers.py` builds them, plus `idt_pub`/`idvt_pub`
          (`published_detectors.py`: HEAD's IDT/IDVT minus D-10). HEAD's own IDT/IDVT already include the D-10
          fix, so they do not literally reproduce the article (250/383k and 127/383k trailing samples differ).
    NEW - "_new" suffixed keys: the merged-corrected suite from `merged_corrected.py` (all six still-deferred
          Phase E fixes combined, plus D-10 via the production IDTDetector).
The unsuffixed keys (`ivt`, `idt`, ...) are what `peyes.create_detector` builds at HEAD today. Only the five
detectors HEAD leaves identical to the article serve as PUB columns; HEAD's own `idt`/`idvt` are processed too but
never compared. `idt_pub`/`idvt_pub` live in a second output directory (`PUB_PROCESSED_DATA_DIR`), run by
`lund2013_run_processing_pub.py`.

Requires the floor-pinned venv for the `nh`/`nh_new` steps specifically: `NHDetector` crashes under this shared
venv's current/latest scipy on 3 of Lund2013's 20 real image-stimulus trials (32, 42, 44) - confirmed directly,
not assumed from the 63-trial figure in D-28's original CODE_REVIEW.md entry.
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

DATASET_NAME = "lund2013"
STIMULUS_TYPE = peyes.constants.IMAGE_STR
GT1, GT2 = "RA", "MN"
MULTI_COMP = "bonferroni"
ALPHA, MARGINAL_ALPHA = 0.05, 0.075
NON_500HZ_TRIALS = [33, 34, 39, 44, 54, 58, 63]     # matches analysis/_article_results/lund2013/_helpers.py

_PHASE_E_STR = "phase_e"
_REPRO_STR = "merged_article_reproduction"
PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _REPRO_STR)
PUB_PROCESSED_DATA_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, f"{_REPRO_STR}_pub")
FIGURES_DIR = os.path.join(u.OUTPUT_DIR, _PHASE_E_STR, _REPRO_STR, DATASET_NAME, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# matches analysis/_article_results/lund2013/_helpers.py exactly.
_default_detector_params = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)
# same params, but the raw-constructor kwarg name for pad_blinks_time is pad_blinks_ms - Corrected*/Merged*
# classes are constructed directly, not via peyes.create_detector, so they need the raw name.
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

# PUB arm: only the two detectors whose HEAD implementation differs from the article's (D-10).
PUB_DETECTORS = {
    "idt_pub": PublishedIDTDetector(dispersion_threshold=2.7, **_default_detector_params_raw),
    "idvt_pub": PublishedIDVTDetector(dispersion_threshold=2.7, **_default_detector_params_raw),
}
for key, detector in PUB_DETECTORS.items():
    detector.name = key

HEAD_KEYS = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
PUB_KEYS = ["ivt", "ivvt", "idt_pub", "idvt_pub", "engbert", "nh", "remodnav"]
NEW_KEYS = [f"{k}_new" for k in HEAD_KEYS]
