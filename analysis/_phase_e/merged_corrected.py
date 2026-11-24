"""
Merges every still-deferred Phase E fix into one combined, diagnostic-only detector suite, for re-running the
article's own real analysis pipeline end to end (see docs/CODE_REVIEW.md and this session's own history for each
bug's own isolated write-up). `peyes/` is never touched - this only re-exports/combines classes that already
live in `analysis/_phase_e/`, plus one genuinely new class (`MergedIDVTDetector`) that no existing file has,
since `IDTDetector`/`IDVTDetector`/`IVTDetector`'s `_detect_impl` methods call each other by exact class name
(never `self`/`super()`), so no prior diagnostic file could pick up more than one of {D-10, D-11, D-29} for IDVT
at once.

    ivt      -> CorrectedIVTDetector          (D-29)
    ivvt     -> CorrectedIVVTDetector          (D-29, both its own threshold and the inherited saccade one)
    idt      -> production IDTDetector         (D-10 already shipped - nothing left to fix)
    idvt     -> MergedIDVTDetector (new, below) (D-10 + D-11 + D-29 combined)
    engbert  -> CorrectedEngbertDetector        (D-16)
    nh       -> CorrectedNHDetector             (D-2/D-5/D-6/D-7/D-8)
    remodnav -> CorrectedREMoDNaVDetector       (D-5/D-24)
    events   -> create_corrected_events         (C-1, both detector-produced and rater-annotated events)
"""
import copy

import numpy as np

from peyes._DataModels.Detector import IDTDetector, IDVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum

from analysis._phase_e.engbert_corrected import CorrectedEngbertDetector
from analysis._phase_e.nh_remodnav_corrected import CorrectedNHDetector, CorrectedREMoDNaVDetector
from analysis._phase_e.event_velocity_corrected import create_corrected_events
from analysis._phase_e.ivt_ivvt_corrected import CorrectedIVTDetector, CorrectedIVVTDetector

__all__ = [
    "CorrectedIVTDetector", "CorrectedIVVTDetector", "MergedIDVTDetector",
    "CorrectedEngbertDetector", "CorrectedNHDetector", "CorrectedREMoDNaVDetector",
    "create_corrected_events",
]


class MergedIDVTDetector(IDVTDetector):
    """ IDVTDetector with D-10 (via production IDTDetector, already shipped), D-11, and D-29 all combined -
    see module docstring. Body is production IDVTDetector._detect_impl verbatim (peyes/_DataModels/Detector.py),
    with two changes: `IVTDetector._detect_impl` -> `CorrectedIVTDetector._detect_impl` (D-29), and the
    smooth-pursuit catch-all `~is_fixation & ~is_saccade` -> the positive-condition
    `~is_fixation & (ivt_labels == EventLabelEnum.FIXATION)` (D-11) - matching idt_idvt_corrected.py's own
    CorrectedIDVTDetector formula, which fixes D-11 but (unlike here) still calls plain IVTDetector. """

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        idt_labels = IDTDetector._detect_impl(
            self, t, x, y, labels, viewer_distance_cm, pixel_size_cm
        )
        is_fixation = idt_labels == EventLabelEnum.FIXATION
        ivt_labels = CorrectedIVTDetector._detect_impl(
            self, t, x, y, labels, viewer_distance_cm, pixel_size_cm
        )
        is_saccade = (ivt_labels == EventLabelEnum.SACCADE) & ~is_fixation
        is_smooth_pursuit = ~is_fixation & (ivt_labels == EventLabelEnum.FIXATION)

        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        labels[(labels == EventLabelEnum.UNDEFINED) & is_fixation] = EventLabelEnum.FIXATION
        labels[(labels == EventLabelEnum.UNDEFINED) & is_saccade] = EventLabelEnum.SACCADE
        labels[(labels == EventLabelEnum.UNDEFINED) & is_smooth_pursuit] = EventLabelEnum.SMOOTH_PURSUIT
        return labels
