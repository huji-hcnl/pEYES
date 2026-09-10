"""
Diagnostic-only subclasses implementing D-10 (IDTDetector/IDVTDetector) and D-11 (IDVTDetector) - see
docs/CODE_REVIEW.md. Mirrors engbert_corrected.py's/nh_remodnav_corrected.py's pattern exactly: these live
outside peyes/, are never registered in peyes.create_detector's factory, and the shipped IDTDetector/
IDVTDetector are never touched.

Each overridden method is the current pEYES method's body copied verbatim except for the fix(es) it exists to
apply, specifically to minimize the risk of introducing any behavior difference beyond the named bugs.
IDTDetector.__DISPERSION_THRESHOLD_STR is name-mangled and can't be referenced the normal way from a
subclass - see the inline note at that site. IDVTDetector's own `_detect_impl` calls `IDTDetector._detect_impl`
by its exact class (not polymorphically via `self`/`super()`), so CorrectedIDVTDetector must do the same with
CorrectedIDTDetector explicitly - inheritance alone would not pick up the D-10 fix "for free".
"""
import copy

import numpy as np

from peyes._DataModels.Detector import IDTDetector, IDVTDetector, IVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.pixel_utils import line_dispersion


class CorrectedIDTDetector(IDTDetector):
    """ IDTDetector with D-10 fixed. Diagnostic-only - see module docstring. """

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        ws = self._calculate_window_size_samples(t)
        px_threshold = self._get_global_threshold(self.dispersion_threshold_deg, "px", viewer_distance_cm,
                                                  pixel_size_cm)
        start_idx, end_idx = 0, ws
        is_fixation = False
        while end_idx <= len(t):
            dispersion = line_dispersion(x[start_idx:end_idx], y[start_idx:end_idx])
            if dispersion < px_threshold:
                # label all samples in the window as fixation and expand window to the right
                is_fixation = True
                labels[start_idx: end_idx] = EventLabelEnum.FIXATION
                end_idx += 1
            elif is_fixation:
                # start new window in the end of the old one
                start_idx = end_idx - 1
                end_idx = start_idx + ws
                is_fixation = False
            else:
                # label current sample as saccade and start new window in the next sample
                labels[start_idx] = EventLabelEnum.SACCADE
                start_idx += 1
                end_idx += 1
        # D-10 fix: the loop condition `end_idx <= len(t)` can exit while samples [start_idx, len(t)) were
        # never evaluated at all - this happens when the last iteration resets the window via the
        # `elif is_fixation` branch (which writes nothing itself) and the reset window no longer fits before
        # len(t). Those samples were previously left UNDEFINED by omission, not by a real classification.
        # Extend the final window to the true end of the array and evaluate/label it the same way the loop
        # body would have.
        if start_idx < len(t):
            dispersion = line_dispersion(x[start_idx:len(t)], y[start_idx:len(t)])
            if dispersion < px_threshold:
                labels[start_idx:len(t)] = EventLabelEnum.FIXATION
            else:
                labels[start_idx:len(t)] = EventLabelEnum.SACCADE
        self._metadata.update({
            f"{self._IDTDetector__DISPERSION_THRESHOLD_STR}_deg": self.dispersion_threshold_deg,
            f"{self._IDTDetector__DISPERSION_THRESHOLD_STR}_px": px_threshold,
        })
        return labels


class CorrectedIDVTDetector(IDVTDetector):
    """ IDVTDetector with D-10 (via CorrectedIDTDetector) and D-11 fixed. Diagnostic-only - see module docstring. """

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        # D-10: call the *corrected* IDT implementation directly, matching the original's own style of calling
        # IDTDetector._detect_impl by exact class rather than polymorphically - inheritance alone wouldn't pick
        # up the fix here, since the original hardcodes the exact class it calls.
        idt_labels = CorrectedIDTDetector._detect_impl(self, t, x, y, labels, viewer_distance_cm, pixel_size_cm)
        is_fixation = idt_labels == EventLabelEnum.FIXATION
        ivt_labels = IVTDetector._detect_impl(self, t, x, y, labels, viewer_distance_cm, pixel_size_cm)
        is_saccade = (ivt_labels == EventLabelEnum.SACCADE) & ~is_fixation
        # D-11 fix: smooth pursuit was `~is_fixation & ~is_saccade`, a negative condition that also swept in
        # samples where velocity is NaN (first sample, blink-adjacent) - ivt_labels stays UNDEFINED there
        # rather than SACCADE, so the old formula silently counted it as smooth pursuit by default. Make SP an
        # explicit positive condition instead: it requires ivt_labels to positively say FIXATION (a real,
        # finite, sub-threshold velocity), not merely "not saccade".
        is_smooth_pursuit = ~is_fixation & (ivt_labels == EventLabelEnum.FIXATION)

        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        labels[(labels == EventLabelEnum.UNDEFINED) & is_fixation] = EventLabelEnum.FIXATION
        labels[(labels == EventLabelEnum.UNDEFINED) & is_saccade] = EventLabelEnum.SACCADE
        labels[(labels == EventLabelEnum.UNDEFINED) & is_smooth_pursuit] = EventLabelEnum.SMOOTH_PURSUIT
        return labels
