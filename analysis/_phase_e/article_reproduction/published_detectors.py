"""
"Published-equivalent" IDT/IDVT detectors: HEAD's IDTDetector/IDVTDetector minus D-10 (git 013f703), i.e. the
behavior every result in Nir & Deouell (2026) was actually produced with. D-10 has since been shipped to
`peyes/`, so HEAD's own detectors already differ from the article on a small number of raw trailing samples
(250/383k for IDT, 127/383k for IDVT on the full Lund2013 dataset, per that commit's message) - re-running
the article's analysis with plain `peyes.create_detector("idt"/"idvt")` therefore does not literally reproduce
the published numbers, only nearly. These two classes restore the pre-D-10 behavior so that an "old" arm can be
verified against the article's own committed outputs exactly. Every other detector is untouched between the
article's version and HEAD (`CLAUDE.md`, and confirmed here against the committed notebook outputs).

Diagnostic-only (`peyes/` is never touched, never registered in `peyes.create_detector`). Bodies are copied
verbatim from the respective HEAD methods except for the omitted D-10 block and, for IDVT, the explicit call to
`PublishedIDTDetector._detect_impl` (IDVTDetector calls `IDTDetector._detect_impl` by exact class name, so
inheritance alone would not route to the pre-D-10 version).
"""
import copy

import numpy as np

from peyes._DataModels.Detector import IDTDetector, IDVTDetector, IVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.pixel_utils import line_dispersion

_DISPERSION_THRESHOLD_STR = "dispersion_threshold"


class PublishedIDTDetector(IDTDetector):
    """ IDTDetector without D-10: a trial's trailing `[start_idx, len(t))` samples stay unlabeled. """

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
                is_fixation = True
                labels[start_idx: end_idx] = EventLabelEnum.FIXATION
                end_idx += 1
            elif is_fixation:
                start_idx = end_idx - 1
                end_idx = start_idx + ws
                is_fixation = False
            else:
                labels[start_idx] = EventLabelEnum.SACCADE
                start_idx += 1
                end_idx += 1
        self._metadata.update({
            f"{_DISPERSION_THRESHOLD_STR}_deg": self.dispersion_threshold_deg,
            f"{_DISPERSION_THRESHOLD_STR}_px": px_threshold,
        })
        return labels


class PublishedIDVTDetector(IDVTDetector):
    """ IDVTDetector whose IDT half is the pre-D-10 one. D-11/D-29 are deliberately left as shipped/buggy - this
    reproduces the article's own IDVT, not any fix. """

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        idt_labels = PublishedIDTDetector._detect_impl(
            self, t, x, y, labels, viewer_distance_cm, pixel_size_cm
        )
        is_fixation = idt_labels == EventLabelEnum.FIXATION
        ivt_labels = IVTDetector._detect_impl(
            self, t, x, y, labels, viewer_distance_cm, pixel_size_cm
        )
        is_saccade = (ivt_labels == EventLabelEnum.SACCADE) & ~is_fixation
        is_smooth_pursuit = ~is_fixation & ~is_saccade

        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        labels[(labels == EventLabelEnum.UNDEFINED) & is_fixation] = EventLabelEnum.FIXATION
        labels[(labels == EventLabelEnum.UNDEFINED) & is_saccade] = EventLabelEnum.SACCADE
        labels[(labels == EventLabelEnum.UNDEFINED) & is_smooth_pursuit] = EventLabelEnum.SMOOTH_PURSUIT
        return labels
