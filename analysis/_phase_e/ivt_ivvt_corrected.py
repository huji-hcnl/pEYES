"""
Diagnostic-only subclasses implementing D-29 (peyes/_DataModels/Detector.py) - see docs/CODE_REVIEW.md. Mirrors
idt_idvt_corrected.py's/engbert_corrected.py's pattern exactly: these live outside peyes/, are never registered
in peyes.create_detector's factory, and the shipped IVTDetector/IVVTDetector/IDVTDetector are never touched.

D-29: `IGlobalThresholdDetector._get_global_threshold` converts a `"px"`-unit threshold via
`visual_angle_to_pixels`, a spatial-extent transform - correct for IDTDetector's `dispersion_threshold_deg` (a
genuine spatial extent, compared against `line_dispersion`'s pixel output), wrong for IVTDetector's
`saccade_velocity_threshold_deg` and IVVTDetector's `smooth_pursuit_velocity_threshold_deg` (both rates,
compared against `calculate_velocities`' px/s output). Since `_get_global_threshold` is shared by the one
correct call site (IDTDetector) and the two buggy ones (IVTDetector, IVVTDetector), it is deliberately left
untouched here - fixing it in place would also change IDTDetector's already-correct dispersion conversion.
Instead, `velocity_threshold_to_px` below replaces only the velocity-threshold call sites, using the same linear
per-pixel constant NHDetector/C-1's fix already use elsewhere in this codebase.

Each overridden method is the current pEYES method's body copied verbatim except for the fix, specifically to
minimize the risk of introducing any behavior difference beyond D-29. `IVVTDetector._detect_impl` calls
`super()._detect_impl(...)` (polymorphic) in production; `CorrectedIVVTDetector` must call
`CorrectedIVTDetector._detect_impl(self, ...)` explicitly instead, since `super()` from `CorrectedIVVTDetector`
resolves through `IVVTDetector -> IVTDetector`, not through `CorrectedIVTDetector` - a plain `super()` override
would silently keep using the buggy saccade threshold. `IDVTDetector._detect_impl` already calls
`IVTDetector._detect_impl` by exact class (not polymorphically) for the same reason D-10/D-11 needed the same
treatment - `CorrectedIDVTDetectorD29` swaps in `CorrectedIVTDetector._detect_impl` there, leaving the
`IDTDetector._detect_impl` call (D-10, already shipped) and the smooth-pursuit catch-all (D-11, still deferred)
exactly as production has them today, so this isolates D-29's own effect on IDVT.
"""
import copy

import numpy as np

from peyes._DataModels.Detector import IDTDetector, IDVTDetector, IVTDetector, IVVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.pixel_utils import calculate_velocities, pixels_to_visual_angle


def velocity_threshold_to_px(threshold_deg: float, vd: float, ps: float) -> float:
    """ Linear per-pixel visual-angle constant (deg/px), inverted to convert a deg/s threshold into px/s - the
    same reference formula NHDetector/C-1's fix already use, instead of running a rate through
    `visual_angle_to_pixels`'s nonlinear spatial-extent formula. """
    return threshold_deg / pixels_to_visual_angle(1, vd, ps, False)


class CorrectedIVTDetector(IVTDetector):
    """ IVTDetector with D-29 fixed. Diagnostic-only - see module docstring. """

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        if not np.isfinite(viewer_distance_cm) or viewer_distance_cm <= 0:
            raise ValueError("Viewer distance must be a positive finite number")
        if not np.isfinite(pixel_size_cm) or pixel_size_cm <= 0:
            raise ValueError("Pixel size must be a positive finite number")
        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        px_velocities = calculate_velocities(x, y, t)
        px_threshold = velocity_threshold_to_px(self.saccade_velocity_threshold_deg, viewer_distance_cm, pixel_size_cm)
        labels[(labels != EventLabelEnum.BLINK) & (px_velocities > px_threshold)] = EventLabelEnum.SACCADE
        labels[(labels != EventLabelEnum.BLINK) & (px_velocities <= px_threshold)] = EventLabelEnum.FIXATION
        self._metadata.update({
            f"{self._SACCADE_VELOCITY_THRESHOLD_STR}_deg": self.saccade_velocity_threshold_deg,
            f"{self._SACCADE_VELOCITY_THRESHOLD_STR}_px": px_threshold,
        })
        return labels


class CorrectedIVVTDetector(IVVTDetector):
    """ IVVTDetector with D-29 fixed (both its own smooth-pursuit threshold and the inherited saccade threshold).
    Diagnostic-only - see module docstring. """

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        # D-29: call the *corrected* IVT implementation directly - a plain super()._detect_impl(...) would
        # resolve to the buggy IVTDetector._detect_impl, since this class's MRO runs through IVVTDetector, not
        # through CorrectedIVTDetector. Mirrors IDVTDetector's own explicit-class-call style.
        labels = CorrectedIVTDetector._detect_impl(self, t, x, y, labels, viewer_distance_cm, pixel_size_cm)
        labels[labels == EventLabelEnum.FIXATION] = EventLabelEnum.UNDEFINED  # reset fixation labels
        px_velocities = calculate_velocities(x, y, t)
        px_threshold = velocity_threshold_to_px(
            self.smooth_pursuit_velocity_threshold_deg, viewer_distance_cm, pixel_size_cm
        )
        labels[(labels == EventLabelEnum.UNDEFINED) & (px_velocities > px_threshold)] = EventLabelEnum.SMOOTH_PURSUIT
        labels[(labels == EventLabelEnum.UNDEFINED) & (px_velocities <= px_threshold)] = EventLabelEnum.FIXATION
        self._metadata.update({
            f"{self._SMOOTH_PURSUIT_VELOCITY_THRESHOLD_STR}_deg": self.smooth_pursuit_velocity_threshold_deg,
            f"{self._SMOOTH_PURSUIT_VELOCITY_THRESHOLD_STR}_px": px_threshold,
        })
        return labels


class CorrectedIDVTDetectorD29(IDVTDetector):
    """ IDVTDetector with D-29 fixed, isolated from D-10 (already shipped, untouched here via the real
    IDTDetector._detect_impl) and D-11 (still deferred, untouched here - the smooth-pursuit catch-all below is
    copied verbatim from production, unmodified). Diagnostic-only - see module docstring. """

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
        # D-29: CorrectedIVTDetector instead of IVTDetector - everything else here is untouched production D-11
        # behavior (the ~is_fixation & ~is_saccade catch-all), copied verbatim.
        ivt_labels = CorrectedIVTDetector._detect_impl(
            self, t, x, y, labels, viewer_distance_cm, pixel_size_cm
        )
        is_saccade = (ivt_labels == EventLabelEnum.SACCADE) & ~is_fixation
        is_smooth_pursuit = ~is_fixation & ~is_saccade

        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        labels[(labels == EventLabelEnum.UNDEFINED) & is_fixation] = EventLabelEnum.FIXATION
        labels[(labels == EventLabelEnum.UNDEFINED) & is_saccade] = EventLabelEnum.SACCADE
        labels[(labels == EventLabelEnum.UNDEFINED) & is_smooth_pursuit] = EventLabelEnum.SMOOTH_PURSUIT
        return labels
