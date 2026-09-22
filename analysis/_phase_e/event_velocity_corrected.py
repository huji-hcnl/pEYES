"""
Diagnostic-only fix for C-1 (peyes/_DataModels/Event.py) - see docs/CODE_REVIEW.md. `BaseEvent.velocities()`/
`accelerations()` compute a raw px/s (or px/s^2) *rate* and then run it through `pixels_to_visual_angle`, a
transform built for a spatial pixel *extent* (it saturates near +-180 deg/s via arctan at high pixel-speeds).
`NHDetector._velocities_and_accelerations` (peyes/_DataModels/Detector.py) already does this exact conversion
correctly elsewhere in this codebase: multiply the raw px-rate by a linear per-pixel constant,
`pixels_to_visual_angle(1, viewer_distance, pixel_size)`, instead of mapping the rate through the angle
transform. This file applies that same fix to `Event`, diagnostic-only - the shipped `peyes/_DataModels/Event.py`
is never touched, and nothing here is registered with any real factory.

`BaseEvent.velocities`/`accelerations` are marked `@final`, but `typing.final` is a static-analysis-only marker:
nothing prevents a runtime override, and every consumer (`peak_velocity`, `median_velocity`, `min_velocity`,
`peak_acceleration`, `summary()`, `get_outlier_reasons()`) calls through `self.`, so overriding just these two
methods propagates transparently. `BaseEvent.make`/`make_multiple` are `@final @staticmethod`s with a hardcoded
class dispatch (not reachable via inheritance), so `make_corrected`/`make_corrected_multiple` below are
standalone copies of that dispatch rather than overrides.
"""
from typing import List, Optional, Union

import numpy as np

from peyes._DataModels.Event import (
    BaseEvent, EventSequenceType, FixationEvent, SaccadeEvent, PSOEvent, SmoothPursuitEvent, BlinkEvent,
)
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._DataModels.UnparsedEventLabel import UnparsedEventLabelType, UnparsedEventLabelSequenceType
from peyes._utils.event_utils import parse_label
from peyes._utils.pixel_utils import calculate_accelerations, calculate_velocities, pixels_to_visual_angle
from peyes._utils.vector_utils import get_chunk_indices


def px_to_deg_constant(viewer_distance: float, pixel_size: float) -> float:
    """ Linear per-pixel visual-angle constant (deg/px) - the same reference formula NHDetector already uses. """
    return pixels_to_visual_angle(1, viewer_distance, pixel_size, False)


class _CorrectedVelocityMixin:
    """ Overrides velocities()/accelerations() to fix C-1 - see module docstring. Bodies are BaseEvent's own,
    copied verbatim, except the deg/rad branches multiply by the linear constant instead of mapping the rate
    through `pixels_to_visual_angle`. """

    def velocities(self, unit: str = 'px') -> np.ndarray:
        px_velocities = calculate_velocities(self._x, self._y, self._t)
        unit = unit.lower()
        if unit in {"px", "pixel", "pixels", "px/sec"}:
            return px_velocities
        deg_velocities = px_velocities * px_to_deg_constant(self._viewer_distance, self._pixel_size)
        if unit in {"deg", "degree", "degrees", "deg/sec"}:
            return deg_velocities
        if unit in {"rad", "radian", "radians", "rad/sec"}:
            return np.deg2rad(deg_velocities)
        raise ValueError(f"unit must be one of `px`, `deg`, or `rad`, not `{unit}`")

    def accelerations(self, unit: str = 'px') -> np.ndarray:
        px_accelerations = calculate_accelerations(self._x, self._y, self._t)
        unit = unit.lower()
        if unit in {"px", "pixel", "pixels", "px/sec"}:
            return px_accelerations
        deg_accelerations = px_accelerations * px_to_deg_constant(self._viewer_distance, self._pixel_size)
        if unit in {"deg", "degree", "degrees", "deg/sec"}:
            return deg_accelerations
        if unit in {"rad", "radian", "radians", "rad/sec"}:
            return np.deg2rad(deg_accelerations)
        raise ValueError(f"unit must be one of `px`, `deg`, or `rad`, not `{unit}`")


class CorrectedFixationEvent(_CorrectedVelocityMixin, FixationEvent):
    """ FixationEvent with C-1 fixed. Diagnostic-only - see module docstring. """


class CorrectedSaccadeEvent(_CorrectedVelocityMixin, SaccadeEvent):
    """ SaccadeEvent with C-1 fixed. Diagnostic-only - see module docstring. """


class CorrectedPSOEvent(_CorrectedVelocityMixin, PSOEvent):
    """ PSOEvent with C-1 fixed. Diagnostic-only - see module docstring. """


class CorrectedSmoothPursuitEvent(_CorrectedVelocityMixin, SmoothPursuitEvent):
    """ SmoothPursuitEvent with C-1 fixed. Diagnostic-only - see module docstring. """


class CorrectedBlinkEvent(_CorrectedVelocityMixin, BlinkEvent):
    """ BlinkEvent with C-1 fixed. Diagnostic-only - see module docstring. """


def make_corrected(
        label: EventLabelEnum,
        t: np.ndarray,
        x: np.ndarray = None,
        y: np.ndarray = None,
        pupil: np.ndarray = None,
        viewer_distance: Optional[float] = None,
        pixel_size: Optional[float] = None,
) -> Optional[BaseEvent]:
    """ Same dispatch as BaseEvent.make, but instantiates the Corrected*Event classes above - see module
    docstring for why this can't just be a subclass override. """
    if label == EventLabelEnum.UNDEFINED:
        return None
    if label == EventLabelEnum.FIXATION:
        return CorrectedFixationEvent(t, x, y, pupil, viewer_distance, pixel_size)
    if label == EventLabelEnum.SACCADE:
        return CorrectedSaccadeEvent(t, x, y, pupil, viewer_distance, pixel_size)
    if label == EventLabelEnum.PSO:
        return CorrectedPSOEvent(t, x, y, pupil, viewer_distance, pixel_size)
    if label == EventLabelEnum.SMOOTH_PURSUIT:
        return CorrectedSmoothPursuitEvent(t, x, y, pupil, viewer_distance, pixel_size)
    if label == EventLabelEnum.BLINK:
        return CorrectedBlinkEvent(t, x, y, pupil, viewer_distance, pixel_size)
    raise ValueError(f"Invalid event type: {label}")


def make_corrected_multiple(
        labels: np.ndarray,
        t: np.ndarray,
        x: np.ndarray = None,
        y: np.ndarray = None,
        pupil: np.ndarray = None,
        viewer_distance: Optional[float] = None,
        pixel_size: Optional[float] = None,
) -> List[BaseEvent]:
    """ Same dispatch as BaseEvent.make_multiple, but builds Corrected*Event instances via make_corrected. """
    labels, t = np.asarray(labels), np.asarray(t)
    x = np.asarray(x) if x is not None else None
    y = np.asarray(y) if y is not None else None
    pupil = np.asarray(pupil) if pupil is not None else None
    if len(labels) != len(t):
        raise ValueError("Length of `labels` and `t` must be the same")
    same_label_chunk_idxs = get_chunk_indices(labels)
    events = []
    for idx_group in same_label_chunk_idxs:
        event_label = EventLabelEnum(labels[idx_group[0]])
        if event_label == EventLabelEnum.UNDEFINED:
            continue
        new_event = make_corrected(
            label=event_label,
            t=t[idx_group],
            x=x[idx_group] if x is not None else None,
            y=y[idx_group] if y is not None else None,
            pupil=pupil[idx_group] if pupil is not None else None,
            viewer_distance=viewer_distance,
            pixel_size=pixel_size,
        )
        if new_event is not None:
            events.append(new_event)
    return events


def create_corrected_events(
        labels: Union[UnparsedEventLabelType, UnparsedEventLabelSequenceType],
        t: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        pupil: np.ndarray,
        viewer_distance: float,
        pixel_size: float,
) -> Union[BaseEvent, EventSequenceType]:
    """ Same dispatch as `peyes.create_events` (peyes/_base/create.py), but builds Corrected*Event instances -
    lets a real-data comparison script call this in place of `peyes.create_events` with no other change. """
    if isinstance(labels, UnparsedEventLabelType):
        return make_corrected(parse_label(labels), t, x, y, pupil, viewer_distance, pixel_size)
    return make_corrected_multiple(
        np.array([parse_label(l) for l in labels]), t, x, y, pupil, viewer_distance, pixel_size
    )
