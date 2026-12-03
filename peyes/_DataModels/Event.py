import warnings
from abc import ABC
from typing import final, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import peyes._utils.constants as cnst
import peyes._DataModels.config as cnfg
from peyes._utils.pixel_utils import calculate_accelerations, calculate_azimuth, calculate_velocities, pixels_to_visual_angle
from peyes._utils.vector_utils import get_chunk_indices
from peyes._DataModels.EventLabelEnum import EventLabelEnum


def _nan_reduce(reduce, values: np.ndarray) -> float:
    """ `reduce` (a NaN-ignoring numpy reduction) of `values`, or NaN without a RuntimeWarning if none is finite. """
    if np.all(np.isnan(values)):
        return np.nan
    return float(reduce(values))


class BaseEvent(ABC):

    _LABEL: EventLabelEnum
    _OUTLIER_REASONS_STR = "outlier_reasons"

    def __init__(
            self,
            t: np.ndarray,
            x: np.ndarray = None,
            y: np.ndarray = None,
            pupil: np.ndarray = None,
            viewer_distance: Optional[float] = None,
            pixel_size: Optional[float] = None,
    ):
        # Resolved here rather than bound as default values: `cnfg.VIEWER_DISTANCE` and
        # `cnfg.SCREEN_MONITOR[...]` in a signature are evaluated once at import, so
        # `set_viewer_distance` / `set_screen_monitor` would never reach them.
        if viewer_distance is None:
            viewer_distance = cnfg.VIEWER_DISTANCE
        if pixel_size is None:
            pixel_size = cnfg.SCREEN_MONITOR[cnst.PIXEL_SIZE_STR]
        t = np.asarray(t, dtype=float).reshape(-1)
        if len(t) == 0:
            raise ValueError("Event must contain at least one sample")
        _x = np.asarray(x, dtype=float).reshape(-1) if x is not None else np.full_like(t, np.nan, dtype=float)
        _y = np.asarray(y, dtype=float).reshape(-1) if y is not None else np.full_like(t, np.nan, dtype=float)
        _pupil = np.asarray(pupil, dtype=float).reshape(-1) if pupil is not None else np.full_like(t, np.nan, dtype=float)
        if not len(t) == len(_x) == len(_y) == len(_pupil):
            raise ValueError("t, x, y, and pupil must have the same length")
        if not (np.isnan(viewer_distance) or (np.isfinite(viewer_distance) and viewer_distance > 0)):
            raise ValueError("viewer_distance must be a positive finite number")
        if not (np.isnan(pixel_size) or (np.isfinite(pixel_size) and pixel_size > 0)):
            raise ValueError("pixel_size must be a positive finite number")
        samples = np.vstack([t, _x, _y, _pupil]).T
        samples = samples[samples[:, 0].argsort()]  # sort by time
        self._t = samples[:, 0]
        self._x = samples[:, 1]
        self._y = samples[:, 2]
        self._pupil = samples[:, 3]
        self._viewer_distance = viewer_distance
        self._pixel_size = pixel_size

    @staticmethod
    @final
    def make(
            label: EventLabelEnum,
            t: np.ndarray,
            x: np.ndarray = None,
            y: np.ndarray = None,
            pupil: np.ndarray = None,
            viewer_distance: Optional[float] = None,
            pixel_size: Optional[float] = None,
    ) -> Optional["BaseEvent"]:
        """
        Creates a single Event from the given data.
        `viewer_distance` and `pixel_size` default to the current values in `peyes.set_viewer_distance` /
        `peyes.set_screen_monitor`, resolved when the event is constructed rather than at import.
        """
        if label == EventLabelEnum.UNDEFINED:
            return None
        if label == EventLabelEnum.FIXATION:
            return FixationEvent(t, x, y, pupil, viewer_distance, pixel_size)
        if label == EventLabelEnum.SACCADE:
            return SaccadeEvent(t, x, y, pupil, viewer_distance, pixel_size)
        if label == EventLabelEnum.PSO:
            return PSOEvent(t, x, y, pupil, viewer_distance, pixel_size)
        if label == EventLabelEnum.SMOOTH_PURSUIT:
            return SmoothPursuitEvent(t, x, y, pupil, viewer_distance, pixel_size)
        if label == EventLabelEnum.BLINK:
            return BlinkEvent(t, x, y, pupil, viewer_distance, pixel_size)
        raise ValueError(f"Invalid event type: {label}")

    @staticmethod
    @final
    def make_multiple(
            labels: np.ndarray,
            t: np.ndarray,
            x: np.ndarray = None,
            y: np.ndarray = None,
            pupil: np.ndarray = None,
            viewer_distance: Optional[float] = None,
            pixel_size: Optional[float] = None,
    ) -> list["BaseEvent"]:
        labels, t = np.asarray(labels).reshape(-1), np.asarray(t, dtype=float).reshape(-1)
        x = np.asarray(x, dtype=float).reshape(-1) if x is not None else None
        y = np.asarray(y, dtype=float).reshape(-1) if y is not None else None
        pupil = np.asarray(pupil, dtype=float).reshape(-1) if pupil is not None else None
        if len(labels) != len(t):
            raise ValueError("Length of `labels` and `t` must be the same")
        if len(labels) == 0:
            return []
        same_label_chunk_idxs = get_chunk_indices(labels)
        events = []
        for idx_group in same_label_chunk_idxs:
            event_label = EventLabelEnum(labels[idx_group[0]])
            if event_label == EventLabelEnum.UNDEFINED:
                # ignore undefined samples
                continue
            new_event = BaseEvent.make(
                label=event_label,
                t=t[idx_group],
                x=x[idx_group] if x is not None else None,
                y=y[idx_group] if y is not None else None,
                pupil=pupil[idx_group] if pupil is not None else None,
                viewer_distance=viewer_distance,
                pixel_size=pixel_size
            )
            if new_event is not None:
                events.append(new_event)
        return events

    @final
    def velocities(self, unit: str = 'px') -> np.ndarray:
        """
        Calculates the velocity (distance per second) of each sample within the event.
        Pixel velocities are converted to visual angle by multiplying with the linear per-pixel angle constant.
        :param unit: determines the nominator units
        :return: np.ndarray of velocities (units are one of px/s, deg/s, rad/s)
        """
        px_velocities = calculate_velocities(self._x, self._y, self._t)
        unit = unit.lower().strip()
        if unit in {"px", "pixel", "pixels", "px/s", "px/sec"}:
            return px_velocities
        deg_velocities = px_velocities * self._deg_per_pixel()
        if unit in {"deg", "degree", "degrees", "deg/s", "deg/sec"}:
            return deg_velocities
        if unit in {"rad", "radian", "radians", "rad/s", "rad/sec"}:
            return np.deg2rad(deg_velocities)
        raise ValueError(f"unit must be one of `px`, `deg`, or `rad`, not `{unit}`")

    def _deg_per_pixel(self) -> float:
        """ Linear visual angle (degrees) subtended by a single pixel """
        return pixels_to_visual_angle(1, self._viewer_distance, self._pixel_size, False)

    @final
    def accelerations(self, unit: str = 'px') -> np.ndarray:
        """
        Calculates the acceleration (change in velocity per second) of each sample within the event.
        Pixel accelerations are converted to visual angle by multiplying with the linear per-pixel angle constant.
        :param unit: determines the nominator units
        :return: np.ndarray of accelerations (units are one of px/s^2, deg/s^2, rad/s^2)
        """
        px_accelerations = calculate_accelerations(self._x, self._y, self._t)
        unit = unit.lower().strip()
        if unit in {"px", "pixel", "pixels", "px/s", "px/sec", "px/s^2", "px/sec^2"}:
            return px_accelerations
        deg_accelerations = px_accelerations * self._deg_per_pixel()
        if unit in {"deg", "degree", "degrees", "deg/s", "deg/sec", "deg/s^2", "deg/sec^2"}:
            return deg_accelerations
        if unit in {"rad", "radian", "radians", "rad/s", "rad/sec", "rad/s^2", "rad/sec^2"}:
            return np.deg2rad(deg_accelerations)
        raise ValueError(f"unit must be one of `px`, `deg`, or `rad`, not `{unit}`")

    @final
    @property
    def peak_acceleration(self) -> float:
        """  Returns the maximum (absolute) acceleration during the event (visual degree / second^2)  """
        return _nan_reduce(np.nanmax, self.accelerations(unit='deg'))

    def get_outlier_reasons(self) -> List[str]:
        reasons = []
        if self.duration < cnfg.EVENT_MAPPING[self._LABEL][cnst.MIN_DURATION_STR]:
            reasons.append(cnst.MIN_DURATION_STR)
        if self.duration > cnfg.EVENT_MAPPING[self._LABEL][cnst.MAX_DURATION_STR]:
            reasons.append(cnst.MAX_DURATION_STR)
        if np.any(self._x < 0) or np.any(self._y < 0):
            reasons.append("negative_pixel")
        if (
                np.any(self._x > cnfg.SCREEN_MONITOR[cnst.RESOLUTION_STR][0]) or
                np.any(self._y > cnfg.SCREEN_MONITOR[cnst.RESOLUTION_STR][1])
        ):
            reasons.append("pixel_outside_screen")
        reasons.extend(self._out_of_range_reasons(self.peak_velocity, cnst.MIN_VELOCITY_STR, cnst.MAX_VELOCITY_STR))
        reasons.extend(self._out_of_range_reasons(
            self.peak_acceleration, cnst.MIN_ACCELERATION_STR, cnst.MAX_ACCELERATION_STR
        ))
        # TODO: check dispersion
        return reasons

    def _out_of_range_reasons(self, value: float, min_key: str, max_key: str) -> List[str]:
        """
        Checks `value` against this event's configured min/max thresholds (`cnfg.EVENT_MAPPING[self._LABEL]`) for
        `min_key`/`max_key`. A threshold that's missing, None, or NaN is a no-op (that check is disabled).
        """
        reasons = []
        label_config = cnfg.EVENT_MAPPING[self._LABEL]
        min_threshold = label_config.get(min_key)
        if min_threshold is not None and not np.isnan(min_threshold) and value < min_threshold:
            reasons.append(min_key)
        max_threshold = label_config.get(max_key)
        if max_threshold is not None and not np.isnan(max_threshold) and value > max_threshold:
            reasons.append(max_key)
        return reasons

    @staticmethod
    @final
    def summary_columns() -> List[str]:
        """
        Column names produced by `summary()`, in order. Exposed so that callers -- and `summarize_events` for
        an empty input -- can build a correctly-shaped frame without constructing an Event.
        """
        return [
            f"{cnst.EVENT_STR}_{cnst.TYPE_STR}", cnst.LABEL_STR,
            cnst.START_TIME_STR, cnst.END_TIME_STR, cnst.DURATION_STR,
            cnst.DISTANCE_STR, cnst.AMPLITUDE_STR, cnst.AZIMUTH_STR,
            cnst.PEAK_VELOCITY_STR, cnst.MEDIAN_VELOCITY_STR, cnst.MIN_VELOCITY_STR,
            cnst.CUMULATIVE_DISTANCE_STR, cnst.CUMULATIVE_AMPLITUDE_STR,
            cnst.START_X_STR, cnst.START_Y_STR, cnst.END_X_STR, cnst.END_Y_STR,
            cnst.CENTER_PIXEL_STR, cnst.PIXEL_STD_STR,
            cnst.DISPERSION_STR, cnst.ELLIPSE_AREA_STR,
            cnst.IS_OUTLIER_STR, BaseEvent._OUTLIER_REASONS_STR,
        ]

    def summary(self) -> pd.Series:
        """
        One-row summary of the event's features.

        Note `is_outlier` and `outlier_reasons` are derived at call time from the mutable module-level
        configuration (`peyes.set_event_configurations`), not fixed when the event was constructed, so the
        same Event can summarise differently before and after a config change.
        """
        with warnings.catch_warnings():
            # ignore warnings about NaN values in the event summary
            warnings.simplefilter("ignore", category=RuntimeWarning)
            d = {
                f"{cnst.EVENT_STR}_{cnst.TYPE_STR}": self.label.name,
                cnst.LABEL_STR: self.label.value,
                cnst.START_TIME_STR: self.start_time,
                cnst.END_TIME_STR: self.end_time,
                cnst.DURATION_STR: self.duration,
                cnst.DISTANCE_STR: self.distance,
                cnst.AMPLITUDE_STR: self.amplitude,
                cnst.AZIMUTH_STR: self.azimuth,
                cnst.PEAK_VELOCITY_STR: self.peak_velocity,
                cnst.MEDIAN_VELOCITY_STR: self.median_velocity,
                cnst.MIN_VELOCITY_STR: self.min_velocity,
                cnst.CUMULATIVE_DISTANCE_STR: self.cumulative_distance,
                cnst.CUMULATIVE_AMPLITUDE_STR: self.cumulative_amplitude,
                cnst.START_X_STR: self.start_pixel[0],
                cnst.START_Y_STR: self.start_pixel[1],
                cnst.END_X_STR: self.end_pixel[0],
                cnst.END_Y_STR: self.end_pixel[1],
                cnst.CENTER_PIXEL_STR: self.center_pixel,
                cnst.PIXEL_STD_STR: self.pixel_std,
                cnst.DISPERSION_STR: self.dispersion,
                cnst.ELLIPSE_AREA_STR: self.ellipse_area,
                cnst.IS_OUTLIER_STR: self.is_outlier,
                self._OUTLIER_REASONS_STR: self.get_outlier_reasons()
            }
            return pd.Series(d)

    @final
    def time_overlap(self, other: "BaseEvent", normalize: bool = True) -> float:
        """
        Calculates the time overlap between this event and another event.
        With `normalize=True` (default) it is the overlap as a fraction of THIS event's duration (unitless, 0 to 1),
        so it is not symmetric; with `normalize=False` it is the overlap in milliseconds.
        """
        if self.duration == 0 and other.duration == 0:
            if normalize:
                return 1.0 if self.start_time == other.start_time else 0.0
            return 0.0
        if self.duration == 0 or other.duration == 0:
            return 0.0
        start_time = max(self.start_time, other.start_time)
        end_time = min(self.end_time, other.end_time)
        total_overlap = max([0, end_time - start_time])
        if normalize:
            return total_overlap / self.duration
        return total_overlap

    @final
    def time_iou(self, other: "BaseEvent") -> float:
        """
        Calculates the intersection-over-union (IoU) between times of this event and another event (unitless).
        See Startsev & Zemblys (2023) for more information.
        """
        if self.duration == 0 and other.duration == 0:
            return 1.0 if self.start_time == other.start_time else 0.0
        min_start, max_start = min(self.start_time, other.start_time), max(self.start_time, other.start_time)
        min_end, max_end = min(self.end_time, other.end_time), max(self.end_time, other.end_time)
        min_duration = max([0, min_end - max_start])
        max_duration = max([0, max_end - min_start])
        if max_duration == 0:
            return np.nan
        return min_duration / max_duration

    @final
    def time_l2(self, other: "BaseEvent") -> float:
        """
        Calculates the l2-norm between the onset- and offset-differences of this event and another event.
        See Kothari et al. (2020) for more details.
        """
        start_diff = self.start_time - other.start_time
        end_diff = self.end_time - other.end_time
        l2 = np.linalg.norm([start_diff, end_diff])
        return float(l2)

    @final
    def center_distance(self, other: "BaseEvent") -> float:
        """  Calculates the Euclidean distance between the center pixel of this event and another event (px units).  """
        x1, y1 = self.center_pixel
        x2, y2 = other.center_pixel
        return float(np.linalg.norm([x1 - x2, y1 - y2]))

    @final
    @property
    def label(self) -> EventLabelEnum:
        return self.__class__._LABEL

    @final
    @property
    def num_samples(self) -> int:
        return len(self._t)

    @final
    @property
    def is_outlier(self) -> bool:
        return len(self.get_outlier_reasons()) > 0

    @final
    @property
    def start_time(self) -> float:
        return float(self._t[0])

    @final
    @property
    def start_pixel(self) -> Tuple[float, float]:
        return float(self._x[0]), float(self._y[0])

    @final
    @property
    def end_time(self) -> float:
        return float(self._t[-1])

    @final
    @property
    def end_pixel(self) -> Tuple[float, float]:
        return float(self._x[-1]), float(self._y[-1])

    @final
    @property
    def duration(self) -> float:
        """
        Duration of the event in milliseconds, measured as `end_time - start_time`.

        Note this is the span *between* the first and last samples, not the time they occupy: an event of
        `n` samples recorded at interval `dt` has a duration of `(n - 1) * dt`, and a single-sample event has
        a duration of 0. Code converting between durations and sample counts must add one accordingly
        (see `peyes.events_to_labels` and `peyes.create_boolean_channel`).
        """
        return float(self.end_time - self.start_time)

    @final
    @property
    def distance(self) -> float:
        """  Euclidean distance between the start and end pixels of the event (pixel units)  """
        start_x, start_y = self.start_pixel
        end_x, end_y = self.end_pixel
        return float(np.linalg.norm([end_x - start_x, end_y - start_y]))

    @final
    @property
    def amplitude(self) -> float:
        """  Euclidean distance between the start and end pixels of the event (visual degree units)  """
        return pixels_to_visual_angle(self.distance, self._viewer_distance, self._pixel_size)

    @final
    @property
    def azimuth(self) -> float:
        """  Angle between the start and end pixels of the event (degrees)"""
        return calculate_azimuth(self.start_pixel, self.end_pixel, use_radians=False)

    @final
    @property
    def cumulative_distance(self) -> float:
        """  Cumulative distance traveled during the event (pixel units)  """
        return np.sum(np.linalg.norm(np.diff(np.column_stack((self._x, self._y)), axis=0), axis=1))

    @final
    @property
    def cumulative_amplitude(self) -> float:
        """  Cumulative distance traveled during the event (visual degree units)  """
        return pixels_to_visual_angle(self.cumulative_distance, self._viewer_distance, self._pixel_size)

    @final
    @property
    def center_pixel(self) -> Tuple[float, float]:
        """  Returns the mean coordinates of the event on the X,Y axes  """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            x_mean = float(np.nanmean(self._x))
            y_mean = float(np.nanmean(self._y))
            return x_mean, y_mean

    @final
    @property
    def pixel_std(self) -> Tuple[float, float]:
        """  Returns the standard deviation of the event (in pixel units)  """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            x_std = float(np.nanstd(self._x))
            y_std = float(np.nanstd(self._y))
            return x_std, y_std

    @final
    def _extremum_pixel(self, values: np.ndarray, take_max: bool) -> Tuple[float, float]:
        """
        Returns the (x, y) pixel at the minimum or maximum of `values`, ignoring NaNs.
        Returns (nan, nan) if every sample is NaN.
        """
        if np.all(np.isnan(values)):
            return float("nan"), float("nan")
        idx = int(np.nanargmax(values)) if take_max else int(np.nanargmin(values))
        return float(self._x[idx]), float(self._y[idx])

    @final
    @property
    def top_pixel(self) -> Tuple[float, float]:
        """  Returns the top pixel of the event (assuming the screen's top-left corner is (0,0))  """
        return self._extremum_pixel(self._y, take_max=False)

    @final
    @property
    def bottom_pixel(self) -> Tuple[float, float]:
        """  Returns the bottom pixel of the event (assuming the screen's top-left corner is (0,0))  """
        return self._extremum_pixel(self._y, take_max=True)

    @final
    @property
    def left_pixel(self) -> Tuple[float, float]:
        """  Returns the leftmost pixel of the event (assuming the screen's top-left corner is (0,0))  """
        return self._extremum_pixel(self._x, take_max=False)

    @final
    @property
    def right_pixel(self) -> Tuple[float, float]:
        """  Returns the rightmost pixel of the event (assuming the screen's top-left corner is (0,0))  """
        return self._extremum_pixel(self._x, take_max=True)

    @final
    @property
    def x_dispersion(self) -> float:
        """  Returns the horizontal dispersion of the event (visual degree units)  """
        if np.isnan(self._x).all():
            return np.nan
        return pixels_to_visual_angle(np.nanmax(self._x) - np.nanmin(self._x), self._viewer_distance, self._pixel_size)

    @final
    @property
    def y_dispersion(self) -> float:
        """  Returns the vertical dispersion of the event (visual degree units)  """
        if np.isnan(self._y).all():
            return np.nan
        return pixels_to_visual_angle(np.nanmax(self._y) - np.nanmin(self._y), self._viewer_distance, self._pixel_size)

    @final
    @property
    def dispersion(self) -> float:
        """  Returns the dispersion of the event - sum of horizontal and vertical dispersion (visual degree units)  """
        return self.x_dispersion + self.y_dispersion

    @final
    @property
    def ellipse_area(self) -> float:
        """  Returns the area of the ellipse that encloses the event (visual degree units)  """
        x_radius = self.x_dispersion / 2
        y_radius = self.y_dispersion / 2
        return np.pi * x_radius * y_radius

    @final
    @property
    def peak_velocity(self) -> float:
        """  Returns the maximum velocity during the event (visual degree / second)  """
        return _nan_reduce(np.nanmax, self.velocities(unit='deg'))

    @final
    @property
    def median_velocity(self) -> float:
        """  Returns the median velocity during the event (visual degree / second)  """
        return _nan_reduce(np.nanmedian, self.velocities(unit='deg'))

    @final
    @property
    def min_velocity(self) -> float:
        """  Returns the minimum velocity during the event (visual degree / second)  """
        return _nan_reduce(np.nanmin, self.velocities(unit='deg'))

    @staticmethod
    def _canonical_bytes(arr: np.ndarray) -> bytes:
        canon = np.where(arr == 0, 0.0, np.where(np.isnan(arr), np.nan, arr))
        return canon.astype(np.float64, copy=False).tobytes()

    def __hash__(self) -> int:
        vd = None if np.isnan(self._viewer_distance) else float(self._viewer_distance)
        ps = None if np.isnan(self._pixel_size) else float(self._pixel_size)
        return hash((
            self.label,
            self._canonical_bytes(self._t),
            self._canonical_bytes(self._x),
            self._canonical_bytes(self._y),
            self._canonical_bytes(self._pupil),
            vd,
            ps,
        ))

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        if not self.label == other.label:
            return False
        if not np.array_equal(self._t, other._t, equal_nan=True):
            return False
        if not np.array_equal(self._x, other._x, equal_nan=True):
            return False
        if not np.array_equal(self._y, other._y, equal_nan=True):
            return False
        if not np.array_equal(self._pupil, other._pupil, equal_nan=True):
            return False
        if not np.array_equal(self._viewer_distance, other._viewer_distance, equal_nan=True):
            return False
        if not np.array_equal(self._pixel_size, other._pixel_size, equal_nan=True):
            return False
        return True

    def __str__(self) -> str:
        return f"{self.label.name}({self.duration}ms)"

    def __repr__(self) -> str:
        return self.__str__()

    def __len__(self) -> int:
        return self.num_samples


class FixationEvent(BaseEvent):
    _LABEL = EventLabelEnum.FIXATION


class SaccadeEvent(BaseEvent):
    _LABEL = EventLabelEnum.SACCADE


class PSOEvent(BaseEvent):
    _LABEL = EventLabelEnum.PSO


class SmoothPursuitEvent(BaseEvent):
    _LABEL = EventLabelEnum.SMOOTH_PURSUIT


class BlinkEvent(BaseEvent):
    _LABEL = EventLabelEnum.BLINK


EventSequenceType = Sequence[BaseEvent]
