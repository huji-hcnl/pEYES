import copy
import time
import warnings
from abc import ABC, abstractmethod
from typing import final, Dict, List, Tuple, Optional
import logging

import numpy as np
import remodnav
from overrides import override
from scipy.ndimage import binary_dilation
from scipy.signal import savgol_filter

import peyes._utils.constants as cnst
import peyes._DataModels.config as cnfg
from peyes._utils.errors import UnsupportedSamplingRateError, raise_if_edge_nan
from peyes._utils.vector_utils import get_chunk_indices, is_one_dimensional, merge_chunks, reset_short_chunks
from peyes._utils.pixel_utils import (
    calculate_velocities, line_dispersion, pixels_to_visual_angle, visual_angle_to_pixels
)
from peyes._utils.event_utils import calculate_sampling_rate, parse_label
from peyes._DataModels.EventLabelEnum import EventLabelEnum, EventLabelSequenceType


class BaseDetector(ABC):
    """
    Base class for gaze event detectors, objects that indicate the type of gaze event (fixation, saccade, blink) at each
    sample in the gaze data. All inherited classes must implement the `_detect_impl` method, which is the core of the
    gaze event detection process.

    Detection process:
    1. Detect blinks, including padding them if necessary
    2. Set x and y to nan where blinks are detected
    3. Detect gaze events (using the class-specific logic, implemented in `_detect_impl` method)
    4. Ignore chunks of gaze-events that are shorter than `min_event_duration`
    5. Merge chunks of the same type that are separated by less than `min_event_duration`

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    """
    _ARTICLES: List[str]

    _MINIMUM_SAMPLES_IN_EVENT = 2   # minimum number of samples in an event

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
    ):
        self._missing_value = missing_value
        self._min_event_duration = min_event_duration
        if self._min_event_duration <= 0:
            raise ValueError("Minimum event duration must be positive")
        self._pad_blinks_ms = pad_blinks_ms
        if self._pad_blinks_ms < 0:
            raise ValueError("Time to pad blinks must be non-negative")
        self._metadata = {}     # additional metadata
        self._sr = np.nan       # sampling rate calculated in the detect method
        self._name = name if name else self.__class__.__name__

    @classmethod
    @abstractmethod
    def get_default_params(cls) -> Dict[str, float]:
        raise NotImplementedError

    @final
    def detect(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            viewer_distance_cm: Optional[float] = None,
            pixel_size_cm: Optional[float] = None,
    ) -> Tuple[EventLabelSequenceType, dict]:
        start_time = time.time()
        if viewer_distance_cm is None:
            viewer_distance_cm = cnfg.VIEWER_DISTANCE
        if pixel_size_cm is None:
            pixel_size_cm = cnfg.SCREEN_MONITOR[cnst.PIXEL_SIZE_STR]
        if not np.isfinite(viewer_distance_cm) or viewer_distance_cm <= 0:
            raise ValueError("Viewer distance must be a positive finite number")
        if not np.isfinite(pixel_size_cm) or pixel_size_cm <= 0:
            raise ValueError("Pixel size must be a positive finite number")
        t, x, y = self._reshape_vectors(t, x, y)
        if np.any(np.diff(t) <= 0):
            warnings.warn(
                "`t` is not strictly monotonically increasing; sampling-rate-derived values may be off", stacklevel=2
            )
        self._metadata = {}
        self._sr = calculate_sampling_rate(t)
        self._check_sampling_rate()
        labels = np.full_like(t, EventLabelEnum.UNDEFINED, dtype=np.int8)
        is_blink = self._detect_blinks(x, y)
        labels[is_blink] = EventLabelEnum.BLINK
        x_copy, y_copy = x.copy(), y.copy()
        raw_missing = np.isnan(x_copy) | np.isnan(y_copy)
        if not np.isnan(self._missing_value):
            raw_missing = raw_missing | (x_copy == self._missing_value) | (y_copy == self._missing_value)
        x_copy[is_blink | raw_missing] = np.nan
        y_copy[is_blink | raw_missing] = np.nan
        labels = self._detect_impl(t, x_copy, y_copy, labels, viewer_distance_cm, pixel_size_cm)
        labels = reset_short_chunks(labels, self.min_event_samples, EventLabelEnum.UNDEFINED)
        labels = merge_chunks(
            labels, max(0, self.min_event_samples - 1), exclude_values={EventLabelEnum.UNDEFINED}
        )
        labels = [parse_label(l) for l in labels]
        self._metadata.update({
            cnst.SAMPLING_RATE_STR: self.sr,
            cnst.PIXEL_SIZE_STR: pixel_size_cm,
            cnst.VIEWER_DISTANCE_STR: viewer_distance_cm,
            cnst.RUNTIME_STR: time.time() - start_time,
        })
        return labels, copy.deepcopy(self._metadata)

    @abstractmethod
    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        raise NotImplementedError

    @final
    @property
    def name(self) -> str:
        return self._name

    @final
    @name.setter
    def name(self, value: str):
        if not value:
            raise ValueError("Name must be a non-empty string")
        self._name = value

    @final
    @property
    def algorithm_name(self) -> str:
        return self.__class__.__name__.removesuffix("Detector").lower()

    @final
    @property
    def missing_value(self) -> float:
        return self._missing_value

    @final
    @property
    def sr(self) -> float:
        return self._sr

    @final
    @property
    def min_event_duration(self) -> float:
        return self._min_event_duration

    @final
    @property
    def min_event_samples(self) -> int:
        """
        Calculates the minimum number of samples in an event, based on the minimum event duration and the sampling rate.
        Returns the maximum between the calculated number of samples 2 (minimum number of samples in an event).
        """
        num_samples = self._calc_num_samples(self.min_event_duration, self.sr)
        return np.nanmax([num_samples, self._MINIMUM_SAMPLES_IN_EVENT])

    @final
    @property
    def pad_blinks_ms(self) -> float:
        return self._pad_blinks_ms

    @final
    @property
    def pad_blinks_samples(self) -> int:
        return self._calc_num_samples(self.pad_blinks_ms, self.sr)

    @classmethod
    @final
    def articles(cls) -> List[str]:
        """ List of articles to cite when using this detector """
        if not cls._ARTICLES:
            raise AttributeError(f"Class {cls.__name__} must implement class attribute `_{cnst.ARTICLES_STR}`")
        return list(cls._ARTICLES)

    @classmethod
    @final
    def documentation(cls) -> str:
        """ Returns the documentation of the class """
        algorithm_name = f"Algorithm:\t{cls.__name__.removesuffix('Detector')}"
        articles = "Articles:\n" + "\n".join([f"- {a}" for a in cls.articles()])
        docstring = cls.__doc__ if cls.__doc__ else ""
        return f"{algorithm_name}\n{articles}\n{docstring}"

    def _detect_blinks(
            self,
            x: np.ndarray,
            y: np.ndarray,
    ) -> np.ndarray:
        """
        Detects blink candidates in the given data:
        1. Identifies samples where x or y are missing as blinks
        2. Ignores chunks of blinks that are shorter than the minimum event duration
        3. Merges consecutive blink chunks separated by less than the minimum event duration
        4. Pads the blink candidates by the amount in `self._dilate_nans_by`

        :param x: x-coordinates
        :param y: y-coordinates
        :return: boolean array indicating blink candidates
        """
        is_blink = np.isnan(x) | np.isnan(y)
        if not np.isnan(self.missing_value):
            is_blink = is_blink | (x == self.missing_value) | (y == self.missing_value)
        is_blink = reset_short_chunks(is_blink, self.min_event_samples, False)
        is_blink = merge_chunks(is_blink, max(0, self.min_event_samples - 1), exclude_values={False})
        pad_samples = self.pad_blinks_samples
        if pad_samples == 0:
            return is_blink
        return binary_dilation(is_blink, structure=np.ones(2 * pad_samples + 1, dtype=bool))

    def _reshape_vectors(
            self, t: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(t, dtype=float)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if not is_one_dimensional(t):
            raise ValueError("`t` must be one-dimensional")
        if not is_one_dimensional(x):
            raise ValueError("`x` must be one-dimensional")
        if not is_one_dimensional(y):
            raise ValueError("`y` must be one-dimensional")
        t = t.reshape(-1)
        x = x.reshape(-1)
        y = y.reshape(-1)
        if len(t) != len(x) or len(t) != len(y) or len(x) != len(y):
            raise ValueError("t, x and y must have the same length")
        return t, x, y

    def _check_sampling_rate(self) -> None:
        """
        Called by `detect()` once the sampling rate is known. Subclasses override it to raise
        `peyes.UnsupportedSamplingRateError` if they cannot run at `self.sr`; the default accepts every rate.
        """
        return None

    @staticmethod
    def _calc_num_samples(duration: float, sr: float) -> int:
        """
        :param duration: in ms
        :param sr: in Hz
        :return: int; number of samples
        """
        return round(duration * sr / cnst.MILLISECONDS_PER_SECOND)

    @staticmethod
    def _blink_bounds(is_blink: Optional[np.ndarray], idx: int, n: int) -> Tuple[int, int]:
        """
        The search range around `idx` that no blink interrupts: the 1st sample after the nearest blink before `idx`
        (0 if none) and the 1st sample of the nearest blink at or after `idx` (n if none). NaN samples that are not
        blinks do not bound the range.
        """
        if is_blink is None:
            return 0, n
        blinks = np.flatnonzero(is_blink)
        before, after = blinks[blinks < idx], blinks[blinks >= idx]
        return (int(before[-1]) + 1 if len(before) else 0), (int(after[0]) if len(after) else n)

    def __str__(self):
        return self.name

    def __repr__(self):
        return self.name


class IGlobalThresholdDetector(ABC):  # noqa: B024  # mixin: shares a helper, defines no abstract methods

    @staticmethod
    def _get_global_threshold(threshold_deg: float, unit: str, vd: float, ps: float) -> float:
        unit = unit.lower().strip()
        if unit == "deg":
            return threshold_deg
        if unit == "rad":
            return np.deg2rad(threshold_deg)
        if unit == "px":
            return visual_angle_to_pixels(threshold_deg, vd, ps, use_radians=False)
        raise ValueError(f"Invalid unit: {unit}")

    @staticmethod
    def _velocity_threshold_to_px(threshold_deg: float, vd: float, ps: float) -> float:
        """ Converts an angular-velocity threshold (deg/s) to px/s using the linear per-pixel angle constant """
        return threshold_deg / pixels_to_visual_angle(1, vd, ps, False)


class IVTDetector(BaseDetector, IGlobalThresholdDetector):
    """
    Implements the I-VT (velocity threshold) gaze event detection algorithm, as described in:
        Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols.
        In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78).

    General algorithm:
    1. Calculate the angular velocity of the gaze data
    2. Identify saccade candidates as samples with angular velocity greater than the threshold
    3. Assume undefined (non-blink) samples are fixations

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    :param saccade_velocity_threshold: the threshold for angular velocity, in degrees per second. Default is 45 degrees
        per-second, as suggested in the paper "One algorithm to rule them all? An evaluation and discussion of ten eye
        movement event-detection algorithms" (2017), Andersson et al.
    """

    _ARTICLES = [
        "Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols. " +
        "In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78)",
    ]

    _DEFAULT_SACCADE_VELOCITY_THRESHOLD = 45  # deg/s
    _SACCADE_VELOCITY_THRESHOLD_STR = "saccade_velocity_threshold"

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
            saccade_velocity_threshold: float = _DEFAULT_SACCADE_VELOCITY_THRESHOLD,
    ):
        super().__init__(missing_value, min_event_duration, pad_blinks_ms, name)
        if saccade_velocity_threshold <= 0:
            raise ValueError("Saccade velocity threshold must be positive")
        self._saccade_velocity_threshold = saccade_velocity_threshold

    @classmethod
    def get_default_params(cls) -> Dict[str, float]:
        return {
            cls._SACCADE_VELOCITY_THRESHOLD_STR: cls._DEFAULT_SACCADE_VELOCITY_THRESHOLD,
        }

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
        px_threshold = self._velocity_threshold_to_px(
            self.saccade_velocity_threshold_deg, viewer_distance_cm, pixel_size_cm
        )
        labels[(labels != EventLabelEnum.BLINK) & (px_velocities > px_threshold)] = EventLabelEnum.SACCADE
        labels[(labels != EventLabelEnum.BLINK) & (px_velocities <= px_threshold)] = EventLabelEnum.FIXATION
        self._metadata.update({
            f"{self._SACCADE_VELOCITY_THRESHOLD_STR}_deg": self.saccade_velocity_threshold_deg,
            f"{self._SACCADE_VELOCITY_THRESHOLD_STR}_px": px_threshold,
        })
        return labels

    @property
    def saccade_velocity_threshold_deg(self) -> float:
        return self._saccade_velocity_threshold


class IVVTDetector(IVTDetector):
    """
    Implements the I-VVT (dual velocity threshold) gaze event detection algorithm, which builds on the I-VT algorithm
    by adding a second velocity threshold for smooth pursuit detection.
    The I-VT algorithm is described in:
        Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols.
        In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78).
    The I-VVT algorithm is described in:
        Komogortsev, O. V., & Karpov, A. (2013). Automated classification and scoring of smooth pursuit eye movements in
        the presence of fixations and saccades. Behavior research methods, 45, 203-215.

    General algorithm:
    1. Calculate the angular velocity of the gaze data
    2. Identify saccade candidates as samples with angular velocity greater than the saccade threshold
    3. Identify smooth pursuit candidates as samples with intermediate angular velocity - lower than the saccade
        threshold and greater than the smooth pursuit threshold.
    4. Assume undefined (non-blink) samples are fixations

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    :param saccade_velocity_threshold: the threshold for angular velocity, in degrees per second. Default is 45 degrees
        per-second, as suggested in the paper "One algorithm to rule them all? An evaluation and discussion of ten eye
        movement event-detection algorithms" (2017), Andersson et al.
    :param smooth_pursuit_velocity_threshold: the threshold for angular velocity, in degrees per second, that separates
        smooth pursuit from fixations. Default is 26 degrees per-second, as used in Komogortsev & Karpov (2013).
    """

    _ARTICLES = [
        "Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols. " +
        "In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78)",
        "Komogortsev, O. V., & Karpov, A. (2013). Automated classification and scoring of smooth pursuit eye " +
        "movements in the presence of fixations and saccades. Behavior research methods, 45, 203-215."
    ]

    _DEFAULT_SMOOTH_PURSUIT_VELOCITY_THRESHOLD = 26  # deg/s
    _SMOOTH_PURSUIT_VELOCITY_THRESHOLD_STR = "smooth_pursuit_velocity_threshold"

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
            saccade_velocity_threshold: float = IVTDetector._DEFAULT_SACCADE_VELOCITY_THRESHOLD,
            smooth_pursuit_velocity_threshold: float = _DEFAULT_SMOOTH_PURSUIT_VELOCITY_THRESHOLD,
    ):
        super().__init__(missing_value, min_event_duration, pad_blinks_ms, name, saccade_velocity_threshold)
        if not np.isfinite(smooth_pursuit_velocity_threshold) or smooth_pursuit_velocity_threshold <= 0:
            raise ValueError("Smooth pursuit velocity threshold must be a positive finite number")
        if smooth_pursuit_velocity_threshold >= saccade_velocity_threshold:
            raise ValueError("Smooth pursuit velocity threshold must be strictly below saccade velocity threshold")
        self._smooth_pursuit_velocity_threshold = smooth_pursuit_velocity_threshold

    @classmethod
    def get_default_params(cls) -> Dict[str, float]:
        return {
            cls._SACCADE_VELOCITY_THRESHOLD_STR: cls._DEFAULT_SACCADE_VELOCITY_THRESHOLD,
            cls._SMOOTH_PURSUIT_VELOCITY_THRESHOLD_STR: cls._DEFAULT_SMOOTH_PURSUIT_VELOCITY_THRESHOLD
        }

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        labels = super()._detect_impl(t, x, y, labels, viewer_distance_cm, pixel_size_cm)
        labels[labels == EventLabelEnum.FIXATION] = EventLabelEnum.UNDEFINED  # reset fixation labels
        px_velocities = calculate_velocities(x, y, t)
        px_threshold = self._velocity_threshold_to_px(
            self.smooth_pursuit_velocity_threshold_deg, viewer_distance_cm, pixel_size_cm
        )
        labels[(labels == EventLabelEnum.UNDEFINED) & (px_velocities > px_threshold)] = EventLabelEnum.SMOOTH_PURSUIT
        labels[(labels == EventLabelEnum.UNDEFINED) & (px_velocities <= px_threshold)] = EventLabelEnum.FIXATION
        self._metadata.update({
            f"{self._SMOOTH_PURSUIT_VELOCITY_THRESHOLD_STR}_deg": self.smooth_pursuit_velocity_threshold_deg,
            f"{self._SMOOTH_PURSUIT_VELOCITY_THRESHOLD_STR}_px": px_threshold,
        })
        return labels

    @property
    def smooth_pursuit_velocity_threshold_deg(self) -> float:
        return self._smooth_pursuit_velocity_threshold


class IDTDetector(BaseDetector, IGlobalThresholdDetector):
    """
    Implements the I-DT (dispersion threshold) gaze event detection algorithm, as described in:
        Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols.
        In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78).

    General algorithm:
    1. Initialize a window spanning the first `window_duration` milliseconds
    2. Calculate the dispersion of the gaze data in the window
    3. If the dispersion is below the threshold, label all samples in the window as fixation and expand the window by a
        single sample. Otherwise, label the current sample as saccade and start a new window in the next sample
    4. Repeat until the end of the gaze data

    A window holds `window_size` valid samples and crosses the non-blink NaN samples between them. A blink ends
    the window like a data edge, and each blink-free segment is processed as a separate trial.

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    :param dispersion_threshold: the threshold for dispersion, in degrees. Default is 0.5 DVA, as used in the original
        paper by Salvucci and Goldberg (2000). In the  Andersson et al. (2017), the suggested threshold is 2.7 DVA.
    :param window_duration: the duration of the window in milliseconds. Default is the minimal fixation duration from
        the configuration file. The original Salvucci and Goldberg (2000) paper suggests a window duration of 100 ms.
    """

    _ARTICLES = [
        "Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols. " +
        "In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78)",
    ]

    _DEFAULT_DISPERSION_THRESHOLD = 0.5  # DVA
    _DEFAULT_WINDOW_DURATION = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR]  # ms; original paper suggests 100 ms
    __DISPERSION_THRESHOLD_STR = "dispersion_threshold"
    __DEFAULT_WINDOW_DURATION_STR = "window_duration"

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
            dispersion_threshold: float = _DEFAULT_DISPERSION_THRESHOLD,
            window_duration: Optional[float] = None,
    ):
        super().__init__(missing_value, min_event_duration, pad_blinks_ms, name)
        if not np.isfinite(dispersion_threshold) or dispersion_threshold <= 0:
            raise ValueError("Dispersion threshold must be a positive finite number")
        self._dispersion_threshold = dispersion_threshold
        if window_duration is None:
            window_duration = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR]
        if not np.isfinite(window_duration) or window_duration <= 0:
            raise ValueError("Window duration must be a positive finite number")
        self._window_duration = window_duration

    @classmethod
    def get_default_params(cls) -> Dict[str, float]:
        return {
            cls.__DISPERSION_THRESHOLD_STR: cls._DEFAULT_DISPERSION_THRESHOLD,
            cls.__DEFAULT_WINDOW_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR],
        }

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
        is_blink = labels == EventLabelEnum.BLINK
        is_valid_xy = np.isfinite(x) & np.isfinite(y)
        ws = self._calculate_window_size_samples(t)
        min_gap = self.min_event_samples
        px_threshold = self._get_global_threshold(
            self.dispersion_threshold_deg, "px", viewer_distance_cm, pixel_size_cm
        )
        n = len(t)
        seg_start = 0
        while seg_start < n:
            if is_blink[seg_start]:
                seg_start += 1
                continue
            _, seg_end = self._blink_bounds(is_blink, seg_start, n)
            self._label_segment(x, y, is_valid_xy, labels, seg_start, seg_end, ws, min_gap, px_threshold)
            seg_start = seg_end
        labels[is_blink] = EventLabelEnum.BLINK
        self._metadata.update({
            f"{self.__DISPERSION_THRESHOLD_STR}_deg": self.dispersion_threshold_deg,
            f"{self.__DISPERSION_THRESHOLD_STR}_px": px_threshold,
        })
        return labels

    @staticmethod
    def _label_segment(
            x: np.ndarray,
            y: np.ndarray,
            is_valid_xy: np.ndarray,
            labels: np.ndarray,
            seg_start: int,
            seg_end: int,
            ws: int,
            min_gap: int,
            px_threshold: float,
    ) -> None:
        """
        Labels, in place, one blink-free segment `[seg_start, seg_end)` as if it were a whole trial. Windows hold `ws`
        valid samples and cross the NaN samples between them. A fixation spans its first to last valid sample.
        """
        valid = seg_start + np.flatnonzero(is_valid_xy[seg_start:seg_end])
        m = len(valid)
        prev_fix_start: Optional[int] = None
        prev_break: Optional[int] = None
        k = 0
        while k + ws <= m:
            start, last = int(valid[k]), int(valid[k + ws - 1])
            can_open = line_dispersion(x[start:last + 1], y[start:last + 1]) < px_threshold
            if can_open and prev_fix_start is not None and (start - prev_break) < min_gap:
                if line_dispersion(x[prev_fix_start:last + 1], y[prev_fix_start:last + 1]) >= px_threshold:
                    can_open = False
            if not can_open:
                labels[start] = EventLabelEnum.SACCADE
                k += 1
                continue
            end = k + ws
            while end < m and line_dispersion(x[start:valid[end] + 1], y[start:valid[end] + 1]) < px_threshold:
                end += 1
            labels[start:int(valid[end - 1]) + 1] = EventLabelEnum.FIXATION
            if end >= m:
                return
            prev_fix_start, prev_break = start, int(valid[end])
            k = end
        labels[valid[k:]] = EventLabelEnum.SACCADE

    @property
    def dispersion_threshold_deg(self) -> float:
        return self._dispersion_threshold

    @property
    def window_duration_ms(self) -> float:
        return self._window_duration

    def _calculate_window_size_samples(self, t: np.ndarray) -> int:
        ws = self._calc_num_samples(self.window_duration_ms, self.sr)
        if ws < 2:
            min_rate = 1000 * 1.5 / self.window_duration_ms
            raise UnsupportedSamplingRateError(
                f"{type(self).__name__} cannot run at {self.sr} Hz: window_duration_ms={self.window_duration_ms} gives "
                f"a {ws}-sample window, but at least 2 samples are needed. Use data sampled at or above "
                f"{min_rate:g} Hz or increase window_duration_ms."
            )
        if ws > len(t):
            raise UnsupportedSamplingRateError(
                f"{type(self).__name__} cannot run on {len(t)} samples at {self.sr} Hz: "
                f"window_duration_ms={self.window_duration_ms} requires at least {ws} samples."
            )
        return ws


class IDVTDetector(IDTDetector, IVTDetector):
    """
    Implements the I-DVT (dispersion and velocity thresholds) gaze event detection algorithm, which combines the
    velocity threshold and dispersion threshold algorithms, to detect fixations, saccades and smooth pursuits.
    The I-VT algorithm is described in:
        Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols.
        In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78).
    The I-DT algorithm is described in:
        Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols.
        In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78).
    The I-DVT algorithm is described in:
        Komogortsev, O. V., & Karpov, A. (2013). Automated classification and scoring of smooth pursuit eye movements
        in the presence of fixations and saccades. Behavior research methods, 45, 203-215.

    General algorithm:
    1. Identify fixations using the dispersion-threshold algorithm:
        1.A. Initialize a window spanning the first `window_duration` milliseconds
        1.B. Calculate the dispersion of the gaze data in the window
        1.C. If the dispersion is below the threshold, label all samples in the window as fixation and expand the window
            by a single sample. Otherwise, label the current sample as saccade and start a new window in the next sample
        1.D. Repeat until the end of the gaze data
    2. Identify saccades using the velocity-threshold algorithm:
        2.A. Calculate the angular velocity of the gaze data
        2.B. Identify saccade candidates as samples with angular velocity greater than the saccade threshold
    3. Samples with a finite velocity not above the saccade threshold that lie outside an I-DT fixation are
        classified as smooth pursuits.

    As in I-DT, a window holds `window_size` valid samples and crosses non-blink NaN samples, and a blink ends the
    window like a data edge.

    Note: this deliberately deviates from a definition of smooth pursuit as neither fixation nor saccade. Samples
    without a finite velocity (e.g., the first sample, or samples next to missing data) can be neither confirmed as slow
    nor as fast, so under that definition they would be labelled as smooth pursuit. Missing data must not become a real
    event label, so smooth pursuit is an explicit condition: a non-fixation sample whose velocity is known to be at or
    below the saccade threshold.

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    :param saccade_velocity_threshold: the threshold for angular velocity, in degrees per second. Default is 45 degrees
        per-second, as suggested in the paper "One algorithm to rule them all? An evaluation and discussion of ten eye
        movement event-detection algorithms" (2017), Andersson et al.
    :param dispersion_threshold: the threshold for dispersion, in degrees. Default is 0.5 DVA (inherited from
        IDTDetector); the original I-DVT paper by Komogortsev & Karpov (2013) suggests 2.0 DVA, and
        Andersson et al. (2017) suggest 2.7 DVA.
    :param window_duration: the duration of the window in milliseconds. Default is the minimal fixation duration from
        the configuration file. The original Komogortsev & Karpov (2013) paper suggest a threshold of 110-150 ms.
    """

    _ARTICLES = [
        "Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols. " +
        "In Proceedings of the Symposium on Eye Tracking Research & Applications (pp. 71-78)",
        "Komogortsev, O. V., & Karpov, A. (2013). Automated classification and scoring of smooth pursuit eye " +
        "movements in the presence of fixations and saccades. Behavior research methods, 45, 203-215."
    ]

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
            dispersion_threshold: float = IDTDetector._DEFAULT_DISPERSION_THRESHOLD,
            window_duration: Optional[float] = None,
            saccade_velocity_threshold: float = IVTDetector._DEFAULT_SACCADE_VELOCITY_THRESHOLD,
    ):
        # D-12: constructs directly via BaseDetector instead of relying on super() chaining through
        # IDTDetector/IVTDetector. The old chain (IDVTDetector -> IDTDetector -> IVTDetector -> BaseDetector)
        # meant IDTDetector.__init__'s own bare `super().__init__(...)` call resolved against *this* class's
        # MRO and landed on IVTDetector.__init__ with ITS defaults, silently discarding whatever
        # saccade_velocity_threshold was passed here until it got overwritten below - fragile, and needed
        # duplicated validation to paper over it. Setting every attribute directly removes that dependency.
        BaseDetector.__init__(self, missing_value, min_event_duration, pad_blinks_ms, name)
        if not np.isfinite(dispersion_threshold) or dispersion_threshold <= 0:
            raise ValueError("Dispersion threshold must be a positive finite number")
        self._dispersion_threshold = dispersion_threshold
        # D-13-style live resolution (was bound to IDTDetector._DEFAULT_WINDOW_DURATION, frozen at
        # class-definition time; now reads the same live config IDTDetector itself resolves to).
        if window_duration is None:
            window_duration = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR]
        if not np.isfinite(window_duration) or window_duration <= 0:
            raise ValueError("Window duration must be a positive finite number")
        self._window_duration = window_duration
        if saccade_velocity_threshold <= 0:
            raise ValueError("Saccade velocity threshold must be positive")
        self._saccade_velocity_threshold = saccade_velocity_threshold

    @classmethod
    def get_default_params(cls) -> Dict[str, float]:
        return {
            **IDTDetector.get_default_params(),
            **IVTDetector.get_default_params(),
        }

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
        ivt_labels = IVTDetector._detect_impl(
            self, t, x, y, labels, viewer_distance_cm, pixel_size_cm
        )
        is_saccade = (ivt_labels == EventLabelEnum.SACCADE) & ~is_fixation
        is_smooth_pursuit = ~is_fixation & (ivt_labels == EventLabelEnum.FIXATION)

        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        labels[(labels == EventLabelEnum.UNDEFINED) & is_fixation] = EventLabelEnum.FIXATION
        labels[(labels == EventLabelEnum.UNDEFINED) & is_saccade] = EventLabelEnum.SACCADE
        labels[(labels == EventLabelEnum.UNDEFINED) & is_smooth_pursuit] = EventLabelEnum.SMOOTH_PURSUIT
        return labels


class EngbertDetector(BaseDetector):
    """
    Implements the algorithm described by Engbert, Kliegl, and Mergenthaler in
        "Microsaccades uncover the orientation of covert attention" (2003)
        "Microsaccades are triggered by low retinal image slip" (2006)

    Implementation is based on the following repositories:
        - https://shorturl.at/lyBE2
        - https://shorturl.at/DHJZ6

    General algorithm:
        1. Calculate the velocity of the gaze data in both axes
        2. Calculate the median-based-standard-deviation of the velocity in each axis
        3. Calculate the saccade threshold as the multiple of the median-based-standard-deviation with the
            `lambda_param` constant
        4. Identify saccade candidates as samples with velocity greater than the noise threshold

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    :param lambda_param: the multiplication coefficient used for calculating saccade threshold. Default is 5, as
        suggested in the original paper by Engbert & Mergethaler (2006) (note Engbert & Klielgl 2003 use lambda=6).
    :param deriv_window_size: number of samples (including the middle sample) used to calculate the velocity, an odd
        integer ws = 2k + 1 >= 3. The velocity at sample n is sr / (k * (k + 1)) * sum_{j=1..k}(x[n+j] - x[n-j]).
        Default is 5, for which this is the formula of Engbert & Kliegl (2003): sr / 6 * (x[n+2] + x[n+1] - x[n-1] -
        x[n-2]). Even or smaller windows raise a ValueError.
    """

    _ARTICLES = [
        "Engbert, R. & Kliegl, R. (2003). Microsaccades uncover the orientation of covert attention. Vision Research",
        "Engbert, R., Mergenthaler, K., & Purves, D. (Ed.). (2006). Microsaccades are triggered by low retinal " +
        "image slip. PNAS Proceedings of the National Academy of Sciences of the United States of America",
    ]

    _DEFAULT_LAMBDA_PARAM = 5               # standard deviation multiplier
    _DEFAULT_DERIVATION_WINDOW_SIZE = 5     # number of samples used to calculate axial velocity
    __THRESHOLD_VELOCITY_STR = "threshold_velocity"
    __LAMBDA_PARAM_STR = "lambda_param"
    __DERIV_WINDOW_SIZE_STR = "deriv_window_size"

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
            lambda_param: float = _DEFAULT_LAMBDA_PARAM,
            deriv_window_size: int = _DEFAULT_DERIVATION_WINDOW_SIZE,
    ):
        super().__init__(missing_value, min_event_duration, pad_blinks_ms, name)
        self._lambda_param = lambda_param
        if self._lambda_param <= 0:
            raise ValueError("Lambda parameter must be positive")
        self._validate_window_size(deriv_window_size)
        self._deriv_window_size = int(deriv_window_size)

    @classmethod
    def get_default_params(cls) -> Dict[str, float]:
        return {
            cls.__LAMBDA_PARAM_STR: cls._DEFAULT_LAMBDA_PARAM,
            cls.__DERIV_WINDOW_SIZE_STR: cls._DEFAULT_DERIVATION_WINDOW_SIZE,
        }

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
        x_velocity = self._axial_velocities_px(x, self.sr, self.deriv_window_size)
        y_velocity = self._axial_velocities_px(y, self.sr, self.deriv_window_size)
        x_thresh = self._median_standard_deviation(x_velocity) * self.lambda_param
        y_thresh = self._median_standard_deviation(y_velocity) * self.lambda_param
        ellipse = (x_velocity / x_thresh) ** 2 + (y_velocity / y_thresh) ** 2
        labels[ellipse < 1] = EventLabelEnum.FIXATION
        labels[ellipse >= 1] = EventLabelEnum.SACCADE
        self._metadata.update({
            f"{cnst.X}_{self.__THRESHOLD_VELOCITY_STR}_px": x_thresh,
            f"{cnst.Y}_{self.__THRESHOLD_VELOCITY_STR}_px": y_thresh,
        })
        return labels

    @property
    def lambda_param(self) -> float:
        return self._lambda_param

    @property
    def deriv_window_size(self) -> int:
        return self._deriv_window_size

    @staticmethod
    def _axial_velocities_px(
            arr: np.ndarray, sr: float, window_size: int
    ) -> np.ndarray:
        """
        Calculates the velocity (px/sec) along a single axis, using the moving-average estimator of Engbert & Kliegl
        (2003), generalized to any odd window size ws = 2k + 1:
            v[n] = sr / (k * (k + 1)) * sum_{j=1..k} (x[n+j] - x[n-j])
        For the default ws = 5 (k = 2) this is the published formula: v[n] = sr / 6 * (x[n+2] + x[n+1] - x[n-1] - x[n-2]).
        The first and last k samples are filled with np.nan. A NaN stays local to the windows that include it.

        :param arr: the array of values to calculate the velocity for
        :param sr: the sampling rate
        :param window_size: the window size, an odd integer of at least 3

        :return: velocity array
        """
        assert sr > 0 and np.isfinite(sr), "Sampling rate must be a positive finite number"
        EngbertDetector._validate_window_size(window_size)
        k = (int(window_size) - 1) // 2  # python int: numpy unsigned ints would overflow k * (k + 1)
        velocities = np.full_like(arr, np.nan, dtype=float)
        if len(arr) <= 2 * k:
            return velocities
        m = len(arr) - 2 * k
        total = arr[2 * k:2 * k + m]
        for j in range(k - 1, 0, -1):
            total = total + arr[k + j:k + j + m]
        for j in range(1, k + 1):
            total = total - arr[k - j:k - j + m]
        velocities[k:k + m] = (sr / (k * (k + 1))) * total
        return velocities

    @staticmethod
    def _validate_window_size(window_size: int) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)):
            raise ValueError(f"Derivation window size must be an integer, not `{window_size}`")
        if window_size < 3 or window_size % 2 == 0:
            raise ValueError(f"Derivation window size must be an odd integer of at least 3, not `{window_size}`")

    @staticmethod
    def _median_standard_deviation(arr) -> float:
        """ Calculates the median-based standard-deviation of the input array """
        squared_median = np.power(np.nanmedian(arr), 2)
        median_of_squares = np.nanmedian(np.power(arr, 2))
        # D-17: radicand isn't guaranteed >= 0 (unlike true variance); sqrt of a negative value gives NaN, and
        # `nanmax([nan, 1e-10])` below silently ignores that NaN and floors to 1e-10 rather than flagging it.
        radicand = max(median_of_squares - squared_median, 0)
        sd = np.sqrt(radicand)
        return float(np.nanmax([sd, 1e-10]))  # avoid division by zero in case of no variance

    @override
    def _reshape_vectors(
            self, t: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t, x, y = super()._reshape_vectors(t, x, y)
        if len(x) < 2 * self.deriv_window_size:
            raise ValueError(f"Derivation window ({self.deriv_window_size} samples) is too long for the given data")
        return t, x, y


class NHDetector(BaseDetector):
    """
    Implements the algorithm described by Nyström & Holmqvist in
        Nyström, M., Holmqvist, K. An adaptive algorithm for fixation, saccade, and glissade detection in eyetracking
        data. Behavior Research Methods 42, 188–204 (2010).
    The code is based on the Matlab implementation available in https://github.com/dcnieho/NystromHolmqvist2010, which
    was developed for the following article:
        Niehorster, D. C., Siu, W. W., & Li, L. (2015). Manual tracking enhances smooth pursuit eye movements. Journal
        of vision, 15(15), 11-11.
    License: Unspecified

    General algorithm:
        1. Calculate angular velocity & acceleration
        2. Denoise the data using SAVGOL filter
        3. Saccade Detection:
            3a. Detect velocity peaks
            3b. Detect saccade onset and offset surrounding each peak
            3c. Use `min_saccade_duration` to size the Savitzky-Golay filter window and trim fixation edges during
                adaptive threshold estimation (post-detection minimum event duration is enforced by `BaseDetector`)
        4. PSO (Glissade) Detection:
            4a. Detect samples with velocity exceeding the PSO threshold, that shortly follow a saccade offset
            4b. Find PSO offset
        5. Fixation Detection:
            5a. Detect samples that are not part of a saccade, PSO or noise
            5b. Ignore fixations shorter than `min_fixation_duration`

    Note: Saccade and PSO boundary searches look for strict local velocity minima (`v[i] < v[i - 1]` and
    `v[i] < v[i + 1]`), assuming continuous noisy eye-tracking recordings rather than noiseless zero-variance
    synthetic plateaus.

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    :param filter_duration_ms: Savitzky-Golay filter's duration (ms)
    :param filter_polyorder: Savitzky-Golay filter's polynomial order
    :param saccade_max_velocity: maximum saccade velocity (deg/s)
    :param saccade_max_acceleration: maximum saccade acceleration (deg/s^2)
    :param min_saccade_duration: minimum saccade duration (ms)
    :param min_fixation_duration: minimum fixation duration (ms)
    :param max_pso_duration: maximum PSO duration (ms)
    :param alpha_param: weight of saccade onset threshold when detecting saccade offset
    :param ignore_short_peak_durations: if True, excludes sporadic instances where velocity is above the PT, when
        detecting saccade peaks
    :param allow_high_psos: if True, includes PSOs with maximum velocity exceeding saccades' peak threshold (PT),
        given that the PSO's max velocity is still lower than the preceding saccade's max velocity
    """

    _ARTICLES = [
        "Nyström, M., Holmqvist, K. An adaptive algorithm for fixation, saccade, and glissade detection in " +
        "eyetracking data. Behavior Research Methods 42, 188–204 (2010)",
        "Niehorster, D. C., Siu, W. W., & Li, L. (2015). Manual tracking enhances smooth pursuit eye movements. " +
        "Journal of vision, 15(15), 11-11",
    ]

    _DEFAULT_FILTER_DURATION_MS = 2 * cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR]     # ms
    _DEFAULT_FILTER_POLYORDER = 2                                                                           # unitless
    _DEFAULT_SACCADE_MAX_VELOCITY = 1000                                                                    # deg/s
    _DEFAULT_SACCADE_MAX_ACCELERATION = 100000                                                              # deg/s^2
    _DEFAULT_MIN_SACCADE_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR]    # ms
    _DEFAULT_MIN_FIXATION_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR]  # ms
    _DEFAULT_MAX_PSO_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.PSO][cnst.MAX_DURATION_STR]            # ms
    _DEFAULT_ALPHA_PARAM = 0.7                                                                              # unitless

    __FILTER_DURATION_MS_STR = "filter_duration_ms"
    __FILTER_POLYORDER_STR = "filter_polyorder"
    __SACCADE_MAX_VELOCITY_STR = "saccade_max_velocity"
    __SACCADE_MAX_ACCELERATION_STR = "saccade_max_acceleration"
    __MIN_SACCADE_DURATION_STR = "min_saccade_duration"
    __MIN_FIXATION_DURATION_STR = "min_fixation_duration"
    __MAX_PSO_DURATION_STR = "max_pso_duration"
    __ALPHA_PARAM_STR = "alpha_param"
    __IGNORE_SHORT_PEAK_DURATIONS_STR = "ignore_short_peak_durations"
    __ALLOW_HIGH_PSOS_STR = "allow_high_psos"
    __SACCADE_PEAK_VELOCITY_THRESHOLD_STR = "saccade_peak_velocity_threshold"
    __SACCADE_ONSET_VELOCITY_THRESHOLD_STR = "saccade_onset_velocity_threshold"

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
            filter_duration_ms: Optional[float] = None,
            filter_polyorder: int = _DEFAULT_FILTER_POLYORDER,
            saccade_max_velocity: float = _DEFAULT_SACCADE_MAX_VELOCITY,
            saccade_max_acceleration: float = _DEFAULT_SACCADE_MAX_ACCELERATION,
            min_saccade_duration: Optional[float] = None,
            min_fixation_duration: Optional[float] = None,
            max_pso_duration: Optional[float] = None,
            alpha_param: float = _DEFAULT_ALPHA_PARAM,
            ignore_short_peak_durations: bool = True,   # whether to exclude sporadic samples from the calculation (default is True)
            allow_high_psos: bool = True,
    ):
        """
        Initialize a new Nyström & Holmqvist gaze event detector
        :param filter_duration_ms: Savitzky-Golay filter's duration (ms)
        :param filter_polyorder: Savitzky-Golay filter's polynomial order
        :param saccade_max_velocity: maximum saccade velocity (deg/s)
        :param saccade_max_acceleration: maximum saccade acceleration (deg/s^2)
        :param min_saccade_duration: minimum saccade duration (ms)
        :param min_fixation_duration: minimum fixation duration (ms)
        :param max_pso_duration: maximum PSO duration (ms)
        :param alpha_param: weight of saccade onset threshold when detecting saccade offset
        :param ignore_short_peak_durations: if True, excludes sporadic instances where velocity is above the PT, when
            detecting saccade peaks
        :param allow_high_psos: if True, includes PSOs with maximum velocity exceeding saccades' peak threshold (PT),
            given that the PSO's max velocity is still lower than the preceding saccade's max velocity
        :param missing_value: the value that indicates missing data in the gaze data, default is np.NaN
        :param min_event_duration: minimum duration of a gaze event (ms) default is 5 ms
        :param pad_blinks_ms: padding duration for blinks (ms), default is 0 ms Called pad_blinks_time in create_detector.
        """
        super().__init__(missing_value, min_event_duration, pad_blinks_ms, name)
        # D-13: each resolved here (not bound as a default value) so set_event_configurations reaches it - a
        # class attribute default is evaluated once at class-definition time (same fix as C-26 in Event.py).
        if filter_duration_ms is None:
            filter_duration_ms = 2 * cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR]
        if min_saccade_duration is None:
            min_saccade_duration = cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR]
        if min_fixation_duration is None:
            min_fixation_duration = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR]
        if max_pso_duration is None:
            max_pso_duration = cnfg.EVENT_MAPPING[EventLabelEnum.PSO][cnst.MAX_DURATION_STR]
        self._filter_duration = filter_duration_ms
        if self._filter_duration <= 0:
            raise ValueError("Filter duration must be positive")
        self._filter_polyorder = filter_polyorder
        if self._filter_polyorder <= 0:
            raise ValueError("Filter polyorder must be positive")
        self._saccade_max_velocity = saccade_max_velocity
        if self._saccade_max_velocity <= 0:
            raise ValueError("Saccade max velocity must be positive")
        self._saccade_max_acceleration = saccade_max_acceleration
        if self._saccade_max_acceleration <= 0:
            raise ValueError("Saccade max acceleration must be positive")
        if not np.isfinite(min_saccade_duration) or min_saccade_duration < 0:
            raise ValueError("Minimum saccade duration must be non-negative")
        self._min_saccade_duration = max(min_saccade_duration, self._min_event_duration)
        if not np.isfinite(min_fixation_duration) or min_fixation_duration < 0:
            raise ValueError("Minimum fixation duration must be non-negative")
        self._min_fixation_duration = max(min_fixation_duration, self._min_event_duration)
        if not np.isfinite(max_pso_duration) or max_pso_duration < 0:
            raise ValueError("Maximum PSO duration must be non-negative")
        self._max_pso_duration = max(max_pso_duration, self._min_event_duration)
        self._alpha_param = alpha_param
        if not 0 <= self._alpha_param <= 1:
            raise ValueError("Alpha parameter must be between 0 and 1")
        self._beta_param = 1 - alpha_param
        self._ignore_short_peak_durations = ignore_short_peak_durations
        self._allow_high_psos = allow_high_psos

    @classmethod
    def get_default_params(cls) -> Dict[str, float]:
        return {
            cls.__FILTER_DURATION_MS_STR: 2 * cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR],
            cls.__FILTER_POLYORDER_STR: cls._DEFAULT_FILTER_POLYORDER,
            cls.__SACCADE_MAX_VELOCITY_STR: cls._DEFAULT_SACCADE_MAX_VELOCITY,
            cls.__SACCADE_MAX_ACCELERATION_STR: cls._DEFAULT_SACCADE_MAX_ACCELERATION,
            cls.__MIN_SACCADE_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR],
            cls.__MIN_FIXATION_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR],
            cls.__MAX_PSO_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.PSO][cnst.MAX_DURATION_STR],
            cls.__ALPHA_PARAM_STR: cls._DEFAULT_ALPHA_PARAM,
            cls.__IGNORE_SHORT_PEAK_DURATIONS_STR: True,
            cls.__ALLOW_HIGH_PSOS_STR: True,
        }

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        # detect noise:
        v, a = self._velocities_and_accelerations(x, y, viewer_distance_cm, pixel_size_cm)  # deg/s, deg/s^2
        is_noise = self._detect_noise(v, a)

        # denoise the data:
        x_copy, y_copy, v_copy, a_copy = x.copy(), y.copy(), v.copy(), a.copy()
        x_copy[is_noise] = np.nan
        y_copy[is_noise] = np.nan
        v_copy[is_noise] = np.nan
        a_copy[is_noise] = np.nan

        # detect start & end indices of saccades and PSOs:
        peak_threshold, onset_threshold = self._calculate_saccade_thresholds(v_copy)  # PT, OnT velocity thresholds
        is_blink = np.asarray(labels) == EventLabelEnum.BLINK
        saccades_info = self._extract_saccade_info(
            v_copy, peak_threshold, onset_threshold, is_blink=is_blink
        )  # saccade id -> (onset-idx, peak-idx, offset-idx, offset-threshold-velocity)
        psos_info = self._detect_psos(v_copy, saccades_info, is_blink=is_blink)  # saccade id -> (start, end, type)

        # save and return results
        labels = self._classify_samples(
            labels, is_noise, saccades_info, psos_info, self._allow_high_psos, is_nan_velocity=np.isnan(v)
        )
        min_fix_samples = self.min_fixation_samples
        for chunk in get_chunk_indices(labels):
            if labels[chunk[0]] == EventLabelEnum.FIXATION and len(chunk) < min_fix_samples:
                labels[chunk] = EventLabelEnum.UNDEFINED
        self._metadata.update({
            f"{self.__SACCADE_PEAK_VELOCITY_THRESHOLD_STR}_deg": peak_threshold,
            f"{self.__SACCADE_PEAK_VELOCITY_THRESHOLD_STR}_px": IGlobalThresholdDetector._velocity_threshold_to_px(
                peak_threshold, viewer_distance_cm, pixel_size_cm
            ),
            f"{self.__SACCADE_ONSET_VELOCITY_THRESHOLD_STR}_deg": onset_threshold,
            f"{self.__SACCADE_ONSET_VELOCITY_THRESHOLD_STR}_px": IGlobalThresholdDetector._velocity_threshold_to_px(
                onset_threshold, viewer_distance_cm, pixel_size_cm
            ),
        })
        return labels

    @property
    def filter_duration_ms(self) -> float:
        return self._filter_duration

    @property
    def filter_polyorder(self) -> int:
        return self._filter_polyorder

    @property
    def saccade_max_velocity_deg(self) -> float:
        return self._saccade_max_velocity

    @property
    def saccade_max_acceleration_deg(self) -> float:
        return self._saccade_max_acceleration

    @property
    def alpha(self) -> float:
        return self._alpha_param

    @property
    def beta(self) -> float:
        return self._beta_param

    @property
    def ignore_short_peak_durations(self) -> bool:
        return self._ignore_short_peak_durations

    @property
    def is_high_psos_allowed(self) -> bool:
        return self._allow_high_psos

    @property
    def min_fixation_samples(self) -> int:
        return self._calc_num_samples(self._min_fixation_duration, self.sr)

    def _check_sampling_rate(self) -> None:
        """
        The Savitzky-Golay window (`filter_duration_ms` in samples) must exceed `filter_polyorder`; this is checked on
        the window before it is rounded up to an odd length, since rounding up would make low rates look usable.
        """
        ws = self._calc_num_samples(self.filter_duration_ms, self.sr)
        if ws <= self.filter_polyorder:
            min_rate = 1000 * (self.filter_polyorder + 0.5) / self.filter_duration_ms
            raise UnsupportedSamplingRateError(
                f"NHDetector cannot run at {self.sr} Hz: filter_duration_ms={self.filter_duration_ms} gives a "
                f"{ws}-sample Savitzky-Golay window, which must exceed filter_polyorder={self.filter_polyorder}. "
                f"Use data sampled above {min_rate:g} Hz (as estimated from the timestamps, rounded to 0.1 Hz) or "
                f"increase filter_duration_ms."
            )

    def _velocities_and_accelerations(self, x: np.ndarray, y: np.ndarray, vd, ps) -> (np.ndarray, np.ndarray):
        """
        Calculates the 1st and 2nd derivatives of the gaze data, using the Savitzky-Golay filter. Then calculates the
        velocity and acceleration from the derivatives.

        Note the original paper calculates the velocity and acceleration using:
            v = sr * sqrt[(x')^2 + (y')^2] * pixel-to-angle-constant
            a = sr * sqrt[(x'')^2 + (y'')^2] * pixel-to-angle-constant
        We use `delta=1/self.sr` when calculating the derivatives, to account for sampling time, so we don't need to
        multiply by sr when computing `v` and `a`. See more in the scipy documentation and in the following links:
            - https://stackoverflow.com/q/56168730/8543025
            - https://github.com/scipy/scipy/issues/9910

        The Savitzky-Golay window is the sample count nearest to `filter_duration_ms`, rounded up to an odd number.

        :param x: 1D array of x coordinates
        :param y: 1D array of y coordinates
        :return: angular velocity and acceleration of each point
        """
        px_to_deg_constant = pixels_to_visual_angle(1, vd, ps, False)
        ws = self._calc_num_samples(self.filter_duration_ms, self.sr)
        if ws % 2 == 0:
            ws += 1  # scipy accepts even windows but they are not centered
        try:
            dx = savgol_filter(x, ws, self._filter_polyorder, deriv=1, delta=1/self.sr)
            dy = savgol_filter(y, ws, self._filter_polyorder, deriv=1, delta=1/self.sr)
            ddx = savgol_filter(x, ws, self._filter_polyorder, deriv=2, delta=1/self.sr)
            ddy = savgol_filter(y, ws, self._filter_polyorder, deriv=2, delta=1/self.sr)
        except ValueError as err:
            raise_if_edge_nan(err, "NHDetector", x, y, ws)  # names the trial-edge NaN crash of newer scipy (#35)
            raise
        # calculate angular velocity (deg/s): v = sqrt((x')^2 + (y')^2) * pixel-to-angle-constant:
        v = np.sqrt(dx ** 2 + dy ** 2) * px_to_deg_constant
        # calculate angular acceleration (deg/s^2): a = sqrt((x'')^2 + (y'')^2) * pixel-to-angle-constant:
        a = np.sqrt(ddx ** 2 + ddy ** 2) * px_to_deg_constant
        return v, a

    def _detect_noise(self, v: np.ndarray, a: np.ndarray) -> np.ndarray:
        """
        Detects noise in the gaze data based on the angular velocity and acceleration.
        :param v: angular velocity of the gaze data
        :param a: angular acceleration of the gaze data
        :return: boolean array indicating noise samples
        """
        is_noise = np.zeros(len(v), dtype=bool)
        is_noise[v > self.saccade_max_velocity_deg] = True
        is_noise[a > self.saccade_max_acceleration_deg] = True

        # expand noise periods to include surrounding samples up to the median overall velocity
        median_v = np.nanmedian(v)
        noise_idxs = np.where(is_noise)[0]
        for idx in noise_idxs:
            start, end = idx, idx
            while start > 0 and v[start] > median_v:
                start -= 1
            while end < len(v) and v[end] > median_v:
                end += 1
            is_noise[start:end] = True
        return is_noise

    def _calculate_saccade_thresholds(self, v: np.ndarray, max_iters: int = 100) -> (float, float):
        """
        Calculates the threshold velocities for saccade peaks (PT) and saccade onsets (OnT):
        1. Initialize PT as the maximal value (in range 75-300 deg/s) that has at least one sample with higher velocity
            (the median of the range if no value qualifies).
        2. Iteratively update PT until convergence:
            a. Find samples with velocity below PT.
            b. If enforce_min_dur is True:
                - ignore samples that aren't part of a chunk of length >= min_fixation_samples.
                - chunks of sufficient length are shortened at each edge by min_saccade_duration // 3 in samples, at
                    least 1, to avoid contamination from saccades.
            c. Calculate mean & std of velocity below PT.
            d. Update PT = mean + 6 * std
        3. After convergence, calculate OnT as the mean velocity of samples below PT + 3 * std of velocity below PT.
        See more details in https://shorturl.at/wyCH7.

        :param v: angular velocities of the gaze data (deg/s)
        :param max_iters: maximum number of iterations (default is 100)
        :return:
            pt (float) - threshold velocity for detecting saccade peaks
            ont (float) - threshold velocity for detecting saccade onsets
        """
        # find the starting PT value, by making sure there are at least 1 peak with higher velocity
        start_pt_options = np.arange(300, 74, -25)
        is_v_above_pt = (v > start_pt_options[:, np.newaxis]).any(axis=1)
        pt = start_pt_options[np.argmax(is_v_above_pt)] if any(is_v_above_pt) else np.median(start_pt_options)
        # iteratively update PT value until convergence
        pt_prev = 0
        is_below_pt = v <= pt
        min_chunk_size = self.min_fixation_samples
        # at least 1: with 0 (sr <= 166.6 Hz at the defaults) saccade flanks stay in the estimate and PT runs away
        num_edge_sample_to_drop = max(1, self._calc_num_samples(self._min_saccade_duration // 3, self.sr))
        while abs(pt - pt_prev) > 1 and max_iters > 0:
            pt_prev = pt
            max_iters -= 1
            is_below_pt = v <= pt
            if self.ignore_short_peak_durations:
                # only consider samples that are part of a chunk of length >= min_fixation_samples:
                chunks_below_pt = [
                    ch for ch in get_chunk_indices(is_below_pt) if  is_below_pt[ch[0]] and len(ch) >= min_chunk_size
                ]
                # drop samples at the edges of each chunk to avoid contamination from saccades:
                chunks_below_pt = [ch[num_edge_sample_to_drop: -num_edge_sample_to_drop] for ch in chunks_below_pt]
                if len(chunks_below_pt) > 0:
                    # concatenate the chunks to get the final boolean array:
                    is_below_pt = np.concatenate(chunks_below_pt)
            mu = np.nanmean(v[is_below_pt])
            sigma = np.nanstd(v[is_below_pt])
            pt = mu + 6 * sigma
        if max_iters == 0:
            raise RuntimeError("Failed to converge on PT_1 value for saccade detection")
        if not np.isfinite(pt):
            raise RuntimeError("PT_1 did not converge to a finite value for saccade detection")
        ont = np.nanmean(v[is_below_pt]) + 3 * np.nanstd(v[is_below_pt])
        return pt, ont

    def _extract_saccade_info(
            self, v: np.ndarray, pt: float, ont: float, min_peak_samples: int = 2,
            is_blink: Optional[np.ndarray] = None,
    ) -> Dict[int, Tuple[int, int, int, float]]:
        """
        Detects saccades in the gaze data based on the angular velocity:
        1. Detect samples with velocity exceeding the saccade peak threshold (PT)
        2. Find the 1st sample preceding each peak with velocity below the onset threshold (OnT) and is a local minimum.
           If the search reaches the start of the data without one, the onset is sample 0 (trial-start saccade).
        3. Find the 1st sample following each peak with velocity below the offset threshold (OfT) and is a local minimum.
           If the search reaches the end of the data without one, the offset is len(v), so with the end-exclusive span
           the last sample is a saccade sample (trial-end saccade).
           A blink stops either search like a data edge does: the onset is the first sample after the blink, and the
           offset is the blink's first sample (end-exclusive). Other NaN samples are crossed.
        4. Match each saccade peak-idx with its onset-idx, offset-idx and offset-threshold-velocity

        :param v: angular velocity of the gaze data
        :param pt: saccades' peak threshold velocity
        :param ont: saccades' onset threshold velocity
        :param min_peak_samples: minimum number of samples for a peak to be considered a saccade, otherwise ignored
        :param is_blink: boolean array marking blink samples, which bound the onset and offset searches (optional)
        :return: dict mapping saccade id -> (onset-idx, peak-idx, offset-idx, offset-threshold-velocity); offset-idx
            is end-exclusive and can equal len(v) for a saccade cut off by the end of the data
        """
        is_above_pt = v > pt
        chunks_above_pt = [     # assume very short peaks are noise
            ch for ch in get_chunk_indices(is_above_pt) if is_above_pt[ch[0]] and len(ch) >= min_peak_samples
        ]
        # each chunk is a possible saccade, find the onset and offset of each saccade
        saccades_info = {}  # saccade_id -> (start_idx, peak_idx, end_idx, offset_threshold)
        for chunk in chunks_above_pt:
            peak_idx: int = int(chunk[0])
            # find the onset of the saccade: the 1st local minimum preceding the peak with v<=OnT
            first_idx, _ = self._blink_bounds(is_blink, peak_idx, len(v))
            onset_idx = self._find_local_minimum_index(v[first_idx:], peak_idx - first_idx, ont, move_back=True)
            # no minimum before the data start or a blink: the saccade starts at that boundary
            onset_idx = first_idx if onset_idx is None else onset_idx + first_idx
            # calculate the offset threshold: OfT = a * OnT + b * OtT
            # note the locally adaptive term: OtT = mean(v) + 3 * std(v) for the min_fixation_samples before the onset
            window_start_idx = max(0, onset_idx - self.min_fixation_samples)
            window_vel = v[window_start_idx: onset_idx]
            ott = np.nanmean(window_vel) + 3 * np.nanstd(window_vel) if np.isfinite(window_vel).any() else np.nan
            if np.isfinite(ott) and ott < pt:
                offset_threshold = self.alpha * ont + self.beta * ott
            else:
                offset_threshold = ont
            # save saccade info
            last_peak_idx: int = int(chunk[-1])
            _, end_bound_idx = self._blink_bounds(is_blink, last_peak_idx, len(v))
            offset_idx = self._find_local_minimum_index(
                v[:end_bound_idx], last_peak_idx, offset_threshold, move_back=False
            )
            if offset_idx is None:
                offset_idx = end_bound_idx  # data end or blink start: end-exclusive, so the last sample before it is in
            # keyed by the number of saccades kept, so keys stay contiguous (_detect_psos indexes them 0..N-1)
            saccades_info[len(saccades_info)] = (onset_idx, peak_idx, offset_idx, offset_threshold)
        return saccades_info

    def _detect_psos(
            self, v: np.ndarray, saccade_info: Dict[int, Tuple[int, int, int, float]],
            is_blink: Optional[np.ndarray] = None,
    ) -> Dict[int, Tuple[int, int, bool]]:
        """
        Detects PSOs in the gaze data based on the angular velocity:
        1. Determine what velocity threshold to use for PSO detection (depending on value of self._detect_high_psos)
        2. Check if a window of length min fixation duration, succeeding each saccade, has samples above AND below the
              threshold. If so, there is a PSO.
        3. Identify the end of the PSO - the first local velocity-minimum below the threshold after the last sample
              above it (D-31). If the data ends before such a minimum, the PSO ends at its last sample above it.
              A saccade whose offset is len(v) (cut off by the trial end) has an empty post-saccade window: no PSO.
              A blink stops the search: the PSO then ends at the blink's first sample (end-exclusive).
        4. Ignore PSOs with amplitude exceeding the preceding saccade

        :param v: angular velocity of the gaze data
        :param saccade_info: dictionary of saccade id -> (onset-idx, peak-idx, offset-idx, offset-threshold-velocity)
        :param is_blink: boolean array marking blink samples, which bound the PSO-end search (optional)
        :return: dict matching saccade id with PSO start-idx, end-idx and PSO type (high or low)
        """
        max_pso_samples = self._calc_num_samples(self._max_pso_duration, self.sr)
        pso_info = {}  # saccade_id -> (start_idx, end_idx, pso_type)

        # extract saccade indices to ready-to-use lists
        saccade_info_list = sorted(saccade_info.items(), key=lambda x: x[0])
        saccade_onset_idxs = np.array([info[1][0] for info in saccade_info_list])
        saccade_peak_idxs = np.array([info[1][1] for info in saccade_info_list])
        saccade_offset_idxs = np.array([info[1][2] for info in saccade_info_list])

        # find PSO start & end idxs after each saccade (end-exclusive [start_idx, end_idx), matching saccade_info)
        sac_id = 0
        while sac_id < len(saccade_info):
            sac_onset_idx, sac_peak_idx, sac_offset_idx, sac_offset_threshold = saccade_info[sac_id]
            _, window_bound_idx = self._blink_bounds(is_blink, sac_offset_idx, len(v))
            start_idx = sac_offset_idx
            window_end_idx = min(sac_offset_idx + self.min_fixation_samples, window_bound_idx)
            window = v[start_idx:window_end_idx]
            is_above, is_below = window > sac_offset_threshold, window < sac_offset_threshold
            if not (any(is_above) and any(is_below)):
                sac_id += 1
                continue

            last_above_idx = int(start_idx + np.where(is_above)[0][-1])
            search_from_idx = last_above_idx
            is_high_pso = False
            is_peak_in_window = [start_idx <= p_idx <= last_above_idx for p_idx in saccade_peak_idxs]
            if any(is_peak_in_window):
                last_peak = int(np.where(is_peak_in_window)[0][-1])
                last_offset_idx = int(saccade_offset_idxs[last_peak])
                left_window = v[start_idx:last_offset_idx]
                right_window = v[sac_onset_idx:sac_offset_idx]
                if np.any(~np.isnan(left_window)) and np.any(~np.isnan(right_window)):
                    if np.nanmax(left_window) < np.nanmax(right_window):
                        is_high_pso = True
                        search_from_idx = max(last_above_idx, last_offset_idx - 1)

            _, end_bound_idx = self._blink_bounds(is_blink, search_from_idx, len(v))
            min_idx = self._find_local_minimum_index(
                v[:end_bound_idx], search_from_idx, sac_offset_threshold, move_back=False
            )
            if min_idx is not None:
                end_idx = min_idx
            elif end_bound_idx < len(v):
                end_idx = end_bound_idx
            else:
                end_idx = min(len(v), search_from_idx + 1)
            if end_idx - start_idx > max_pso_samples:
                sac_id += 1
                continue

            pso_info[sac_id] = (start_idx, end_idx, is_high_pso)

            next_sac_idx = np.where(
                (np.arange(len(saccade_onset_idxs)) > sac_id) & (saccade_onset_idxs >= end_idx)
            )[0]
            if len(next_sac_idx):
                sac_id = int(next_sac_idx[0])
            else:
                break
        return pso_info

    @staticmethod
    def _classify_samples(
            labels: np.ndarray,
            is_noise: np.ndarray,
            saccade_info: Dict[int, Tuple[int, int, int, float]],
            pso_info: Dict[int, Tuple[int, int, bool]],
            allow_high_psos: bool,
            is_nan_velocity: Optional[np.ndarray] = None,
    ) -> (np.ndarray, np.ndarray):
        """
        Classifies each sample as either noise, saccade, PSO, fixation or blink. Samples that are not classified as
        noise, blink, saccade or PSO are considered fixations, except samples whose velocity is NaN (missing gaze, or
        valid gaze next to missing samples or the data edge, where the filter cannot compute a velocity): those keep
        their incoming label (UNDEFINED) unless a saccade or PSO spans them.

        If we allow high PSOs we override the saccade classification when a high PSO was also detected (i.e. we consider
        a saccade immediately following a previous saccade as high-PSO).
        Note the matlab implementation does the opposite, and first merges subsequent saccades that are only separated
        by a few PSO samples, and classifies the union as a saccade. We don't do this here (see in https://shorturl.at/EMOQR)

        :param is_noise: boolean array indicating noise samples
        :param saccade_info: dict of saccade id -> (onset-idx, peak-idx, offset-idx, offset-threshold-velocity)
        :param pso_info: dict of saccade -> (PSO start-idx, PSO end-idx and PSO type (high or low))
        :param is_nan_velocity: boolean array of samples with NaN velocity (default: None, i.e. none)
        :return: array of classified samples
        """
        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        if is_nan_velocity is None:
            is_nan_velocity = np.zeros(len(labels), dtype=bool)
        is_blinks = labels == EventLabelEnum.BLINK  # snapshot before the writes: blinks are never overwritten
        for val in saccade_info.values():
            onset_idx, _, offset_idx, _ = val
            span = np.arange(onset_idx, offset_idx)
            labels[span[~is_blinks[span]]] = EventLabelEnum.SACCADE
        for val in pso_info.values():
            start_idx, end_idx, is_high = val
            if is_high and not allow_high_psos:
                # high PSO are essentially saccades that immediately follow a previous saccade
                continue
            span = np.arange(start_idx, end_idx)
            labels[span[~is_blinks[span]]] = EventLabelEnum.PSO

        is_saccade = labels == EventLabelEnum.SACCADE
        is_pso = labels == EventLabelEnum.PSO
        labels[~(is_noise | is_saccade | is_pso | is_blinks | is_nan_velocity)] = EventLabelEnum.FIXATION
        return labels

    @staticmethod
    def _find_local_minimum_index(
            arr: np.ndarray, idx: int, min_thresh=np.inf, move_back: bool = False
    ) -> Optional[int]:
        """
        Finds a local minimum in the array (an element that is smaller than its neighbors) starting from the given index.
        :param arr: the array to search in
        :param idx: the starting index
        :param min_thresh: the minimum value for a local minimum    (default: infinity)
        :param move_back: whether to move back or forward from the starting index   (default: False)
        :return: the index of the local minimum, or None if the search reaches the array edge without finding one
            (the edge samples themselves are never tested)
        """
        while 0 < idx < len(arr) - 1:
            if arr[idx] < min_thresh and arr[idx] < arr[idx + 1] and arr[idx] < arr[idx - 1]:
                # idx is a local minimum
                return idx
            idx = idx - 1 if move_back else idx + 1
        return None


class REMoDNaVDetector(BaseDetector):
    """
    This is a wrapper class that uses an implementation of the REMoDNaV algorithm to detect gaze events in the gaze
        data. This algorithm is based on the NHDetector algorithm, but extends and improves it by adding a more
        sophisticated saccade/pso detection algorithm, and by adding a smooth pursuit detection algorithm.

    See the REMoDNaV paper:
        Dar AH, Wagner AS, Hanke M. REMoDNaV: robust eye-movement classification for dynamic stimulation. Behav Res
        Methods. 2021 Feb;53(1):399-414. doi: 10.3758/s13428-020-01428-x
    See the NH Detector paper:
        Nyström, M., Holmqvist, K. An adaptive algorithm for fixation, saccade, and glissade detection in eyetracking
        data. Behavior Research Methods 42, 188–204 (2010).

    See the REMoDNaV algorithm documentation & implementation:
        https://github.com/psychoinformatics-de/remodnav/tree/master
    License: MIT

    :param missing_value: the value that indicates missing data in the gaze data.
    :param min_event_duration: the minimum duration of a gaze event, in milliseconds.
    :param pad_blinks_ms: the duration to pad around detected blinks, in milliseconds. Called pad_blinks_time in create_detector.
    :param name: the name of the detector. Default is the class name.
    :param median_filter_duration_ms: the duration of the median filter (ms), default is 50 ms
    :param savgol_filter_polyorder: the polynomial order for the Savitzky-Golay filter, default is 2
    :param savgol_filter_duration_ms: the duration of the Savitzky-Golay filter (ms), default is 19 ms; remodnav needs
        an odd sample count above the polyorder, so an even count is rounded up to odd (at least 3 at polyorder 2)
    :param max_velocity: the maximum velocity of the gaze data (deg/s), default is 1500
    :param min_saccade_duration: the minimum duration of a saccade (ms), default is 10 ms
    :param saccade_initial_velocity_threshold: the initial velocity threshold for saccade detection (deg/s), default is 300
    :param saccade_context_window_duration: the duration of the context window for saccade detection (ms), default is 1000
    :param saccade_initial_max_freq: the initial maximum frequency for saccade detection (Hz), default is 2.0
    :param saccade_onset_threshold_noise_factor: the noise factor for saccade onset threshold, default is 5.0
    :param min_smooth_pursuit_duration: the minimum duration of a smooth pursuit (ms), default is 40 ms
    :param smooth_pursuits_lowpass_cutoff_freq: the lowpass cutoff frequency for smooth pursuit detection (Hz), default is 4.0
    :param smooth_pursuit_drift_velocity_threshold: the drift velocity threshold for smooth pursuit detection (deg/s), default is 2.0
    :param min_fixation_duration: the minimum duration of a fixation (ms), default is 55 ms, used in the article by
        Andersson et al. (2017). The original REMoDNaV article (Dar et al. 2021) uses 50ms threshold.
    :param min_blink_duration: the minimum duration of a blink (ms), default is 20 ms
    :param max_pso_duration: the maximum duration of a PSO (ms), default is 40 ms (matching Dar et al., 2021).
    :param show_warnings: if True, emits warnings during REMoDNaV detection, default is True.
    """

    _ARTICLES = [
        "Dar AH, Wagner AS, Hanke M. REMoDNaV: robust eye-movement classification for dynamic stimulation. Behav " +
        "Res Methods. 2021 Feb;53(1):399-414. doi: 10.3758/s13428-020-01428-x",
    ]

    ## Default Parameters

    _DEFAULT_MEDIAN_FILTER_DURATION_MS = 50                 # ms
    _DEFAULT_SAVGOL_POLYORDER = 2                           # unitless
    _DEFAULT_SAVGOL_DURATION_MS = 19                        # ms
    _DEFAULT_MAX_VELOCITY_DEG = 1500                        # deg/s

    _DEFAULT_MIN_FIXATION_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR]
    _DEFAULT_MIN_BLINK_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.BLINK][cnst.MIN_DURATION_STR]
    _DEFAULT_MAX_PSO_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.PSO][cnst.MAX_DURATION_STR]

    _DEFAULT_MIN_SACCADE_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR]
    _DEFAULT_SACCADE_INITIAL_VELOCITY_THRESHOLD = 300       # deg/s
    _DEFAULT_SACCADE_CONTEXT_WINDOW_DURATION_MS = 1000      # ms
    _DEFAULT_SACCADE_INITIAL_MAX_FREQ = 2.0                 # Hz
    _DEFAULT_SACCADE_ONSET_THRESHOLD_NOISE_FACTOR = 5.0     # unitless

    _DEFAULT_MIN_SMOOTH_PURSUIT_DURATION_MS = cnfg.EVENT_MAPPING[EventLabelEnum.SMOOTH_PURSUIT][cnst.MIN_DURATION_STR]
    _DEFAULT_SMOOTH_PURSUIT_LOWPASS_CUTOFF_FREQ = 4.0       # Hz
    _DEFAULT_SMOOTH_PURSUIT_DRIFT_VELOCITY_THRESHOLD = 2.0  # deg/s

    __LABEL_MAPPING = {
        'FIXA': EventLabelEnum.FIXATION, 'SACC': EventLabelEnum.SACCADE, 'ISAC': EventLabelEnum.SACCADE,
        'HPSO': EventLabelEnum.PSO, 'IHPS': EventLabelEnum.PSO, 'LPSO': EventLabelEnum.PSO,
        'ILPS': EventLabelEnum.PSO, 'PURS': EventLabelEnum.SMOOTH_PURSUIT, 'BLNK': EventLabelEnum.BLINK
    }

    ## Parameter Names

    __MEDIAN_FILTER_DURATION_MS_STR = "median_filter_duration_ms"
    __SAVGOL_POLYORDER_STR = "savgol_filter_polyorder"
    __SAVGOL_DURATION_MS_STR = "savgol_filter_duration_ms"
    __MAX_VELOCITY_STR = "max_velocity"

    __MIN_FIXATION_DURATION_STR = "min_fixation_duration"
    __MIN_BLINK_DURATION_STR = "min_blink_duration"
    __MAX_PSO_DURATION_STR = "max_pso_duration"

    __MIN_SACCADE_DURATION_STR = "min_saccade_duration"
    __SACCADE_INITIAL_VELOCITY_THRESHOLD_STR = "saccade_initial_velocity_threshold"
    __SACCADE_CONTEXT_WINDOW_DURATION_STR = "saccade_context_window_duration"
    __SACCADE_INITIAL_MAX_FREQ_STR = "saccade_initial_max_freq"
    __SACCADE_ONSET_THRESHOLD_NOISE_FACTOR_STR = "saccade_onset_threshold_noise_factor"

    __MIN_SMOOTH_PURSUIT_DURATION_STR = "min_smooth_pursuit_duration"
    __SMOOTH_PURSUIT_LOWPASS_CUTOFF_FREQ_STR = "smooth_pursuits_lowpass_cutoff_freq"
    __SMOOTH_PURSUIT_DRIFT_VELOCITY_THRESHOLD_STR = "smooth_pursuit_drift_velocity_threshold"
    __SHOW_WARNINGS_STR = "show_warnings"

    def __init__(
            self,
            missing_value: float,
            min_event_duration: float,
            pad_blinks_ms: float,
            name: str = None,
            median_filter_duration_ms: float = _DEFAULT_MEDIAN_FILTER_DURATION_MS,
            savgol_filter_polyorder: int = _DEFAULT_SAVGOL_POLYORDER,
            savgol_filter_duration_ms: float = _DEFAULT_SAVGOL_DURATION_MS,
            max_velocity: float = _DEFAULT_MAX_VELOCITY_DEG,
            min_saccade_duration: Optional[float] = None,
            saccade_initial_velocity_threshold: float = _DEFAULT_SACCADE_INITIAL_VELOCITY_THRESHOLD,
            saccade_context_window_duration: float = _DEFAULT_SACCADE_CONTEXT_WINDOW_DURATION_MS,
            saccade_initial_max_freq: float = _DEFAULT_SACCADE_INITIAL_MAX_FREQ,
            saccade_onset_threshold_noise_factor: float = _DEFAULT_SACCADE_ONSET_THRESHOLD_NOISE_FACTOR,
            min_smooth_pursuit_duration: Optional[float] = None,
            smooth_pursuits_lowpass_cutoff_freq: float = _DEFAULT_SMOOTH_PURSUIT_LOWPASS_CUTOFF_FREQ,
            smooth_pursuit_drift_velocity_threshold: float = _DEFAULT_SMOOTH_PURSUIT_DRIFT_VELOCITY_THRESHOLD,
            min_fixation_duration: Optional[float] = None,
            min_blink_duration: Optional[float] = None,
            max_pso_duration: Optional[float] = None,
            show_warnings: bool = True,
    ):
        super().__init__(missing_value, min_event_duration, pad_blinks_ms, name)
        # D-13: each resolved here (not bound as a default value) so set_event_configurations reaches it - a
        # class attribute default is evaluated once at class-definition time (same fix as C-26 in Event.py).
        if min_saccade_duration is None:
            min_saccade_duration = cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR]
        if min_smooth_pursuit_duration is None:
            min_smooth_pursuit_duration = cnfg.EVENT_MAPPING[EventLabelEnum.SMOOTH_PURSUIT][cnst.MIN_DURATION_STR]
        if min_fixation_duration is None:
            min_fixation_duration = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR]
        if min_blink_duration is None:
            min_blink_duration = cnfg.EVENT_MAPPING[EventLabelEnum.BLINK][cnst.MIN_DURATION_STR]
        if max_pso_duration is None:
            max_pso_duration = cnfg.EVENT_MAPPING[EventLabelEnum.PSO][cnst.MAX_DURATION_STR]
        for dur_name, dur_val in [
            ("min_saccade_duration", min_saccade_duration),
            ("min_smooth_pursuit_duration", min_smooth_pursuit_duration),
            ("min_fixation_duration", min_fixation_duration),
            ("min_blink_duration", min_blink_duration),
            ("max_pso_duration", max_pso_duration),
        ]:
            if not np.isfinite(dur_val) or dur_val < 0:
                raise ValueError(f"{dur_name} must be non-negative")
        self._median_filter_length = median_filter_duration_ms
        self._min_saccade_duration_ms = max(min_saccade_duration, self._min_event_duration)
        self._saccade_initial_velocity_threshold = saccade_initial_velocity_threshold
        self._saccade_context_window_duration = saccade_context_window_duration
        self._saccade_initial_max_freq = saccade_initial_max_freq
        self._saccade_onset_threshold_noise_factor = saccade_onset_threshold_noise_factor
        self._min_smooth_pursuit_duration_ms = max(min_smooth_pursuit_duration, self._min_event_duration)
        self._smooth_pursuit_lowpass_cutoff_freq = smooth_pursuits_lowpass_cutoff_freq
        self._smooth_pursuit_drift_velocity_threshold = smooth_pursuit_drift_velocity_threshold
        self._min_fixation_duration_ms = max(min_fixation_duration, self._min_event_duration)
        self._min_blink_duration_ms = max(min_blink_duration, self._min_event_duration)
        self._max_pso_duration_ms = max(max_pso_duration, self._min_event_duration)
        self._savgol_polyorder = savgol_filter_polyorder
        self._savgol_duration_ms = savgol_filter_duration_ms
        self._max_velocity = max_velocity
        self.show_warnings = show_warnings
        # every other detector validates its arguments; this one accepted anything and let the
        # failure surface somewhere inside the remodnav library, or not at all.
        for name, value in [
            ("median_filter_duration_ms", self._median_filter_length),
            ("savgol_filter_duration_ms", self._savgol_duration_ms),
            ("max_velocity", self._max_velocity),
            ("saccade_initial_velocity_threshold", self._saccade_initial_velocity_threshold),
            ("saccade_context_window_duration", self._saccade_context_window_duration),
            ("saccade_initial_max_freq", self._saccade_initial_max_freq),
            ("saccade_onset_threshold_noise_factor", self._saccade_onset_threshold_noise_factor),
            ("smooth_pursuits_lowpass_cutoff_freq", self._smooth_pursuit_lowpass_cutoff_freq),
            ("smooth_pursuit_drift_velocity_threshold", self._smooth_pursuit_drift_velocity_threshold),
        ]:
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self._savgol_polyorder <= 0:
            raise ValueError("savgol_filter_polyorder must be positive")

    @classmethod
    def get_default_params(cls) -> Dict[str, float]:
        return {
            cls.__MIN_SACCADE_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.SACCADE][cnst.MIN_DURATION_STR],
            cls.__SACCADE_INITIAL_VELOCITY_THRESHOLD_STR: cls._DEFAULT_SACCADE_INITIAL_VELOCITY_THRESHOLD,
            cls.__SACCADE_CONTEXT_WINDOW_DURATION_STR: cls._DEFAULT_SACCADE_CONTEXT_WINDOW_DURATION_MS,
            cls.__SACCADE_INITIAL_MAX_FREQ_STR: cls._DEFAULT_SACCADE_INITIAL_MAX_FREQ,
            cls.__SACCADE_ONSET_THRESHOLD_NOISE_FACTOR_STR: cls._DEFAULT_SACCADE_ONSET_THRESHOLD_NOISE_FACTOR,
            cls.__MIN_SMOOTH_PURSUIT_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.SMOOTH_PURSUIT][cnst.MIN_DURATION_STR],
            cls.__SMOOTH_PURSUIT_LOWPASS_CUTOFF_FREQ_STR: cls._DEFAULT_SMOOTH_PURSUIT_LOWPASS_CUTOFF_FREQ,
            cls.__SMOOTH_PURSUIT_DRIFT_VELOCITY_THRESHOLD_STR: cls._DEFAULT_SMOOTH_PURSUIT_DRIFT_VELOCITY_THRESHOLD,
            cls.__MIN_FIXATION_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.MIN_DURATION_STR],
            cls.__MIN_BLINK_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.BLINK][cnst.MIN_DURATION_STR],
            cls.__MAX_PSO_DURATION_STR: cnfg.EVENT_MAPPING[EventLabelEnum.PSO][cnst.MAX_DURATION_STR],
            cls.__SAVGOL_POLYORDER_STR: cls._DEFAULT_SAVGOL_POLYORDER,
            cls.__SAVGOL_DURATION_MS_STR: cls._DEFAULT_SAVGOL_DURATION_MS,
            cls.__MEDIAN_FILTER_DURATION_MS_STR: cls._DEFAULT_MEDIAN_FILTER_DURATION_MS,
            cls.__MAX_VELOCITY_STR: cls._DEFAULT_MAX_VELOCITY_DEG,
            cls.__SHOW_WARNINGS_STR: True,
        }

    _SAMPLE_COUNT_DURATIONS = (
        "min_saccade_duration_ms", "min_inter_saccade_duration_ms", "max_pso_duration_ms",
        "min_fixation_duration_ms", "min_smooth_pursuit_duration_ms", "saccade_context_window_duration_ms",
    )
    _MAX_VALIDATED_LOWPASS_RATIO = 0.012  # 2 * lowpass cutoff / sr below this is outside the validated range

    def _check_sampling_rate(self) -> None:
        """
        remodnav converts each duration to samples with `int(seconds * sr)` and only logs a warning when a count is
        0; such rates are refused. Above ~667 Hz (at the default 4 Hz low-pass) a warning is issued instead: remodnav's
        low-pass filter becomes ill-conditioned and reports spurious smooth pursuit (an upstream issue).
        """
        zero = [
            name for name in self._SAMPLE_COUNT_DURATIONS
            if int(getattr(self, name) / cnst.MILLISECONDS_PER_SECOND * self.sr) < 1
        ]
        if zero:
            raise UnsupportedSamplingRateError(
                f"REMoDNaVDetector cannot run at {self.sr} Hz: {', '.join(zero)} would be 0 samples (remodnav uses "
                f"int(duration_s * sr)). Increase them or use data sampled at a higher rate."
            )
        if self.show_warnings and 2 * self.smooth_pursuits_lowpass_cutoff_freq / self.sr < self._MAX_VALIDATED_LOWPASS_RATIO:
            max_rate = 2 * self.smooth_pursuits_lowpass_cutoff_freq / self._MAX_VALIDATED_LOWPASS_RATIO
            warnings.warn(
                f"REMoDNaVDetector at {self.sr} Hz is above the validated range (about {max_rate:.0f} Hz at a "
                f"{self.smooth_pursuits_lowpass_cutoff_freq} Hz low-pass): remodnav's smooth-pursuit filter becomes "
                f"numerically unstable and can report spurious smooth pursuit. This is an upstream (remodnav) issue.",
                RuntimeWarning, stacklevel=3,
            )

    def _savgol_length_s(self) -> float:
        """
        The Savitzky-Golay length (seconds) to hand remodnav, which needs `int(length * sr)` to be odd and above the
        polyorder: an even count is rounded up. The half-sample offset makes `int(length * sr)` exactly that count.
        """
        n = int(self.savgol_filter_duration_ms / cnst.MILLISECONDS_PER_SECOND * self.sr)
        if n % 2 == 0:
            n += 1
        n = max(n, self.savgol_filter_polyorder + 1 + self.savgol_filter_polyorder % 2)
        return (n + 0.5) / self.sr

    def _detect_impl(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        lgr = logging.getLogger('remodnav.clf')
        previous_level = lgr.level
        if not self.show_warnings:
            lgr.setLevel(logging.WARNING + 1)   # ignore warnings from the REMoDNaV library
        try:
            return self._detect_impl_inner(t, x, y, labels, viewer_distance_cm, pixel_size_cm)
        finally:
            lgr.setLevel(previous_level)        # do not leave the level raised process-wide

    def _warn_if_nan_is_not_dilated(self, x: np.ndarray, y: np.ndarray) -> None:
        """
        remodnav converts `dilate_nan` to int(dilate_nan * sr) samples and, when that is 0, still dilates the NaN mask
        to convergence (binary_dilation with iterations=0). In a trial with any NaN its median-velocity first pass then
        never fires (an upstream remodnav issue). The values are left as remodnav computes them; this only warns.
        """
        if not self.show_warnings:
            return
        if int(self.pad_blinks_ms / cnst.MILLISECONDS_PER_SECOND * self.sr) > 0:
            return
        if not (np.isnan(x).any() or np.isnan(y).any()):
            return
        min_pad_ms = cnst.MILLISECONDS_PER_SECOND / self.sr
        suggested_pad_ms = np.ceil(11 * min_pad_ms) / 10  # 1.1 samples, rounded up to 0.1 ms
        warnings.warn(
            f"REMoDNaVDetector at {self.sr} Hz with pad_blinks_ms={self.pad_blinks_ms} (under 1 sample) on a trial "
            f"containing NaN samples: remodnav dilates the NaN mask without bound when its padding is 0 samples, so "
            f"its median-velocity first pass is skipped for this trial. This is an upstream (remodnav) issue. Use a "
            f"pad_blinks_ms above {min_pad_ms:.4f} ms (1 sample), for example {suggested_pad_ms:g} ms, to avoid it.",
            RuntimeWarning, stacklevel=5,
        )

    def _detect_impl_inner(
            self,
            t: np.ndarray,
            x: np.ndarray,
            y: np.ndarray,
            labels: np.ndarray,
            viewer_distance_cm: float,
            pixel_size_cm: float,
    ) -> np.ndarray:
        self._warn_if_nan_is_not_dilated(x, y)
        classifier = remodnav.EyegazeClassifier(
            px2deg=pixels_to_visual_angle(1, viewer_distance_cm, pixel_size_cm, use_radians=False),
            sampling_rate=self.sr,
            min_saccade_duration=self._min_saccade_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            min_intersaccade_duration=self.min_inter_saccade_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            saccade_context_window_length=self.saccade_context_window_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            velthresh_startvelocity=self.saccade_initial_velocity_threshold,
            max_initial_saccade_freq=self.saccade_initial_max_freq,
            noise_factor=self.saccade_onset_threshold_noise_factor,
            min_pursuit_duration=self.min_smooth_pursuit_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            pursuit_velthresh=self.smooth_pursuit_drift_velocity_threshold,
            lowpass_cutoff_freq=self.smooth_pursuits_lowpass_cutoff_freq,
            min_fixation_duration=self.min_fixation_duration_ms / cnst.MILLISECONDS_PER_SECOND,
            max_pso_duration=self.max_pso_duration_ms / cnst.MILLISECONDS_PER_SECOND,
        )
        xy = np.rec.fromarrays([x, y], names="{},{}".format(cnst.X, cnst.Y), formats="<f8,<f8")
        savgol_length_s = self._savgol_length_s()
        try:
            pp = classifier.preproc(
                xy,
                max_vel=self.max_velocity,
                savgol_polyord=self.savgol_filter_polyorder,
                savgol_length=savgol_length_s,
                median_filter_length=self.median_filter_duration_ms / cnst.MILLISECONDS_PER_SECOND,
                min_blink_duration=self.min_blink_duration_ms / cnst.MILLISECONDS_PER_SECOND,
                dilate_nan=self.pad_blinks_ms / cnst.MILLISECONDS_PER_SECOND,
            )
        except ValueError as err:
            # remodnav dilates NaN gaps by `dilate_nan` before filtering, so the edge window grows by that much (#35)
            edge = int(savgol_length_s * self.sr) + int(self.pad_blinks_ms / cnst.MILLISECONDS_PER_SECOND * self.sr)
            raise_if_edge_nan(err, "REMoDNaVDetector", x, y, edge)
            raise
        detected_events = classifier(pp, classify_isp=True, sort_events=True)   # returns a list of dicts, each dict is a single gaze event
        labels = np.asarray(copy.deepcopy(labels), dtype=np.int8)
        return self._events_to_labels(labels, detected_events, self.sr, self.__LABEL_MAPPING)

    @staticmethod
    def _events_to_labels(
            labels: np.ndarray, detected_events: list, sr: float, label_mapping: Dict[str, EventLabelEnum]
    ) -> np.ndarray:
        """
        Writes each detected event's label into the per-sample labels. Spans are end-exclusive, and blink samples
        (snapshotted before any write) are never overwritten.
        """
        is_blinks = labels == EventLabelEnum.BLINK
        for event in detected_events:
            start_sample = round(event["start_time"] * sr)
            end_sample = round(event["end_time"] * sr)
            span = np.arange(start_sample, end_sample)
            labels[span[~is_blinks[span]]] = label_mapping[event["label"]]
        return labels

    @property
    def min_saccade_duration_ms(self) -> float:
        return self._min_saccade_duration_ms

    @property
    def min_inter_saccade_duration_ms(self) -> float:
        return min(self._min_blink_duration_ms, self._min_fixation_duration_ms, self._min_smooth_pursuit_duration_ms)

    @property
    def saccade_initial_velocity_threshold(self) -> float:
        return self._saccade_initial_velocity_threshold  # deg/s

    @property
    def saccade_context_window_duration_ms(self) -> float:
        return self._saccade_context_window_duration

    @property
    def saccade_initial_max_freq(self) -> float:
        return self._saccade_initial_max_freq

    @property
    def saccade_onset_threshold_noise_factor(self) -> float:
        return self._saccade_onset_threshold_noise_factor

    @property
    def min_smooth_pursuit_duration_ms(self) -> float:
        return self._min_smooth_pursuit_duration_ms

    @property
    def smooth_pursuits_lowpass_cutoff_freq(self) -> float:
        return self._smooth_pursuit_lowpass_cutoff_freq

    @property
    def smooth_pursuit_drift_velocity_threshold(self) -> float:
        return self._smooth_pursuit_drift_velocity_threshold

    @property
    def min_fixation_duration_ms(self) -> float:
        return self._min_fixation_duration_ms

    @property
    def min_blink_duration_ms(self) -> float:
        return self._min_blink_duration_ms

    @property
    def max_pso_duration_ms(self) -> float:
        return self._max_pso_duration_ms

    @property
    def savgol_filter_polyorder(self) -> int:
        return self._savgol_polyorder

    @property
    def savgol_filter_duration_ms(self) -> float:
        return self._savgol_duration_ms

    @property
    def median_filter_duration_ms(self) -> float:
        return self._median_filter_length

    @property
    def max_velocity(self) -> float:
        return self._max_velocity   # deg/s
