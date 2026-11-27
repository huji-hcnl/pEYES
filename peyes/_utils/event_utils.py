from typing import Optional

import numpy as np

import peyes._utils.constants as cnst
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._DataModels.Event import BaseEvent
from peyes._DataModels.UnparsedEventLabel import UnparsedEventLabelType


def calculate_sampling_rate(ms: np.ndarray) -> float:
    """
    Estimates the sampling rate of the given timestamps in Hz (rows per second): 1000 over the mean of the regular
    inter-sample intervals, rounded to 0.1 Hz. An interval is regular unless it is negative or at least 3 times the
    75th percentile of the positive intervals, so recording gaps (3 or more typical intervals) do not bias the
    estimate, while every level of timestamp quantization counts, including the zero intervals of timestamps coarser
    than the sampling period (e.g. 2000 Hz with 1 ms timestamps). With the factor of 3 the estimate equals the plain
    mean of the intervals on every 1 ms-quantized rate from 30 to 3000 Hz. A single dropped sample is not a gap and
    is counted as a row, and duplicated rows read at their number of rows per second.
    :param ms: timestamps in milliseconds (floating-point, not integer)
    :raises ValueError: if fewer than 2 timestamps are given or any is not finite
    :raises RuntimeError: if the timestamps never increase
    """
    if len(ms) < 2:
        raise ValueError("timestamps must be of length at least 2")
    if not np.all(np.isfinite(ms)):
        raise ValueError("timestamps must be finite (no NaN or inf)")
    dt = np.diff(ms)
    positive = dt[dt > 0]
    if len(positive) == 0:
        raise RuntimeError("Cannot estimate the sampling rate: the timestamps never increase")
    regular = dt[(dt >= 0) & (dt < 3 * np.percentile(positive, 75))]
    return round(cnst.MILLISECONDS_PER_SECOND / np.mean(regular), 1)


def calculate_num_samples(
        start_time: float, end_time: float, sampling_rate: float, min_samples: int = 1
) -> int:
    """
    Calculates the number of samples between the given start and end times, given the sampling rate. The number of
    samples is rounded up to the nearest integer, but at least `min_samples` are returned.

    :param start_time: the start time in milliseconds
    :param end_time: the end time in milliseconds
    :param sampling_rate: the sampling rate in Hz
    :param min_samples: the minimum number of samples to return

    :return: the number of samples

    :raises ValueError: if the start or end times are invalid (not finite or start > end)
    :raises ValueError: if the sampling rate is invalid (not finite or non-positive)
    :raises RuntimeError: if an error occurs during the calculation
    """
    if not np.isfinite(start_time) or not np.isfinite(end_time) or start_time > end_time:
        raise ValueError("Invalid start or end time")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling rate must be a positive finite number")
    res = np.ceil((end_time - start_time) * sampling_rate / cnst.MILLISECONDS_PER_SECOND)
    if not np.isfinite(res) or res < 0:
        raise RuntimeError("Error calculating number of samples")
    return max(int(res), min_samples)


def parse_label(
        val: Optional[UnparsedEventLabelType],
        safe: bool = True
) -> EventLabelEnum:
    """
    Parses a gaze label from the original dataset's type to an EventLabelEnum
    :param val: the value to parse
    :param safe: if True, returns EventLabelEnum.UNDEFINED when the parsing fails; otherwise, raises an exception
    :return: the parsed gaze label
    """
    try:
        if isinstance(val, EventLabelEnum):
            return val
        if isinstance(val, BaseEvent):
            return val.label
        if isinstance(val, bool):
            raise TypeError(f"Incompatible type: {type(val)}")
        if isinstance(val, int):
            return EventLabelEnum(val)
        if isinstance(val, str):
            if val.isdigit():
                return EventLabelEnum(int(val))
            if "." in val or "," in val:
                # Handle cases like "1.0", "2.0", etc.
                return EventLabelEnum(float(val))
            if " " in val:
                val = val.replace(" ", "_")
            return EventLabelEnum[val.upper()]
        if isinstance(val, float):
            if not val.is_integer():
                raise ValueError(f"Invalid value: {val}")
            return EventLabelEnum(int(val))
        if np.isscalar(val) and isinstance(val, np.number):
            return parse_label(float(val), safe)
        raise TypeError(f"Incompatible type: {type(val)}")
    except Exception as err:
        if safe and (isinstance(err, ValueError) or isinstance(err, KeyError) or isinstance(err, TypeError)):
            return EventLabelEnum.UNDEFINED
        raise err
