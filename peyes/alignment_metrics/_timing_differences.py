from typing import Optional, Tuple, Union

import numpy as np

from peyes._DataModels.Event import BaseEvent, EventSequenceType
from peyes._DataModels.UnparsedEventLabel import UnparsedEventLabelSequenceType

from peyes._base.create import create_boolean_channel
from peyes._utils.vector_utils import pair_boolean_arrays


def _resolve_shared_event_bounds(
        ground_truth: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        prediction: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    gt_is_events = len(ground_truth) > 0 and all(isinstance(e, BaseEvent) for e in ground_truth)
    pred_is_events = len(prediction) > 0 and all(isinstance(e, BaseEvent) for e in prediction)
    if gt_is_events and pred_is_events:
        shared_start = min(min(e.start_time for e in ground_truth), min(e.start_time for e in prediction))
        shared_end = max(max(e.end_time for e in ground_truth), max(e.end_time for e in prediction))
        return (
            shared_start if t_start is None else t_start,
            shared_end if t_end is None else t_end,
        )
    return t_start, t_end


def onset_differences(
        ground_truth: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        prediction: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        max_diff: int = 25,
        sampling_rate: float = None,
        min_num_samples=None,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
) -> np.ndarray:
    """
    1. Converts the label/event sequences to a boolean array indicating event onsets (MNE-style event channel).
    2. Matches between `True` indices (event onsets) of the two channels such that the difference between their indices
        is minimal.
    3. Calculates the difference between the matched indices, in samples.

    :param ground_truth: array-like of ground-truth labels or Event objects
    :param prediction: array-like of predicted labels or Event objects
    :param max_diff: maximal difference between matched onsets/offsets (in samples); default is 25 samples
    :param sampling_rate: sampling rate of the channels; only used if `ground_truth` or `prediction` are Event objects
    :param min_num_samples: if not None, marks the minimal the number of samples in the channels; only used if
        `ground_truth` or `prediction` are Event objects
    :param t_start: optional recording start time (ms) when inputs are Event sequences
    :param t_end: optional recording end time (ms) when inputs are Event sequences
    :return: array of timing differences between matched onsets, as `prediction_idx - ground_truth_idx`
        (positive means the predicted onset came after the ground-truth onset), in sample units
    """
    return timing_differences(
        ground_truth, prediction, "onset", max_diff, sampling_rate, min_num_samples, t_start=t_start, t_end=t_end
    )


def offset_differences(
        ground_truth: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        prediction: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        max_diff: int = 25,
        sampling_rate: float = None,
        min_num_samples=None,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
) -> np.ndarray:
    """
    1. Converts the label/event sequences to a boolean array indicating event offsets (MNE-style event channel).
    2. Matches between `True` indices (event offsets) of the two channels such that the difference between their indices
        is minimal.
    3. Calculates the difference between the matched indices, in samples.

    :param ground_truth: array-like of ground-truth labels or Event objects
    :param prediction: array-like of predicted labels or Event objects
    :param max_diff: maximal difference between matched onsets/offsets (in samples); default is 25 samples
    :param sampling_rate: sampling rate of the channels; only used if `ground_truth` or `prediction` are Event objects
    :param min_num_samples: if not None, marks the minimal the number of samples in the channels; only used if
        `ground_truth` or `prediction` are Event objects
    :param t_start: optional recording start time (ms) when inputs are Event sequences
    :param t_end: optional recording end time (ms) when inputs are Event sequences
    :return: array of timing differences between matched offsets, as `prediction_idx - ground_truth_idx`
        (positive means the predicted offset came after the ground-truth offset), in sample units
    """
    return timing_differences(
        ground_truth, prediction, "offset", max_diff, sampling_rate, min_num_samples, t_start=t_start, t_end=t_end
    )


def timing_differences(
        ground_truth: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        prediction: Union[UnparsedEventLabelSequenceType, EventSequenceType],
        channel_type: str,
        max_diff: int = 25,
        sampling_rate: float = None,
        min_num_samples=None,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
) -> np.ndarray:
    """
    Converts each of the label/event sequences to a boolean channel, matches between `True` indices of the two channels such
    that the difference between their indices is minimal, and calculates the difference between the matched indices, in
    samples. Returns an array of timing differences between matched events.

    :param ground_truth: array-like of ground-truth labels or Event objects
    :param prediction: array-like of predicted labels or Event objects
    :param channel_type: either 'onset' or 'offset'
    :param max_diff: maximal difference between matched onsets/offsets (in samples); default is 25 samples
    :param sampling_rate: sampling rate of the channels; only used if `ground_truth` or `prediction` are Event objects
    :param min_num_samples: if not None, marks the minimal the number of samples in the channels; only used if
        `ground_truth` or `prediction` are Event objects
    :param t_start: optional recording start time (ms) when inputs are Event sequences
    :param t_end: optional recording end time (ms) when inputs are Event sequences

    :return: array of timing differences between matched onsets/offsets, as `prediction_idx - ground_truth_idx`
        (positive means the prediction came after the ground truth), in samples
    """
    eff_start, eff_end = _resolve_shared_event_bounds(ground_truth, prediction, t_start=t_start, t_end=t_end)
    gt_channel = create_boolean_channel(
        data=ground_truth, channel_type=channel_type, sampling_rate=sampling_rate,
        min_num_samples=min_num_samples, t_start=eff_start, t_end=eff_end,
    )
    pred_channel = create_boolean_channel(
        data=prediction, channel_type=channel_type, sampling_rate=sampling_rate,
        min_num_samples=min_num_samples, t_start=eff_start, t_end=eff_end,
    )
    matched_idxs = pair_boolean_arrays(gt_channel, pred_channel)
    diffs = np.diff(matched_idxs, axis=1).flatten()
    diffs = diffs[np.abs(diffs) <= max_diff]
    return diffs
