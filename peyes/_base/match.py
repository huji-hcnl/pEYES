from typing import Collection, Dict, Optional

import numpy as np

from tqdm import tqdm

from peyes._DataModels.Event import EventSequenceType
from peyes._DataModels.EventMatcher import EventMatcher, EventMatchesType
from peyes._DataModels.UnparsedEventLabel import UnparsedEventLabelType
from peyes._utils.event_utils import parse_label


def _ensure_no_extra_kwargs(kwargs: dict, match_by: str) -> None:
    if kwargs:
        raise ValueError(f"Unsupported keyword argument(s) for match_by={match_by!r}: {sorted(kwargs)}")


def match(
        ground_truth: EventSequenceType,
        prediction: EventSequenceType,
        match_by: str,
        ignore_events: Optional[Collection[UnparsedEventLabelType]] = None,
        allow_xmatch: bool = False,
        **kwargs,
) -> EventMatchesType:
    """
    Match events based on the given matching criteria, ignoring specified event-labels.
    Matches can be one-to-one or one-to-many depending on the matching criteria and the specified parameters.

    :param ground_truth: a sequence of BaseEvent objects representing the ground truth events.
    :param prediction: a sequence of BaseEvent objects representing the predicted events.
    :param match_by: the matching criteria to use:
        - 'first' or 'first overlap': match the first predicted event that overlaps with each ground-truth event
        - 'last' or 'last overlap': match the last predicted event that overlaps with each ground-truth event
        - 'max' or 'max overlap': match the predicted event with maximum overlap with each ground-truth event
        - 'longest overlap': match the longest predicted event that overlaps with each ground-truth event
        - 'iou' or 'intersection over union': match the predicted event with maximum intersection-over-union
        - 'onset' or 'onset difference': match the predicted event with least onset difference
        - 'offset' or 'offset difference': match the predicted event with least offset difference
        - 'window' or 'window based': match the predicted event within a specified onset- and offset-latency window
        - 'l2' or 'l2 timing': match the predicted event with minimum timing l2 norm
        - 'other', 'generic', or 'all': match the predicted event using multiple criteria
    :param ignore_events: event-labels to ignore during the matching process, default is None.
    :param allow_xmatch: if True, allows cross-matching between detectors/raters, default is False.

    :keyword min_overlap: minimum overlap required for 'first', 'last', 'max', and 'longest overlap' matching; default 0.
    :keyword min_iou: minimum intersection-over-union required for 'iou' matching; default 0.
    :keyword max_onset_difference: maximum onset difference (ms) allowed for 'onset' or 'window' matching;
        default is infinity, i.e. unbounded.
    :keyword max_offset_difference: maximum offset difference (ms) allowed for 'offset' or 'window' matching;
        default is infinity, i.e. unbounded.
    :keyword max_l2: maximum l2 norm allowed for 'l2' matching; default is infinity, i.e. unbounded.

    :return: a dictionary matching each ground-truth event to event(s) from the predictions.
    """
    ignored = {parse_label(e, safe=False) for e in ignore_events} if ignore_events else set()
    normalized = match_by.lower().replace("_", " ").replace("-", " ").strip()
    allow_xmatch = allow_xmatch or kwargs.pop("allow_cross_match", False)
    ground_truth = [e for e in ground_truth if e.label not in ignored]
    prediction = [e for e in prediction if e.label not in ignored]
    if normalized in {"first", "first overlap"}:
        min_overlap = kwargs.pop("min_overlap", 0)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.first_overlap(
            ground_truth, prediction, min_overlap=min_overlap, allow_cross_matching=allow_xmatch
        )
    if normalized in {"last", "last overlap"}:
        min_overlap = kwargs.pop("min_overlap", 0)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.last_overlap(
            ground_truth, prediction, min_overlap=min_overlap, allow_cross_matching=allow_xmatch
        )
    if normalized in {"max", "max overlap"}:
        min_overlap = kwargs.pop("min_overlap", 0)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.max_overlap(
            ground_truth, prediction, min_overlap=min_overlap, allow_cross_matching=allow_xmatch
        )
    if normalized in {"longest overlap", "longest overlapping", "longest overlapping event"}:
        min_overlap = kwargs.pop("min_overlap", 0)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.longest_overlapping_event(
            ground_truth, prediction, min_overlap=min_overlap, allow_cross_matching=allow_xmatch
        )
    if normalized in {"iou", "intersection over union"}:
        min_iou = kwargs.pop("min_iou", 0)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.iou(
            ground_truth, prediction, min_iou=min_iou, allow_cross_matching=allow_xmatch
        )
    if normalized in {"onset", "onset difference"}:
        max_onset = kwargs.pop("max_onset_difference", np.inf)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.onset_difference(
            ground_truth, prediction, max_onset_difference=max_onset, allow_cross_matching=allow_xmatch
        )
    if normalized in {"offset", "offset difference"}:
        max_offset = kwargs.pop("max_offset_difference", np.inf)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.offset_difference(
            ground_truth, prediction, max_offset_difference=max_offset, allow_cross_matching=allow_xmatch
        )
    if normalized in {"window", "window based"}:
        max_onset = kwargs.pop("max_onset_difference", np.inf)
        max_offset = kwargs.pop("max_offset_difference", np.inf)
        reduction = kwargs.pop("reduction", "onset difference")
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.window_based(
            ground_truth,
            prediction,
            max_onset_difference=max_onset,
            max_offset_difference=max_offset,
            allow_cross_matching=allow_xmatch,
            reduction=reduction,
        )
    if normalized in {"l2", "l2 timing", "timing l2", "l2 timing offset"}:
        max_l2 = kwargs.pop("max_l2", np.inf)
        _ensure_no_extra_kwargs(kwargs, match_by)
        return EventMatcher.l2_timing(
            ground_truth, prediction, max_l2=max_l2, allow_cross_matching=allow_xmatch
        )
    if normalized in {"generic", "generic matching", "other", "all"}:
        allowed_generic = {
            "min_overlap", "min_iou", "max_l2_timing_offset",
            "max_onset_difference", "max_offset_difference", "reduction",
        }
        extra = set(kwargs) - allowed_generic
        if extra:
            raise ValueError(f"Unsupported keyword argument(s) for match_by={match_by!r}: {sorted(extra)}")
        return EventMatcher.generic_matching(ground_truth, prediction, allow_cross_matching=allow_xmatch, **kwargs)
    raise ValueError(f"Unknown matching criteria: {match_by!r}")


def match_multiple(
        ground_truth: EventSequenceType,
        predictions: Dict[str, EventSequenceType],
        match_by: str,
        ignore_events: Optional[Collection[UnparsedEventLabelType]] = None,
        allow_xmatch: bool = False,
        verbose: bool = False,
        **kwargs,
) -> Dict[str, EventMatchesType]:
    """
    Matched between each of the predicted event sequences and the ground-truth event sequence, using the specified
    matching criteria and ignoring specified event-labels. Matching can be one-to-one or one-to-many depending on the
    matching criteria and the specified parameters. If `verbose` is True, a progress bar tracks the matching process for
    predicted sequences.
    Returns a dictionary mapping prediction names to their respective matching results.
    See the `match` function for more details on the matching criteria and parameters.
    """
    matches = {}
    for name, pred in tqdm(predictions.items(), desc="Matching", disable=not verbose):
        matches[name] = match(
            ground_truth, pred, match_by, ignore_events=ignore_events, allow_xmatch=allow_xmatch, **kwargs
        )
    return matches

