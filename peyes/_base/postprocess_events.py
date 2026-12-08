from typing import Optional

import numpy as np
import pandas as pd

from peyes._utils.event_utils import events_to_sample_spans
from peyes._DataModels.Event import BaseEvent, EventSequenceType
from peyes._DataModels.EventLabelEnum import EventLabelEnum, EventLabelSequenceType


def summarize_events(
        events: EventSequenceType,
) -> pd.DataFrame:
    """
    Converts the given events to a DataFrame, where each row is an event and columns are event features.
    An empty input returns an empty frame carrying the full schema, not a column-less one.
    """
    if len(events) == 0:
        return pd.DataFrame(columns=BaseEvent.summary_columns())
    summaries = [e.summary() for e in events]
    return pd.DataFrame(summaries)


def events_to_labels(
        events: EventSequenceType, sampling_rate: float, min_num_samples=None,
        t_start: Optional[float] = None, t_end: Optional[float] = None,
) -> EventLabelSequenceType:
    """
    Converts the given events to a sequence of labels, where each event is mapped to a sequence of labels with length
    matching the number of samples in the event's duration (rounded up to the nearest integer).
    Samples with no event are labeled as `EventLabelEnum.UNDEFINED`.

    :param events: array-like of Event objects
    :param sampling_rate: the sampling rate of the output labels
    :param min_num_samples: the minimal number of samples in the output sequence. If None, the number of samples is
        determined by the total duration of the provided events.
    :param t_start: the recording's true start time (same time units/origin as each event's `start_time`), used to
        anchor sample 0 of the output (C-27). If None (default), sample 0 anchors to the earliest event's own
        start time instead, same as before this parameter existed - a caller who needs the output aligned to the
        full recording's timeline (e.g. a leading gap before the first event) must pass it explicitly.
    :param t_end: the recording's true end time (same time units/origin as each event's `end_time`), used to
        extend the output through a trailing gap after the last event (C-27). If None (default), the output ends
        at the latest event's own end time instead, same as before this parameter existed.

    :return: array of label values (integers matching `EventLabelEnum`), one per sample

    :raises ValueError: if `events` is empty, if `t_start` is after the earliest event's start time, or if
        `t_end` is before the latest event's end time - either would truncate real event data (some event's
        samples would land outside the output array) rather than just padding around it, so both raise instead
        of silently dropping labels
    """
    num_samples, spans = events_to_sample_spans(events, sampling_rate, min_num_samples, t_start, t_end)
    out = np.full(num_samples, EventLabelEnum.UNDEFINED, dtype=int)
    for e, (start_sample, end_sample) in zip(events, spans):
        out[start_sample:end_sample + 1] = e.label
    return out
