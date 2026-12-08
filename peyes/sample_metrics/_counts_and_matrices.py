from typing import Optional

import pandas as pd
import sklearn.metrics as met

from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._DataModels.UnparsedEventLabel import UnparsedEventLabelSequenceType

from peyes._utils.event_utils import parse_label as _parse_label
from peyes._utils.metric_utils import transition_matrix as _transition_matrix

_GROUND_TRUTH_STR = "Ground Truth"
_PREDICTION_STR = "Prediction"


def _reindex_to_all_labels(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Pads a transition matrix out to every EventLabelEnum, so matrices built from different sequences share a
    shape and can be compared, stacked or subtracted. Missing transitions are 0 (or NaN for an all-zero row
    that has been row-normalised).
    """
    labels = list(EventLabelEnum)
    return matrix.reindex(index=labels, columns=labels, fill_value=0)


def label_counts(
        seq: UnparsedEventLabelSequenceType
) -> pd.Series:
    """
    Counts the occurrences of each event-label in the given sequence.
    Returns a pandas Series mapping each event-label to its count.
    """
    if seq is None:
        return pd.Series({l: 0 for l in EventLabelEnum})
    seq = [_parse_label(l) for l in seq]
    counts = pd.Series(seq).value_counts()
    return counts.reindex([l for l in EventLabelEnum], fill_value=0)


def transition_matrix(
        seq: UnparsedEventLabelSequenceType,
        normalize_rows: bool = False
) -> pd.DataFrame:
    """
    Calculates the transition matrix from a sequence of event-labels and returns a DataFrame where rows indicate the
    origin label and columns indicate the destination label. If `normalize_rows` is True, the matrix will be normalized
    by the sum of each row, i.e. contains transition **probabilities** and not **counts**.

    Returns a DataFrame where rows indicate the origin label and columns indicate the destination label.
    """
    seq = [_parse_label(l) for l in seq]
    matrix = _reindex_to_all_labels(_transition_matrix(seq, normalize_rows=False))
    if normalize_rows:
        matrix = matrix.div(matrix.sum(axis=1), axis=0)
    return matrix


def confusion_matrix(
        ground_truth: UnparsedEventLabelSequenceType,
        prediction: UnparsedEventLabelSequenceType,
        labels: Optional[UnparsedEventLabelSequenceType] = None,
) -> pd.DataFrame:
    """
    Calculates the confusion matrix from the given ground-truth and predicted event-labels.
    If `labels` is not None, the matrix will be restricted to the given labels; otherwise it will contain all unique labels.
    """
    ground_truth = [_parse_label(l) for l in ground_truth]
    prediction = [_parse_label(l) for l in prediction]
    if labels is None:
        labels = list(EventLabelEnum)
    else:
        # sort by EventLabelEnum's own order rather than `list(set(...))` (unstable) or insertion order
        # (varies with the caller's argument order) - so matrices from different calls stay comparable (M-9)
        requested = set(_parse_label(l) for l in labels)
        labels = [l for l in EventLabelEnum if l in requested]
    conf = met.confusion_matrix(ground_truth, prediction, labels=labels)
    df = pd.DataFrame(conf, index=labels, columns=labels)
    df.index.name = _GROUND_TRUTH_STR
    df.columns.name = _PREDICTION_STR
    return df
