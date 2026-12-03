from typing import Dict, Union, Optional

import numpy as np
from tqdm import tqdm
import sklearn.metrics as met

from peyes._DataModels.EventLabelEnum import EventLabelEnum, EventLabelSequenceType
from peyes._DataModels.UnparsedEventLabel import UnparsedEventLabelType, UnparsedEventLabelSequenceType

import peyes._utils.constants as cnst
from peyes._utils.event_utils import parse_label
from peyes._utils.metric_utils import normalized_levenshtein_distance as _nld
from peyes._utils.metric_utils import dprime_and_criterion as _dprime_and_criterion

_GLOBAL_METRICS = frozenset({
    cnst.ACCURACY_STR, cnst.BALANCED_ACCURACY_STR, cnst.COHENS_KAPPA_STR, cnst.MCC_STR, cnst.COMPLEMENT_NLD_STR,
})
_SDT_METRICS = frozenset({
    cnst.RECALL_STR, cnst.PRECISION_STR, cnst.F1_STR, cnst.D_PRIME_STR, cnst.CRITERION_STR
})
_METRIC_ALIASES = {
    "d'": cnst.D_PRIME_STR,
    "dprime": cnst.D_PRIME_STR,
    "mathew's_correlation": cnst.MCC_STR,
    "cohen_kappa": cnst.COHENS_KAPPA_STR,
    "1_nld": cnst.COMPLEMENT_NLD_STR,
}


def calculate(
        ground_truth: UnparsedEventLabelSequenceType,
        prediction: UnparsedEventLabelSequenceType,
        *metrics: str,
        pos_labels: Optional[Union[UnparsedEventLabelType, UnparsedEventLabelSequenceType]] = None,
        verbose: bool = False,
        **kwargs,
) -> Dict[str, float]:
    """
    Calculate the specified metrics between the ground truth and prediction sequences.
    :param ground_truth: sequence of ground truth labels
    :param prediction: sequence of predicted labels
    :param metrics: the metrics to calculate. Supported metrics are:
        - "accuracy"
        - "balanced_accuracy"
        - "cohen's_kappa"
        - "mcc" - mathew's correlation coefficient
        - "complement_nld" - computed the complement to normalized Levenshtein distance (1 - WER)
        - "recall"
        - "precision"
        - "f1"
        - "d_prime" or "d'"
        - "criterion"
    :param pos_labels: the positive labels to consider for recall, precision, f1-score, d-prime, and criterion.
        When multiple labels are passed, recall/precision/f1 combine per-label scores via `average`, whereas
        d-prime and criterion pool `pos_labels` into a single binary positive class.
    :param verbose: if True, display a progress bar

    :keyword average: the averaging strategy for recall, precision, and f1-score. default is "weighted"
    :keyword correction: the correction strategy for d-prime and criterion. default is "loglinear"
        See information on correction methods at https://stats.stackexchange.com/a/134802/288290.
        See implementation details at https://lindeloev.net/calculating-d-in-python-and-php/.

    :return: a dictionary mapping each requested metric name to its calculated value
    """
    # M-11: no longer blanket-suppresses all UserWarnings - that hid sklearn's "ill-defined metric" warnings
    # (e.g. from matthews_corrcoef/cohen_kappa_score in degenerate cases) along with whatever this was
    # originally meant to silence. recall/precision/f1 already suppress their own zero-division warning by
    # passing an explicit `zero_division=np.nan` below, so they're unaffected either way.
    if len(ground_truth) != len(prediction):
        raise ValueError("Ground Truth and Prediction must have the same length.")
    ground_truth = [parse_label(label) for label in ground_truth]
    prediction = [parse_label(label) for label in prediction]
    results: Dict[str, float] = {}
    for metric in tqdm(metrics, desc="Calculating Metrics", disable=not verbose):
        metric_lower = metric.lower().strip().replace(" ", "_").replace("-", "_").removesuffix("_score")
        metric_lower = _METRIC_ALIASES.get(metric_lower, metric_lower)
        if metric_lower in _GLOBAL_METRICS:
            results[metric] = _calculate_global_metrics(ground_truth, prediction, metric_lower)
        elif metric_lower in _SDT_METRICS:
            raw_avg = kwargs.get("average", "weighted")
            average = "weighted" if raw_avg is None else raw_avg.lower().strip()
            raw_corr = kwargs.get("correction", "loglinear")
            correction = None if raw_corr is None else raw_corr.lower().strip()
            results[metric] = _calculate_sdt_metrics(
                ground_truth, prediction, metric_lower, pos_labels, average, correction
            )
        else:
            raise NotImplementedError(f"Unknown metric:\t{metric}")
    return results


def _calculate_global_metrics(
        ground_truth: EventLabelSequenceType,
        prediction: EventLabelSequenceType,
        metric: str,
) -> float:
    if metric == cnst.ACCURACY_STR:
        return met.accuracy_score(ground_truth, prediction)
    if metric == cnst.BALANCED_ACCURACY_STR:
        return met.balanced_accuracy_score(ground_truth, prediction)
    if metric == cnst.MCC_STR:
        return met.matthews_corrcoef(ground_truth, prediction)
    if metric == cnst.COHENS_KAPPA_STR:
        return met.cohen_kappa_score(ground_truth, prediction)
    if metric == cnst.COMPLEMENT_NLD_STR:
        nld = _nld(ground_truth, prediction)
        return 1 - nld
    raise NotImplementedError(f"Unknown metric:\t{metric}")


def _calculate_sdt_metrics(
        ground_truth: EventLabelSequenceType,
        prediction: EventLabelSequenceType,
        metric: str,
        pos_labels: Optional[Union[UnparsedEventLabelType, UnparsedEventLabelSequenceType]] = None,
        average: str = "weighted",
        correction: Optional[str] = "loglinear",
) -> float:
    average = "weighted" if average is None else average.lower().strip()
    is_sdt_metric = metric in {cnst.D_PRIME_STR, cnst.CRITERION_STR}
    if is_sdt_metric and pos_labels is None:
        # M-7: unlike recall/precision/f1 (which treat `None` as "all labels" without issue), d-prime/criterion
        # need a real positive/negative split - `None` collapses `n` to 0 and every SDT rate to NaN, silently.
        raise ValueError("`pos_labels` is required for dprime/criterion: there is no meaningful default positive class.")
    if pos_labels is None:
        pos_labels = [l for l in EventLabelEnum]
    elif isinstance(pos_labels, UnparsedEventLabelType):
        pos_labels = [parse_label(pos_labels)]
    else:
        pos_labels = [parse_label(l) for l in pos_labels]
    if metric == cnst.RECALL_STR:
        return met.recall_score(ground_truth, prediction, labels=pos_labels, average=average, zero_division=np.nan)
    if metric == cnst.PRECISION_STR:
        return met.precision_score(ground_truth, prediction, labels=pos_labels, average=average, zero_division=np.nan)
    if metric == cnst.F1_STR:
        return met.f1_score(ground_truth, prediction, labels=pos_labels, average=average, zero_division=np.nan)
    if is_sdt_metric:
        p = np.sum([1 for label in ground_truth if label in pos_labels])
        n = len(ground_truth) - p
        pp = np.sum([1 for label in prediction if label in pos_labels])
        # M-6: match `pp`'s set-membership definition of "positive" rather than requiring exact label
        # equality, so `fp = pp - tp` means what it says (predicted-positive samples that weren't a hit).
        tp = np.sum([1 for gt, pred in zip(ground_truth, prediction) if pred in pos_labels and gt in pos_labels])
        dprime, crit = _dprime_and_criterion(p, n, pp, tp, correction)
        return dprime if metric == cnst.D_PRIME_STR else crit
    raise NotImplementedError(f"Unknown metric:\t{metric}")
