from typing import Dict

import numpy as np
from tqdm import tqdm

import peyes._utils.constants as cnst
from peyes._DataModels.EventMatcher import OneToOneEventMatchesType


def get_features(
        matches: OneToOneEventMatchesType, *features: str, verbose: bool = False
) -> Dict[str, np.ndarray]:
    """
    Calculates the difference in the specified features within each pair of matched events.
    :param matches: a one-to-one mapping from (subset of) ground truth events to (subset_of) predicted events
    :param features: the features to calculate the difference of. Supported features are:
        - 'onset': the difference in start time of the events, as prediction - ground_truth (ms)
        - 'offset': the difference in end time of the events, as prediction - ground_truth (ms)
        - 'duration': the difference in duration of the events, as prediction - ground_truth (ms)
        - 'amplitude': the difference in amplitude of the events, as prediction - ground_truth (deg)
        - 'azimuth': the angular difference in azimuth of the events, as prediction - ground_truth, wrapped into
            (-180, 180] (deg)
        - 'center_pixel_distance': the distance between the center pixels of the events (px)
        - 'time_overlap': the overlap in time between the events, as a fraction of the ground-truth event's duration
        - 'time_iou': the intersection over union in time between the events
        - 'time_l2': the L2 norm of time differences (onset, offset) between the events
    :param verbose: if True, display a progress bar while calculating the features
    :return: a dictionary mapping each requested feature name to its numpy array of differences
    """
    results: Dict[str, np.ndarray] = {}
    for feat in tqdm(features, desc="Match Features", disable=not verbose):
        results[feat] = _get_features_impl(matches, feat)
    return results


def _wrap_angle_deg(diff: float) -> float:
    if np.isnan(diff):
        return np.nan
    return float(180.0 - ((180.0 - diff) % 360.0))


def _get_features_impl(matches: OneToOneEventMatchesType, feature: str,) -> np.ndarray:
    feature_name = feature.lower().strip().replace(" ", "_").replace("-", "_")
    _recognized = {
        "onset", "offset", cnst.DURATION_STR, cnst.AMPLITUDE_STR, cnst.AZIMUTH_STR,
        "center_pixel_distance", "time_overlap", "time_iou", "time_l2",
    }
    if feature_name not in _recognized:
        feature_name = feature_name.removesuffix("s").removesuffix("_difference")
    if feature_name == "onset":
        return np.array([pred.start_time - gt.start_time for gt, pred in matches.items()])
    if feature_name == "offset":
        return np.array([pred.end_time - gt.end_time for gt, pred in matches.items()])
    if feature_name == cnst.DURATION_STR:
        return np.array([pred.duration - gt.duration for gt, pred in matches.items()])
    if feature_name == cnst.AMPLITUDE_STR:
        return np.array([pred.amplitude - gt.amplitude for gt, pred in matches.items()])
    if feature_name == cnst.AZIMUTH_STR:
        return np.array([_wrap_angle_deg(pred.azimuth - gt.azimuth) for gt, pred in matches.items()])
    if feature_name == "center_pixel_distance":
        return np.array([gt.center_distance(pred) for gt, pred in matches.items()])
    if feature_name == "time_overlap":
        return np.array([gt.time_overlap(pred) for gt, pred in matches.items()])
    if feature_name == "time_iou":
        return np.array([gt.time_iou(pred) for gt, pred in matches.items()])
    if feature_name == "time_l2":
        return np.array([gt.time_l2(pred) for gt, pred in matches.items()])
    raise ValueError(f"Unknown feature: {feature}")
