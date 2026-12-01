import numpy as np

import peyes._utils.constants as cnst
import peyes._DataModels.config as cnfg
from peyes._utils.pixel_utils import calculate_pixel_size as calc_ps
from peyes._utils.event_utils import parse_label
from peyes._DataModels.UnparsedEventLabel import UnparsedEventLabelType


def set_viewer_distance(distance_cm: float) -> None:
    """ Sets the default viewer distance (in centimeters). """
    if not np.isfinite(distance_cm) or distance_cm <= 0:
        raise ValueError("Viewer distance must be a positive finite number")
    cnfg.VIEWER_DISTANCE = distance_cm


def set_screen_monitor(
        width_cm: float = None, height_cm: float = None, width_px: int = None, height_px: int = None,
) -> None:
    """
    Sets the default screen monitor configuration: width and height in centimeters, and resolution in pixels.
    Then, calculates the default pixel size based on the provided dimensions and resolution.
    """
    new_width_cm = cnfg.SCREEN_MONITOR[cnst.WIDTH_STR] if width_cm is None else width_cm
    new_height_cm = cnfg.SCREEN_MONITOR[cnst.HEIGHT_STR] if height_cm is None else height_cm
    cur_w_px, cur_h_px = cnfg.SCREEN_MONITOR[cnst.RESOLUTION_STR]
    new_w_px = cur_w_px if width_px is None else width_px
    new_h_px = cur_h_px if height_px is None else height_px
    if not np.isfinite(new_width_cm) or new_width_cm <= 0:
        raise ValueError("Screen width (cm) must be a positive finite number")
    if not np.isfinite(new_height_cm) or new_height_cm <= 0:
        raise ValueError("Screen height (cm) must be a positive finite number")
    if not np.isfinite(new_w_px) or not np.isfinite(new_h_px) or new_w_px <= 0 or new_h_px <= 0:
        raise ValueError("Screen resolution (px) must be positive finite numbers")
    cnfg.SCREEN_MONITOR[cnst.WIDTH_STR] = new_width_cm
    cnfg.SCREEN_MONITOR[cnst.HEIGHT_STR] = new_height_cm
    cnfg.SCREEN_MONITOR[cnst.RESOLUTION_STR] = (new_w_px, new_h_px)
    cnfg.SCREEN_MONITOR[cnst.PIXEL_SIZE_STR] = calc_ps(
        cnfg.SCREEN_MONITOR[cnst.WIDTH_STR],
        cnfg.SCREEN_MONITOR[cnst.HEIGHT_STR],
        cnfg.SCREEN_MONITOR[cnst.RESOLUTION_STR],
    )


def set_event_configurations(
        event_type: UnparsedEventLabelType,
        min_duration: float = None,
        max_duration: float = None,
        hex_color: str = None,
        min_velocity: float = None,
        max_velocity: float = None,
        min_acceleration: float = None,
        max_acceleration: float = None,
) -> None:
    """
    Sets the event-type's default configuration:
    - minimum/maximum duration (in milliseconds)
    - minimum/maximum peak velocity (in degrees/second), used for outlier detection
    - minimum/maximum peak acceleration (in degrees/second^2), used for outlier detection
    - plotting color (in hex format)

    Pass `np.nan` for a velocity/acceleration threshold to explicitly disable that specific outlier check.
    """
    label = parse_label(event_type, safe=False)
    current = cnfg.EVENT_MAPPING[label]
    if min_duration is not None and (not np.isfinite(min_duration) or min_duration <= 0):
        raise ValueError("Minimum duration must be a positive finite number")
    if max_duration is not None and (not np.isfinite(max_duration) or max_duration <= 0):
        raise ValueError("Maximum duration must be a positive finite number")
    eff_min_dur = current[cnst.MIN_DURATION_STR] if min_duration is None else min_duration
    eff_max_dur = current[cnst.MAX_DURATION_STR] if max_duration is None else max_duration
    if eff_min_dur > eff_max_dur:
        raise ValueError("Minimum duration cannot exceed maximum duration")

    for key, val in (
        (cnst.MIN_VELOCITY_STR, min_velocity),
        (cnst.MAX_VELOCITY_STR, max_velocity),
        (cnst.MIN_ACCELERATION_STR, min_acceleration),
        (cnst.MAX_ACCELERATION_STR, max_acceleration),
    ):
        if val is not None and (np.isinf(val) or (not np.isnan(val) and val < 0)):
            raise ValueError(f"`{key}` must be a non-negative finite number, or NaN to disable this check")

    eff_min_vel = current.get(cnst.MIN_VELOCITY_STR) if min_velocity is None else min_velocity
    eff_max_vel = current.get(cnst.MAX_VELOCITY_STR) if max_velocity is None else max_velocity
    if (
        eff_min_vel is not None and eff_max_vel is not None
        and not np.isnan(eff_min_vel) and not np.isnan(eff_max_vel)
        and eff_min_vel > eff_max_vel
    ):
        raise ValueError("Minimum velocity cannot exceed maximum velocity")

    eff_min_acc = current.get(cnst.MIN_ACCELERATION_STR) if min_acceleration is None else min_acceleration
    eff_max_acc = current.get(cnst.MAX_ACCELERATION_STR) if max_acceleration is None else max_acceleration
    if (
        eff_min_acc is not None and eff_max_acc is not None
        and not np.isnan(eff_min_acc) and not np.isnan(eff_max_acc)
        and eff_min_acc > eff_max_acc
    ):
        raise ValueError("Minimum acceleration cannot exceed maximum acceleration")

    validated_color = _validate_hex_color(hex_color) if hex_color is not None else None
    if min_duration is not None:
        current[cnst.MIN_DURATION_STR] = min_duration
    if max_duration is not None:
        current[cnst.MAX_DURATION_STR] = max_duration
    if validated_color is not None:
        current[cnst.COLOR_STR] = validated_color
    if min_velocity is not None:
        current[cnst.MIN_VELOCITY_STR] = min_velocity
    if max_velocity is not None:
        current[cnst.MAX_VELOCITY_STR] = max_velocity
    if min_acceleration is not None:
        current[cnst.MIN_ACCELERATION_STR] = min_acceleration
    if max_acceleration is not None:
        current[cnst.MAX_ACCELERATION_STR] = max_acceleration


def _set_outlier_threshold(event_type: UnparsedEventLabelType, key: str, value: float) -> None:
    """ Sets a min/max velocity or acceleration outlier threshold for the specified event type. `np.nan` disables
    that specific check (a missing/None/NaN threshold is a no-op in `BaseEvent.get_outlier_reasons`). """
    if np.isinf(value) or (not np.isnan(value) and value < 0):
        raise ValueError(f"`{key}` must be a non-negative finite number, or NaN to disable this check")
    label = parse_label(event_type, safe=False)
    cnfg.EVENT_MAPPING[label][key] = value


def _set_min_duration(event_type: UnparsedEventLabelType, duration: float) -> None:
    """ Sets the minimum duration (in milliseconds) for the specified event type. """
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Minimum duration must be a positive finite number")
    label = parse_label(event_type, safe=False)
    cnfg.EVENT_MAPPING[label][cnst.MIN_DURATION_STR] = duration


def _set_max_duration(event_type: UnparsedEventLabelType, duration: float) -> None:
    """ Sets the maximum duration (in milliseconds) for the specified event type. """
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Maximum duration must be a positive finite number")
    label = parse_label(event_type, safe=False)
    cnfg.EVENT_MAPPING[label][cnst.MAX_DURATION_STR] = duration


def _validate_hex_color(hex_color: str) -> str:
    assertion_message = "Color must be a valid hex string."
    if not isinstance(hex_color, str):
        raise ValueError(assertion_message)
    if len(hex_color) == 7:
        if hex_color[0] != "#" or not all(c in "0123456789abcdefABCDEF" for c in hex_color[1:]):
            raise ValueError(assertion_message)
        return hex_color
    if len(hex_color) == 6:
        if not all(c in "0123456789abcdefABCDEF" for c in hex_color):
            raise ValueError(assertion_message)
        return "#" + hex_color
    raise ValueError(assertion_message)


def set_event_color(event_type: UnparsedEventLabelType, hex_color: str) -> None:
    """ Sets the color (in hex format) for the specified event type. """
    hex_color = _validate_hex_color(hex_color)
    label = parse_label(event_type, safe=False)
    cnfg.EVENT_MAPPING[label][cnst.COLOR_STR] = hex_color

