import numpy as np


class UnsupportedSamplingRateError(ValueError):
    """ A detector's durations give an unusable sample count at the data's sampling rate (raised by `detect()`). """


class TrialEdgeNaNError(ValueError):
    """
    A Savitzky-Golay filter met missing (NaN) samples, e.g. a blink, within a trial's first or last window. Newer
    scipy versions refuse to fit the edge there (scipy 1.11 silently returned NaN).
    See https://github.com/huji-hcnl/pEYES/issues/35
    """


def raise_if_edge_nan(err: ValueError, detector: str, x: np.ndarray, y: np.ndarray, window: int) -> None:
    """
    Raises TrialEdgeNaNError (from `err`) if `err` is scipy's non-finite-input error and a NaN lies within the
    first or last `window` samples of `x` or `y`; otherwise returns, so the caller re-raises the original error.
    """
    if "must not contain infs or NaNs" not in str(err):
        return
    is_nan = np.isnan(x) | np.isnan(y)
    head, tail = int(is_nan[:window].sum()), int(is_nan[-window:].sum())
    if head + tail == 0:
        return
    raise TrialEdgeNaNError(
        f"{detector}: the {window}-sample Savitzky-Golay window cannot be fitted at the trial's "
        f"{'start' if head else 'end'}: it holds {head + tail} missing (NaN) samples, e.g. a blink, within the first/"
        f"last {window} samples. No missing sample may lie within the first or last {window} samples of a trial "
        f"under this scipy version: trim the trial accordingly. "
        f"See https://github.com/huji-hcnl/pEYES/issues/35"
    ) from err
