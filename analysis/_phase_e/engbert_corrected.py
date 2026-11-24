import numpy as np

from peyes._DataModels.Detector import EngbertDetector


class CorrectedEngbertDetector(EngbertDetector):
    """
    `EngbertDetector` with its axial-velocity formula corrected to match the algorithm as actually published by
    Engbert & Kliegl (2003), confirmed identical across three independent reference implementations (MATLAB
    `eye-eeg`'s `internal/vecvel.m`, `lschwetlick/EngbertMicrosaccadeToolbox`, `odedwer/EyelinkProcessor`):
        v[n] = sr/6 * (x[n+2] + x[n+1] - x[n-1] - x[n-2])
    i.e. a fixed +-2-sample window normalized by 6 - not `EngbertDetector`'s generic (and, per code review D-16,
    incorrect) +-half_ws-sample window normalized by `window_size`. None of the reference implementations
    parametrize this by an arbitrary window size, so this override doesn't either; `deriv_window_size` is
    inherited unused by the velocity computation itself, kept only so this detector reports the same
    hyperparameter value as `EngbertDetector` for side-by-side comparison.

    Diagnostic-only, for Phase E impact analysis (see analysis/_phase_e/) - not registered in
    `peyes.create_detector`'s factory and not a replacement for the shipped `EngbertDetector`.
    """

    @staticmethod
    def _axial_velocities_px(arr: np.ndarray, sr: float, window_size: int) -> np.ndarray:
        assert sr > 0 and np.isfinite(sr), "Sampling rate must be a positive finite number"
        velocities = np.full_like(arr, np.nan, dtype=float)
        if len(arr) > 4:
            velocities[2:-2] = (sr / 6.0) * (arr[4:] + arr[3:-1] - arr[1:-3] - arr[:-4])
        return velocities
