"""
Deterministically builds `synthetic_slice.pkl`: a 100% synthetic 3-trial, 500 Hz eye-tracking dataset
containing noisy fixations, minimum-jerk saccades, damped post-saccadic oscillations (PSOs), smooth-pursuit
ramps, blinks, and two synthetic human annotators (`RA` and `MN`).

Contains zero real subject recordings and zero third-party/GPL data.

Run under the floor-pinned dependency versions declared in `pyproject.toml` so the resulting pickle uses
NumPy 1.26 / Pandas 2.2 serialization compatible across all supported versions:

    PYTHONPATH=. python tests/regression_tests/fixtures/build_fixture.py
"""
import os
from typing import List, Tuple

import numpy as np
import pandas as pd

import peyes

_OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_slice.pkl")
_SR_HZ = 500.0
_DT_MS = 1000.0 / _SR_HZ
_VIEWER_DISTANCE_CM = 67.0
_PIXEL_SIZE_CM = 0.0375  # ~31.2 px/deg at 67 cm


def _min_jerk_profile(n: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, n)
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def _add_pso(x: np.ndarray, y: np.ndarray, start: int, length: int, dx: float, dy: float) -> None:
    t_sec = np.arange(length, dtype=float) / _SR_HZ
    norm = max(np.hypot(dx, dy), 1.0)
    ux, uy = dx / norm, dy / norm
    osc = 14.0 * np.exp(-t_sec / 0.010) * np.sin(2.0 * np.pi * 65.0 * t_sec)
    x[start:start + length] += ux * osc
    y[start:start + length] += uy * osc


def _shift_annotations(base_labels: np.ndarray, shift_saccade_onset: int = 1, pso_to_fix: bool = False) -> np.ndarray:
    out = base_labels.copy()
    sac_lbl = int(peyes.parse_label("saccade"))
    pso_lbl = int(peyes.parse_label("pso"))
    fix_lbl = int(peyes.parse_label("fixation"))
    if shift_saccade_onset > 0:
        for idx in range(1, len(out) - shift_saccade_onset):
            if out[idx] == sac_lbl and out[idx - 1] == fix_lbl:
                out[idx:idx + shift_saccade_onset] = fix_lbl
    if pso_to_fix:
        out[out == pso_lbl] = fix_lbl
    return out


def _build_trial(
    trial_id: int,
    segments: List[Tuple[str, int, Tuple[float, float], Tuple[float, float]]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    total_n = sum(seg[1] for seg in segments)
    t = np.arange(total_n, dtype=float) * _DT_MS
    x = np.zeros(total_n, dtype=float)
    y = np.zeros(total_n, dtype=float)
    pupil = 3.5 + 0.05 * np.sin(2.0 * np.pi * t / 1200.0)
    ra = np.zeros(total_n, dtype=int)

    cursor = 0
    last_sac_delta = (1.0, 0.0)
    for kind, length, p0, p1 in segments:
        sl = slice(cursor, cursor + length)
        if kind == "fixation":
            x[sl] = p0[0]
            y[sl] = p0[1]
            ra[sl] = int(peyes.parse_label("fixation"))
        elif kind == "saccade":
            prof = _min_jerk_profile(length)
            x[sl] = p0[0] + (p1[0] - p0[0]) * prof
            y[sl] = p0[1] + (p1[1] - p0[1]) * prof
            ra[sl] = int(peyes.parse_label("saccade"))
            last_sac_delta = (p1[0] - p0[0], p1[1] - p0[1])
        elif kind == "pso":
            x[sl] = p0[0]
            y[sl] = p0[1]
            _add_pso(x, y, cursor, length, last_sac_delta[0], last_sac_delta[1])
            ra[sl] = int(peyes.parse_label("pso"))
        elif kind == "pursuit":
            u = np.linspace(0.0, 1.0, length)
            x[sl] = p0[0] + (p1[0] - p0[0]) * u
            y[sl] = p0[1] + (p1[1] - p0[1]) * u
            ra[sl] = int(peyes.parse_label("smooth_pursuit"))
        elif kind == "blink":
            x[sl] = np.nan
            y[sl] = np.nan
            pupil[sl] = np.nan
            ra[sl] = int(peyes.parse_label("blink"))
        else:
            raise ValueError(f"Unknown segment kind: {kind}")
        cursor += length

    finite_mask = np.isfinite(x)
    jitter_x = rng.normal(0.0, 0.75, size=total_n)
    jitter_y = rng.normal(0.0, 0.75, size=total_n)
    drift_x = np.cumsum(rng.normal(0.0, 0.06, size=total_n))
    drift_y = np.cumsum(rng.normal(0.0, 0.06, size=total_n))
    x[finite_mask] += jitter_x[finite_mask] + drift_x[finite_mask]
    y[finite_mask] += jitter_y[finite_mask] + drift_y[finite_mask]

    mn = _shift_annotations(ra, shift_saccade_onset=1, pso_to_fix=(trial_id == 3))
    return pd.DataFrame({
        peyes.constants.TRIAL_ID_STR: np.full(total_n, trial_id, dtype=np.int64),
        peyes.constants.T: t,
        peyes.constants.X: x,
        peyes.constants.Y: y,
        peyes.constants.PUPIL: pupil,
        peyes.constants.VIEWER_DISTANCE_STR: np.full(total_n, _VIEWER_DISTANCE_CM, dtype=float),
        peyes.constants.PIXEL_SIZE_STR: np.full(total_n, _PIXEL_SIZE_CM, dtype=float),
        "RA": ra.astype(np.int64),
        "MN": mn.astype(np.int64),
    })


def build_synthetic_slice() -> pd.DataFrame:
    rng = np.random.default_rng(20260101)
    trial1_segments = [
        ("fixation", 160, (520.0, 480.0), (520.0, 480.0)),
        ("saccade", 22, (520.0, 480.0), (720.0, 485.0)),
        ("pso", 12, (720.0, 485.0), (720.0, 485.0)),
        ("fixation", 170, (720.0, 485.0), (720.0, 485.0)),
        ("blink", 32, (np.nan, np.nan), (np.nan, np.nan)),
        ("fixation", 140, (720.0, 485.0), (720.0, 485.0)),
        ("saccade", 26, (720.0, 485.0), (470.0, 640.0)),
        ("pso", 14, (470.0, 640.0), (470.0, 640.0)),
        ("fixation", 174, (470.0, 640.0), (470.0, 640.0)),
    ]
    trial2_segments = [
        ("fixation", 130, (360.0, 500.0), (360.0, 500.0)),
        ("pursuit", 200, (360.0, 500.0), (590.0, 530.0)),
        ("saccade", 20, (590.0, 530.0), (750.0, 545.0)),
        ("pso", 10, (750.0, 545.0), (750.0, 545.0)),
        ("pursuit", 210, (750.0, 545.0), (980.0, 500.0)),
        ("fixation", 140, (980.0, 500.0), (980.0, 500.0)),
        ("saccade", 24, (980.0, 500.0), (760.0, 320.0)),
        ("fixation", 146, (760.0, 320.0), (760.0, 320.0)),
    ]
    trial3_segments = [
        ("fixation", 130, (820.0, 510.0), (820.0, 510.0)),
        ("saccade", 22, (820.0, 510.0), (610.0, 508.0)),
        ("pso", 11, (610.0, 508.0), (610.0, 508.0)),
        ("fixation", 145, (610.0, 508.0), (610.0, 508.0)),
        ("saccade", 18, (610.0, 508.0), (700.0, 620.0)),
        ("fixation", 135, (700.0, 620.0), (700.0, 620.0)),
        ("saccade", 28, (700.0, 620.0), (420.0, 615.0)),
        ("pso", 12, (420.0, 615.0), (420.0, 615.0)),
        ("fixation", 125, (420.0, 615.0), (420.0, 615.0)),
        ("blink", 38, (np.nan, np.nan), (np.nan, np.nan)),
        ("fixation", 136, (420.0, 615.0), (420.0, 615.0)),
    ]
    trials = [
        _build_trial(1, trial1_segments, rng),
        _build_trial(2, trial2_segments, rng),
        _build_trial(3, trial3_segments, rng),
    ]
    return pd.concat(trials, axis=0, ignore_index=True)


def main() -> None:
    slice_df = build_synthetic_slice()
    slice_df.to_pickle(_OUTPUT_PATH)
    print(f"Saved synthetic slice (shape={slice_df.shape}) to {_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
