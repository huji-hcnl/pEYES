"""
Verifies CorrectedEngbertDetector's velocity formula before it's trusted for any large-scale comparison
(analysis/_phase_e/engbert_formula_impact.py). Diagnostic-only code (see engbert_corrected.py's docstring) -
scoped to analysis/, not part of the `tests/` suite that covers the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_engbert_corrected
"""
import unittest

import numpy as np

from analysis._phase_e.engbert_corrected import CorrectedEngbertDetector


def _odedwer_reference_velocity_1d(arr: np.ndarray, sf: float) -> np.ndarray:
    """
    Transcribed (single-axis) from odedwer/EyelinkProcessor's SaccadeDetectors.py::_get_velocities - one of
    three independent reference implementations confirming Engbert & Kliegl (2003)'s true formula (code review
    D-16). Kept standalone here rather than imported, since the reference lives outside this repo; used only to
    cross-check CorrectedEngbertDetector against an independent transcription of the same formula.

    Deliberately NOT expected to match at indices 2 and -2: this reference special-cases those two samples with
    a cruder +-1 formula, whereas CorrectedEngbertDetector applies the same +-2/6 formula everywhere it's
    computable (pEYES's own NaN-only-at-the-true-edges convention - see engbert_corrected.py).
    """
    velocities = np.zeros_like(arr, dtype=float)
    velocities[3:-2] = (sf / 6.0) * (arr[5:] + arr[4:-1] - arr[2:-3] - arr[1:-4])
    velocities[2] = (sf / 2.0) * (arr[3] - arr[1])
    velocities[-2] = (sf / 2.0) * (arr[-1] - arr[3])
    return velocities


class TestCorrectedEngbertDetector(unittest.TestCase):

    def test_axial_velocities_matches_hand_computed_values(self):
        arr = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0])
        velocities = CorrectedEngbertDetector._axial_velocities_px(arr, sr=500.0, window_size=5)
        self.assertTrue(np.isnan(velocities[0]))
        self.assertTrue(np.isnan(velocities[1]))
        self.assertTrue(np.isnan(velocities[-1]))
        self.assertTrue(np.isnan(velocities[-2]))
        # n=2: x[4]+x[3]-x[1]-x[0] = 10+6-1-0 = 15, v = 500/6*15
        self.assertAlmostEqual(500.0 / 6 * 15, velocities[2])
        # n=3: x[5]+x[4]-x[2]-x[1] = 15+10-3-1 = 21, v = 500/6*21
        self.assertAlmostEqual(500.0 / 6 * 21, velocities[3])
        # n=4: x[6]+x[5]-x[3]-x[2] = 21+15-6-3 = 27, v = 500/6*27
        self.assertAlmostEqual(500.0 / 6 * 27, velocities[4])
        # n=5: x[7]+x[6]-x[4]-x[3] = 28+21-10-6 = 33, v = 500/6*33
        self.assertAlmostEqual(500.0 / 6 * 33, velocities[5])

    def test_window_size_is_unused_by_the_corrected_formula(self):
        # unlike EngbertDetector, the corrected +-2/6 formula isn't parametrized by window_size (see D-16)
        arr = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0])
        v5 = CorrectedEngbertDetector._axial_velocities_px(arr, sr=500.0, window_size=5)
        v9 = CorrectedEngbertDetector._axial_velocities_px(arr, sr=500.0, window_size=9)
        np.testing.assert_array_equal(v5, v9)

    def test_matches_engbert_kliegl_2003_formula_directly(self):
        """ Cross-check against the formula as literally stated in the paper, independent of any reference repo. """
        rng = np.random.default_rng(seed=7)
        arr = rng.normal(size=30)
        sr = 500.0
        velocities = CorrectedEngbertDetector._axial_velocities_px(arr, sr=sr, window_size=5)
        for n in range(2, len(arr) - 2):
            expected = sr / 6.0 * (arr[n + 2] + arr[n + 1] - arr[n - 1] - arr[n - 2])
            self.assertAlmostEqual(expected, velocities[n])

    def test_matches_independent_odedwer_reference_implementation(self):
        rng = np.random.default_rng(seed=42)
        for _ in range(50):
            n = rng.integers(10, 200)
            arr = rng.normal(loc=0.0, scale=100.0, size=n)
            sr = float(rng.choice([250.0, 500.0, 1000.0]))
            mine = CorrectedEngbertDetector._axial_velocities_px(arr, sr=sr, window_size=5)
            theirs = _odedwer_reference_velocity_1d(arr, sr)
            # both use the identical +-2/6 formula only in [3, n-4] (odedwer special-cases indices 2 and -2)
            np.testing.assert_allclose(mine[3:-2], theirs[3:-2], rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
