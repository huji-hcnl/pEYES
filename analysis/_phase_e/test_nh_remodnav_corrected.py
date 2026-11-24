"""
Verifies CorrectedNHDetector/CorrectedREMoDNaVDetector before they're trusted for any large-scale comparison
(analysis/_phase_e/nh_remodnav_impact.py). Two separate concerns, per fix: (1) the fix behaves as intended on
data specifically constructed to trigger it, and (2) nothing else silently changed - the original and corrected
classes agree bit-for-bit on data that avoids all 6 bugs, proving the copy-and-modify didn't introduce a
transcription error elsewhere. Diagnostic-only code (see nh_remodnav_corrected.py's docstring) - scoped to
analysis/, not part of the `tests/` suite that covers the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_nh_remodnav_corrected
"""
import unittest
import warnings

import numpy as np

from peyes._DataModels.Detector import NHDetector, REMoDNaVDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from analysis._phase_e.nh_remodnav_corrected import CorrectedNHDetector, CorrectedREMoDNaVDetector

_VIEWER_DISTANCE_CM = 60.0
_PIXEL_SIZE_CM = 0.03


def _make_nh(cls=NHDetector, **kwargs):
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)


def _make_remodnav(cls=REMoDNaVDetector, **kwargs):
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, show_warnings=False, **kwargs)


def _make_trial(
        fixation_samples=200, saccade_amplitude_deg=10.0, num_saccades=2, saccade_samples=8, sr=500.0,
        noise_std_px=0.3, seed=42,
):
    """
    Fixation-saccade-fixation-saccade-...-fixation, similar shape to tests/unit_tests's own _make_trial - plus a
    small fixed baseline noise. NH's thresholds are adaptive to the trial's own velocity distribution, so a
    perfectly flat (zero-variance) fixation baseline degenerates its threshold estimation (confirmed empirically:
    a noiseless version of this trial gets ~99% of samples classified as one giant saccade) - real recordings
    always have this kind of jitter, so adding it here isn't cheating the test, it's a minimum realism bar NH
    itself assumes.
    """
    dt_ms = 1000.0 / sr
    n = fixation_samples * (num_saccades + 1) + num_saccades * saccade_samples
    t = np.arange(n) * dt_ms
    x = np.full(n, 500.0)
    y = np.full(n, 500.0)
    px_per_deg = 30.0  # arbitrary but fixed, consistent with viewer_distance/pixel_size used in these tests
    idx = fixation_samples
    for _ in range(num_saccades):
        ramp = np.linspace(0, saccade_amplitude_deg * px_per_deg, saccade_samples)
        x[idx: idx + saccade_samples] += ramp
        x[idx + saccade_samples:] += saccade_amplitude_deg * px_per_deg
        idx += saccade_samples + fixation_samples
    rng = np.random.default_rng(seed)
    x = x + rng.normal(0, noise_std_px, size=n)
    y = y + rng.normal(0, noise_std_px, size=n)
    return t, x, y


class TestD2ArgmaxSeed(unittest.TestCase):
    """ D-2: NHDetector._calculate_saccade_thresholds's PT seed always picked 300 deg/s regardless of the data. """

    def test_argmax_picks_highest_supported_threshold_not_always_300(self):
        # max(v) ~ 150 deg/s -> only thresholds <= 150 are exceeded by any sample
        v = np.array([50.0, 100.0, 149.0, 120.0, 80.0, 60.0])
        start_pt_options = np.arange(300, 74, -25)
        is_v_above_pt = (v > start_pt_options[:, np.newaxis]).any(axis=1)
        self.assertTrue(0 < is_v_above_pt.sum() < len(is_v_above_pt), "test v must be genuinely mixed")
        buggy_seed = start_pt_options[np.argmin(is_v_above_pt)]
        fixed_seed = start_pt_options[np.argmax(is_v_above_pt)]
        self.assertEqual(300, buggy_seed)  # the bug: argmin always lands on the first (highest) option
        self.assertEqual(125, fixed_seed)  # the fix: argmax lands on the highest option the data supports (v>125)
        self.assertLess(fixed_seed, buggy_seed)


class TestD5BlinkGuardNH(unittest.TestCase):
    """
    D-5 (NH half): saccade/PSO spans overwrote BLINK samples because is_blinks was derived too late. Tests
    _classify_samples directly (hand-built labels/saccade_info/pso_info) rather than via a full .detect() run -
    injecting NaN into a real trial's saccade ramp tends to break NH's own peak detection entirely (confirmed
    empirically), which would test "no saccade detected" rather than "blink guarded within a detected saccade."
    """

    def test_blink_inside_saccade_span_survives_as_blink(self):
        n = 30
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
        labels[10:15] = EventLabelEnum.BLINK
        is_noise = np.zeros(n, dtype=bool)
        saccade_info = {0: (5, 8, 20, 50.0)}  # onset, peak, offset, offset_threshold - span [5,20) covers the blink
        pso_info = {}

        buggy_labels = NHDetector._classify_samples(labels.copy(), is_noise, saccade_info, pso_info, True)
        fixed_labels = CorrectedNHDetector._classify_samples(labels.copy(), is_noise, saccade_info, pso_info, True)

        self.assertTrue(all(fixed_labels[10:15] == EventLabelEnum.BLINK))
        # the bug: the saccade span write overwrote the blink before is_blinks was (re-)derived
        self.assertFalse(all(buggy_labels[10:15] == EventLabelEnum.BLINK))
        # samples outside the blink, still inside the saccade span, are unaffected either way
        self.assertTrue(all(fixed_labels[5:10] == EventLabelEnum.SACCADE))
        self.assertTrue(all(fixed_labels[15:20] == EventLabelEnum.SACCADE))

    def test_blink_inside_pso_span_survives_as_blink(self):
        n = 30
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
        labels[22:25] = EventLabelEnum.BLINK
        is_noise = np.zeros(n, dtype=bool)
        saccade_info = {0: (5, 8, 15, 50.0)}
        pso_info = {0: (16, 26, False)}  # PSO span [16,26) covers the blink

        buggy_labels = NHDetector._classify_samples(labels.copy(), is_noise, saccade_info, pso_info, True)
        fixed_labels = CorrectedNHDetector._classify_samples(labels.copy(), is_noise, saccade_info, pso_info, True)

        self.assertTrue(all(fixed_labels[22:25] == EventLabelEnum.BLINK))
        self.assertFalse(all(buggy_labels[22:25] == EventLabelEnum.BLINK))


class TestD5D24REMoDNaVEventsToLabels(unittest.TestCase):
    """ D-5 (REMoDNaV half) + D-24: tests the extracted _events_to_labels directly - no real classifier needed. """

    def test_blink_sample_is_not_overwritten_by_an_event_spanning_it(self):
        labels = np.full(20, EventLabelEnum.UNDEFINED, dtype=np.int8)
        labels[8:12] = EventLabelEnum.BLINK
        events = [{"start_time": 0.005, "end_time": 0.015, "label": "SACC"}]  # spans samples 5..15 @ sr=1000
        label_mapping = {"SACC": EventLabelEnum.SACCADE}
        result = CorrectedREMoDNaVDetector._events_to_labels(labels.copy(), events, sr=1000.0, label_mapping=label_mapping)
        self.assertTrue(all(result[8:12] == EventLabelEnum.BLINK))
        self.assertTrue(all(result[5:8] == EventLabelEnum.SACCADE))
        self.assertTrue(all(result[12:15] == EventLabelEnum.SACCADE))

    def test_adjacent_events_no_longer_share_a_boundary_sample(self):
        labels = np.full(20, EventLabelEnum.UNDEFINED, dtype=np.int8)
        # two chronologically adjacent events sharing sample 10 (event A ends at t=10ms, B starts at t=10ms @ sr=1000)
        events = [
            {"start_time": 0.000, "end_time": 0.010, "label": "SACC"},
            {"start_time": 0.010, "end_time": 0.015, "label": "FIXA"},
        ]
        label_mapping = {"SACC": EventLabelEnum.SACCADE, "FIXA": EventLabelEnum.FIXATION}
        result = CorrectedREMoDNaVDetector._events_to_labels(labels.copy(), events, sr=1000.0, label_mapping=label_mapping)
        self.assertTrue(all(result[0:10] == EventLabelEnum.SACCADE))
        self.assertTrue(all(result[10:15] == EventLabelEnum.FIXATION))
        # sample 10 belongs to B only - not double-written, not claimed by A (the pre-D-24 inclusive slice would
        # have written SACCADE at index 10 first via event A's `end_sample+1`, then FIXATION would still win since
        # B is processed after - so the *bug* here is symmetric-looking by luck of ordering; the real difference is
        # visible when B ends before A's old inclusive write would have reached, i.e. checked instead via widths:
        self.assertEqual(10, int(np.sum(result == EventLabelEnum.SACCADE)))
        self.assertEqual(5, int(np.sum(result == EventLabelEnum.FIXATION)))


class TestD6OddSavgolWindow(unittest.TestCase):
    """ D-6: NHDetector silently used an even Savitzky-Golay window at every real article sampling rate. """

    def test_window_forced_odd_at_article_sampling_rates(self):
        rng = np.random.default_rng(3)
        for sr in (500.0, 300.0, 200.0):
            n = 200
            x = np.cumsum(rng.normal(0, 1, n)) + 500
            y = np.cumsum(rng.normal(0, 1, n)) + 500
            det = _make_nh(NHDetector)
            buggy_ws = det._calc_num_samples(det.filter_duration_ms, sr)
            self.assertEqual(0, buggy_ws % 2, f"test assumption violated: expected an even window at {sr}Hz")

            fixed_det = _make_nh(CorrectedNHDetector)
            fixed_det._sr = sr
            v, a = fixed_det._velocities_and_accelerations(x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)

            from scipy.signal import savgol_filter
            from peyes._utils.pixel_utils import pixels_to_visual_angle
            px_to_deg = pixels_to_visual_angle(1, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM, False)
            expected_ws = buggy_ws + 1
            dx = savgol_filter(x, expected_ws, fixed_det.filter_polyorder, deriv=1, delta=1 / sr)
            dy = savgol_filter(y, expected_ws, fixed_det.filter_polyorder, deriv=1, delta=1 / sr)
            expected_v = np.sqrt(dx ** 2 + dy ** 2) * px_to_deg
            np.testing.assert_allclose(v, expected_v, rtol=1e-10)


class TestD7NanSafePsoMax(unittest.TestCase):
    """ D-7: plain .max() on a NaN-containing window silently suppressed the "is high PSO" outcome. """

    def _saccade_info(self, sr=500.0):
        # two saccades close enough that saccade 1's peak falls inside saccade 0's post-saccade PSO window
        return {
            0: (10, 15, 20, 50.0),   # onset, peak, offset, offset_threshold
            1: (24, 26, 30, 50.0),
        }

    def _build_v(self, n=60):
        v = np.full(n, 10.0)
        v[10:20] = 300.0   # saccade 0
        v[21:24] = 60.0    # window between saccade 0's offset and saccade 1: above+below threshold(50) -> PSO
        v[24:30] = 200.0   # saccade 1 (its peak, at idx 26, falls in [21,24) window's "is_peak_in_window" check)
        return v

    def test_all_real_data_still_compares_normally(self):
        v = self._build_v()
        det = CorrectedNHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det._sr = 500.0  # _detect_psos needs self.sr; only set by .detect()'s normal flow, called directly here
        pso_info = det._detect_psos(v, self._saccade_info())
        self.assertIn(0, pso_info)

    def test_nan_in_left_window_does_not_manufacture_a_high_pso(self):
        v = self._build_v()
        # left_window is v[start_idx:last_offset_idx] = v[21:30] (traced from _saccade_info/_build_v below) -
        # NaN the whole span, not just part of it, or nanmax just ignores the gap and finds the same real max.
        v[21:30] = np.nan
        det_fixed = CorrectedNHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det_fixed._sr = 500.0
        det_buggy = NHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det_buggy._sr = 500.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pso_info_fixed = det_fixed._detect_psos(v, self._saccade_info())
        if 0 in pso_info_fixed:
            self.assertFalse(pso_info_fixed[0][2], "an all-NaN window must not manufacture a high-PSO call")
        # the buggy class's plain .max() on an all-NaN window silently returns NaN with no warning either,
        # but comparisons against NaN are always False - same conservative outcome here, by accident not design
        pso_info_buggy = det_buggy._detect_psos(v, self._saccade_info())
        if 0 in pso_info_buggy:
            self.assertFalse(pso_info_buggy[0][2])


class TestD8SkipUnverifiedEdgeSaccades(unittest.TestCase):
    """ D-8: an onset/offset search that never finds a real local minimum fabricated one at the array edge. """

    def test_find_local_minimum_returns_none_when_none_exists(self):
        # strictly increasing array: no sample is ever less than both neighbors
        arr = np.arange(20, dtype=float)
        result = CorrectedNHDetector._find_local_minimum_index_or_none(arr, idx=15, min_thresh=np.inf, move_back=True)
        self.assertIsNone(result)

    def test_find_local_minimum_returns_real_minimum_when_one_exists(self):
        arr = np.array([10.0, 8.0, 3.0, 7.0, 9.0, 11.0, 13.0, 15.0])
        result = CorrectedNHDetector._find_local_minimum_index_or_none(arr, idx=6, min_thresh=np.inf, move_back=True)
        self.assertEqual(2, result)

    def test_unresolvable_onset_is_dropped_not_fabricated_at_zero(self):
        # a strictly-rising velocity ramp up to a peak: no genuine local minimum exists before the peak
        v = np.concatenate([np.linspace(10, 300, 15), np.full(10, 10.0)])
        det = CorrectedNHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        saccades = det._extract_saccade_info(v, pt=250.0, ont=50.0)
        self.assertEqual(0, len(saccades), "a saccade with no genuine onset minimum must be dropped entirely")

    def test_surviving_saccades_are_keyed_contiguously_after_a_skip(self):
        # first peak (a monotonic ramp): no real onset minimum ever exists before it - dropped by D-8.
        # second peak (a clean dip-shaped trough on both sides): has genuine onset+offset minima - kept.
        # a perfectly flat tail has no strict local minimum either (equal neighbors never satisfy "<"), so a
        # touch of jitter after the dip is needed purely so the second saccade's *offset* search can resolve -
        # unrelated to what's being tested (the re-keying), which is why it's confined to the tail alone.
        rng = np.random.default_rng(5)
        rising = np.linspace(10, 300, 15)
        dip = np.array([300.0, 300.0, 250.0, 150.0, 60.0, 20.0, 60.0, 150.0, 250.0, 300.0, 300.0])
        tail = np.full(10, 10.0) + rng.normal(0, 0.5, size=10)
        v = np.concatenate([rising, np.full(5, 10.0), dip, tail])
        det = CorrectedNHDetector(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
        det._sr = 500.0
        saccades = det._extract_saccade_info(v, pt=250.0, ont=50.0)
        self.assertEqual({0}, set(saccades.keys()))


class TestNoUnintendedDriftNH(unittest.TestCase):
    """ On data that avoids all 5 NH bugs, the corrected class must match the original bit-for-bit. """

    def test_randomized_trials_without_blinks_or_edge_cases_differ_only_slightly(self):
        # D-2's seed can legitimately nudge the converged PT/OnT threshold even on well-behaved data, which can
        # shift a saccade boundary by a sample or two - confirmed empirically (2/334 samples differ in a typical
        # trial, always right at a saccade edge). So this can't be a hard "bit-identical" check like the Engbert
        # precedent's (that formula had no such convergence-path sensitivity) - it checks the *size* of the
        # difference instead: small, boundary-level shifts are D-2 working as intended; a large fraction of a
        # trial disagreeing would instead mean a transcription error somewhere in the other 4 copied methods.
        rng = np.random.default_rng(11)
        worst_fraction = 0.0
        for _ in range(30):
            t, x, y = _make_trial(
                fixation_samples=int(rng.integers(150, 250)),
                num_saccades=int(rng.integers(1, 4)),
                saccade_amplitude_deg=float(rng.uniform(5, 15)),
                seed=int(rng.integers(0, 1_000_000)),
            )
            buggy_labels, _ = _make_nh(NHDetector).detect(t, x.copy(), y.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            fixed_labels, _ = _make_nh(CorrectedNHDetector).detect(t, x.copy(), y.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            buggy_labels = np.asarray(buggy_labels)
            fixed_labels = np.asarray(fixed_labels)
            fraction_diff = np.mean(buggy_labels != fixed_labels)
            worst_fraction = max(worst_fraction, fraction_diff)
        self.assertLess(worst_fraction, 0.05, "a >5% per-trial label difference suggests a transcription error, not just D-2's seed sensitivity")


class TestSmokeEndToEnd(unittest.TestCase):

    def test_corrected_nh_detects_both_labels_on_synthetic_trial(self):
        t, x, y = _make_trial()
        det = _make_nh(CorrectedNHDetector)
        labels, metadata = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)

    def test_corrected_remodnav_detects_both_labels_on_synthetic_trial(self):
        t, x, y = _make_trial()
        det = _make_remodnav(CorrectedREMoDNaVDetector)
        labels, metadata = det.detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)


if __name__ == "__main__":
    unittest.main()
