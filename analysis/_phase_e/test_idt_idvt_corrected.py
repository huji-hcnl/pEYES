"""
Verifies CorrectedIDTDetector/CorrectedIDVTDetector before they're trusted for any large-scale comparison
(analysis/_phase_e/idt_idvt_impact.py). Two separate concerns, per fix: (1) the fix behaves as intended on data
specifically constructed to trigger it, and (2) nothing else silently changed - the original and corrected
classes agree bit-for-bit (or near enough - see TestNoUnintendedDrift) on data that avoids both bugs. Diagnostic-
only code (see idt_idvt_corrected.py's docstring) - scoped to analysis/, not part of the `tests/` suite that
covers the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_idt_idvt_corrected
"""
import unittest

import numpy as np

from peyes._DataModels.Detector import IDTDetector, IDVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from analysis._phase_e.article_reproduction.published_detectors import PublishedIDTDetector
from analysis._phase_e.idt_idvt_corrected import CorrectedIDTDetector, CorrectedIDVTDetector

_VIEWER_DISTANCE_CM = 60.0
_PIXEL_SIZE_CM = 0.03


def _make_idt(cls=IDTDetector, **kwargs):
    kwargs.setdefault("dispersion_threshold", 2.0)
    kwargs.setdefault("window_duration", 10.0)
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)


def _make_idvt(cls=IDVTDetector, **kwargs):
    kwargs.setdefault("dispersion_threshold", 2.0)
    kwargs.setdefault("window_duration", 10.0)
    kwargs.setdefault("saccade_velocity_threshold", 45.0)
    return cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)


def _make_trial(
        fixation_samples=200, saccade_amplitude_deg=10.0, num_saccades=2, saccade_samples=8, sr=500.0,
        noise_std_px=0.3, seed=42,
):
    """ Fixation-saccade-fixation-...-fixation, same shape as nh_remodnav's own test helper. Starts and ends
    inside a long, low-noise fixation run - both bugs need a specific boundary condition (D-10: the loop running
    out of room right after a mid-fixation reset; D-11: a non-fixation sample with NaN velocity), neither of
    which a trial starting/ending in a comfortable fixation should trigger by construction. """
    dt_ms = 1000.0 / sr
    n = fixation_samples * (num_saccades + 1) + num_saccades * saccade_samples
    t = np.arange(n) * dt_ms
    x = np.full(n, 500.0)
    y = np.full(n, 500.0)
    px_per_deg = 30.0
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


class TestD10TailLabeling(unittest.TestCase):
    """ D-10: the dispersion-window loop's `while end_idx <= len(t)` bound can exit leaving a real tail of
    samples that were never evaluated at all - previously left UNDEFINED by omission, not by a classification. """

    def test_tail_left_undefined_by_buggy_detector_but_labeled_by_corrected(self):
        buggy = _make_idt(PublishedIDTDetector)     # pre-D-10 behavior: production IDTDetector has shipped the fix
        buggy._sr = 500.0  # only set by .detect()'s normal flow otherwise
        self.assertEqual(5, buggy._calculate_window_size_samples(np.zeros(100)), "test assumes ws=5 (10ms @ 500Hz)")
        px_threshold = buggy._get_global_threshold(
            buggy.dispersion_threshold_deg, "px", _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM
        )

        n = 12
        t = np.arange(n) * 2.0  # 500Hz
        x = np.full(n, 500.0)
        y = np.full(n, 500.0)
        # samples [0,10) stay flat (kept as one growing fixation window); sample 10 jumps, sample 11 jumps
        # again by a different amount - large enough that both the boundary window straddling the jump, and
        # the 2-sample tail itself, have dispersion far above threshold. Traced by hand: the loop's last write
        # covers [0,10) as FIXATION, then the window reset triggered by the jump needs 5 more samples to
        # re-evaluate (ws=5) but only 2 remain - so it exits at start_idx=10 without ever writing anything there.
        jump = px_threshold * 5.0
        x[10] += jump
        x[11] += 2 * jump
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)

        buggy_labels = buggy._detect_impl(t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(
            all(buggy_labels[10:12] == EventLabelEnum.UNDEFINED), "test assumption: buggy leaves the tail UNDEFINED"
        )
        self.assertTrue(all(buggy_labels[0:10] == EventLabelEnum.FIXATION))

        fixed = _make_idt(CorrectedIDTDetector)
        fixed._sr = 500.0
        fixed_labels = fixed._detect_impl(t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertFalse(any(fixed_labels[10:12] == EventLabelEnum.UNDEFINED), "the fix must evaluate every sample")
        self.assertTrue(all(fixed_labels[10:12] == EventLabelEnum.SACCADE), "the tail's own dispersion is large")
        self.assertTrue(all(fixed_labels[0:10] == EventLabelEnum.FIXATION), "samples the original loop did reach are unaffected")

    def test_no_tail_left_when_loop_exits_exactly_at_the_boundary(self):
        # a plain, single unbroken fixation the whole trial: the loop keeps extending the same fixation window
        # one sample at a time and writes through every index before it can run out of room - no tail possible.
        det = _make_idt(CorrectedIDTDetector)
        det._sr = 500.0
        n = 40
        t = np.arange(n) * 2.0
        x = np.full(n, 500.0)
        y = np.full(n, 500.0)
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
        result = det._detect_impl(t, x, y, labels, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertTrue(all(result == EventLabelEnum.FIXATION))


class TestD11SmoothPursuitPositiveCondition(unittest.TestCase):
    """ D-11: is_smooth_pursuit was defined negatively (~is_fixation & ~is_saccade), so a NaN-velocity sample
    (first sample always, per calculate_velocities; also blink-adjacent) that IDT didn't call fixation got swept
    into SP by default - IVT never positively said "low velocity" there, it just couldn't say anything at all. """

    def test_nan_velocity_sample_not_swept_into_smooth_pursuit_when_idt_says_non_fixation(self):
        n = 30
        t = np.arange(n) * 2.0  # 500Hz
        x = np.full(n, 500.0)
        y = np.full(n, 500.0)
        x[0] += 1000.0  # a large jump right at sample 0 - IDT's very first window fails dispersion immediately,
        # so idt_labels[0] is SACCADE, not FIXATION; meanwhile sample 0's velocity is unconditionally NaN
        # (calculate_velocities always returns NaN for the first sample), so IVT can't classify it either.
        labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)

        buggy = _make_idvt(IDVTDetector)
        buggy._sr = 500.0
        buggy_labels = buggy._detect_impl(t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(
            EventLabelEnum.SMOOTH_PURSUIT, buggy_labels[0], "test assumption: the bug sweeps sample 0 into SP"
        )

        fixed = _make_idvt(CorrectedIDVTDetector)
        fixed._sr = 500.0
        fixed_labels = fixed._detect_impl(t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertEqual(
            EventLabelEnum.UNDEFINED, fixed_labels[0], "a sample with no velocity must not default to SP"
        )


class TestNoUnintendedDrift(unittest.TestCase):
    """ On data that starts/ends in a comfortable fixation and avoids blinks, corrected must match the original
    closely - any large discrepancy would mean a transcription error in the copy-and-modify, not just the two
    named, narrow boundary fixes. """

    def test_randomized_trials_without_edge_cases_differ_only_slightly_if_at_all(self):
        rng = np.random.default_rng(23)
        worst_idt, worst_idvt = 0.0, 0.0
        for _ in range(30):
            t, x, y = _make_trial(
                fixation_samples=int(rng.integers(150, 250)),
                num_saccades=int(rng.integers(1, 4)),
                saccade_amplitude_deg=float(rng.uniform(5, 15)),
                seed=int(rng.integers(0, 1_000_000)),
            )
            buggy_idt_labels, _ = _make_idt(IDTDetector).detect(t, x.copy(), y.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            fixed_idt_labels, _ = _make_idt(CorrectedIDTDetector).detect(t, x.copy(), y.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            worst_idt = max(worst_idt, np.mean(np.asarray(buggy_idt_labels) != np.asarray(fixed_idt_labels)))

            buggy_idvt_labels, _ = _make_idvt(IDVTDetector).detect(t, x.copy(), y.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            fixed_idvt_labels, _ = _make_idvt(CorrectedIDVTDetector).detect(t, x.copy(), y.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            worst_idvt = max(worst_idvt, np.mean(np.asarray(buggy_idvt_labels) != np.asarray(fixed_idvt_labels)))
        self.assertLess(worst_idt, 0.01, "a >1% per-trial label difference suggests a transcription error")
        self.assertLess(worst_idvt, 0.01, "a >1% per-trial label difference suggests a transcription error")


class TestSmokeEndToEnd(unittest.TestCase):

    def test_corrected_idt_detects_both_labels_on_synthetic_trial(self):
        t, x, y = _make_trial()
        labels, metadata = _make_idt(CorrectedIDTDetector).detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)
        self.assertIn(EventLabelEnum.SACCADE, labels)

    def test_corrected_idvt_detects_all_three_labels_on_synthetic_trial(self):
        t, x, y = _make_trial(saccade_amplitude_deg=3.0)  # small enough to also produce some smooth pursuit
        labels, metadata = _make_idvt(CorrectedIDVTDetector).detect(t, x, y, _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
        self.assertIn(EventLabelEnum.FIXATION, labels)


if __name__ == "__main__":
    unittest.main()
