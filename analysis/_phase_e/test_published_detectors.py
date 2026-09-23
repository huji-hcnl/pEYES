"""
Verifies PublishedIDTDetector/PublishedIDVTDetector differ from HEAD's IDTDetector/IDVTDetector only in the
trailing-sample handling D-10 added (see article_reproduction/published_detectors.py). Diagnostic-only code, not
part of the `tests/` suite that covers the installed `peyes` package.

Run directly: python -m unittest analysis._phase_e.test_published_detectors
"""
import unittest

import numpy as np

from peyes._DataModels.Detector import IDTDetector, IDVTDetector
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from analysis._phase_e.article_reproduction.published_detectors import (
    PublishedIDTDetector, PublishedIDVTDetector,
)

_VIEWER_DISTANCE_CM = 67.0
_PIXEL_SIZE_CM = 0.037824
_SR = 500.0


def _trial(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * (1000.0 / _SR)
    x = 500.0 + np.cumsum(rng.normal(0, 3.0, n))
    y = 500.0 + np.cumsum(rng.normal(0, 3.0, n))
    return t, x, y


def _make(cls, **kwargs):
    kwargs.setdefault("dispersion_threshold", 2.7)
    kwargs.setdefault("window_duration", 55.0)
    detector = cls(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0, **kwargs)
    detector._sr = _SR
    return detector


def _jump_near_the_end_trial(head_cls, published_cls, **kwargs):
    """ 100 stationary samples, then a 400px jump and 10 more stationary samples: after the jump the loop starts a
    new window that cannot fit before the end of the trial, so the trailing 10 samples are only labeled by D-10. """
    n = 110
    t = np.arange(n) * (1000.0 / _SR)
    x = np.where(np.arange(n) < 100, 500.0, 900.0)
    y = np.full(n, 500.0)
    labels = np.full(n, EventLabelEnum.UNDEFINED, dtype=np.int8)
    head = _make(head_cls, **kwargs)._detect_impl(t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
    published = _make(published_cls, **kwargs)._detect_impl(t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
    return head, published, n


class TestPublishedIDTMatchesHeadExceptTrailingSamples(unittest.TestCase):

    def test_only_trailing_samples_differ(self):
        for seed in range(6):
            t, x, y = _trial(400, seed)
            labels = np.full(len(t), EventLabelEnum.UNDEFINED, dtype=np.int8)
            head = _make(IDTDetector)._detect_impl(t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM)
            published = _make(PublishedIDTDetector)._detect_impl(
                t, x, y, labels.copy(), _VIEWER_DISTANCE_CM, _PIXEL_SIZE_CM
            )
            differing = np.flatnonzero(head != published)
            if differing.size == 0:
                continue
            first = differing[0]
            self.assertTrue(np.all(published[first:] == EventLabelEnum.UNDEFINED) or first >= len(t) - 60,
                            "differences must be confined to the trailing unlabeled tail")
            self.assertTrue(np.all(head[differing] != EventLabelEnum.UNDEFINED), "HEAD labels what published leaves")
            self.assertTrue(np.all(published[differing] == EventLabelEnum.UNDEFINED), "published leaves the tail")

    def test_trailing_tail_is_left_unlabeled_when_head_labels_it(self):
        head, published, n = _jump_near_the_end_trial(IDTDetector, PublishedIDTDetector)
        differing = np.flatnonzero(head != published)
        self.assertGreater(differing.size, 0, "test assumption: the last window cannot fit, so D-10's block fires")
        self.assertTrue(np.all(differing >= n - 27), "differences must be confined to the trailing tail")
        self.assertTrue(np.all(published[differing] == EventLabelEnum.UNDEFINED), "published leaves the tail")
        self.assertTrue(np.all(head[differing] != EventLabelEnum.UNDEFINED), "HEAD labels what published leaves")
        self.assertTrue(np.array_equal(head[:n - 27], published[:n - 27]), "everything before the tail is identical")


class TestPublishedIDVTUsesPublishedIDT(unittest.TestCase):

    def test_idvt_differs_from_head_exactly_where_its_idt_half_does(self):
        head, published, n = _jump_near_the_end_trial(IDVTDetector, PublishedIDVTDetector, saccade_velocity_threshold=45.0)
        self.assertFalse(np.array_equal(head, published), "the D-10 tail must reach IDVT too (not inherited for free)")
        self.assertTrue(np.array_equal(head[:n - 27], published[:n - 27]), "everything before the tail is identical")


if __name__ == "__main__":
    unittest.main()
