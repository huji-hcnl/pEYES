import unittest

import numpy as np

import peyes
from peyes._utils.errors import raise_if_edge_nan


class TestErrors(unittest.TestCase):

    def test_public_exceptions_are_value_errors_and_exported(self):
        """ Guards R1: both exceptions are ValueError subclasses available from the top-level package. """
        for name in ("UnsupportedSamplingRateError", "TrialEdgeNaNError"):
            self.assertTrue(issubclass(getattr(peyes, name), ValueError), name)

    def test_raise_if_edge_nan_ignores_other_errors_and_interior_nans(self):
        """ Guards R7: only the scipy non-finite error with a NaN in the edge window becomes TrialEdgeNaNError. """
        x = np.arange(50.0)
        y = np.arange(50.0)
        scipy_error = ValueError("array must not contain infs or NaNs")
        raise_if_edge_nan(scipy_error, "D", x, y, 5)  # no NaN at all: returns
        x[25] = np.nan
        raise_if_edge_nan(scipy_error, "D", x, y, 5)  # NaN mid-trial only: returns
        x[2] = np.nan
        raise_if_edge_nan(ValueError("something else"), "D", x, y, 5)  # other message: returns
        with self.assertRaises(peyes.TrialEdgeNaNError) as ctx:
            raise_if_edge_nan(scipy_error, "D", x, y, 5)
        self.assertIs(ctx.exception.__cause__, scipy_error)
        self.assertIn("issues/35", str(ctx.exception))
