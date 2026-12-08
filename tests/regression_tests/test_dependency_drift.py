"""
Runs the detect -> events -> match -> metrics pipeline on a 100% synthetic 3-trial dataset slice
(`synthetic_slice.pkl`) and compares every output against a golden reference (`synthetic_slice_golden.pkl`)
generated under the floor-pinned dependency versions declared in `pyproject.toml`.
"""
import copy
import os
import unittest

import numpy as np
import pandas as pd
import pandas.api.types as ptypes

import peyes._DataModels.config as cnfg
import tests.regression_tests._harness as harness

_FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
_INPUT_PATH = os.path.join(_FIXTURES_DIR, "synthetic_slice.pkl")
_GOLDEN_PATH = os.path.join(_FIXTURES_DIR, "synthetic_slice_golden.pkl")

_FLOAT_RTOL = 1e-9
_FLOAT_ATOL = 1e-12


def _normalize_string_dtype(index: pd.Index) -> pd.Index:
    if isinstance(index, pd.MultiIndex):
        return pd.MultiIndex.from_arrays(
            [
                pd.Index(np.asarray(lv, dtype=object)) if ptypes.is_string_dtype(lv) else lv
                for lv in (index.get_level_values(i) for i in range(index.nlevels))
            ],
            names=index.names,
        )
    if ptypes.is_string_dtype(index):
        return pd.Index(np.asarray(index, dtype=object), name=index.name)
    return index


def _normalize_int_width(series: pd.Series) -> pd.Series:
    if ptypes.is_integer_dtype(series):
        return series.astype(np.int64)
    return series


def _normalized(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = _normalize_string_dtype(df.index)
    df.columns = _normalize_string_dtype(df.columns)
    for col in df.columns:
        df[col] = _normalize_int_width(df[col])
    return df


class TestDependencyDrift(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_event_mapping = copy.deepcopy(cnfg.EVENT_MAPPING)
        if not os.path.isfile(_GOLDEN_PATH):
            raise FileNotFoundError(
                f"Golden reference missing at {_GOLDEN_PATH}. Regenerate it with "
                f"`tests/regression_tests/fixtures/generate_golden.py` under floor-pinned dependencies."
            )
        cls.dataset = pd.read_pickle(_INPUT_PATH)
        cls.golden = pd.read_pickle(_GOLDEN_PATH)
        cls.actual = harness.run_slice(cls.dataset)

    @classmethod
    def tearDownClass(cls) -> None:
        cnfg.EVENT_MAPPING.clear()
        cnfg.EVENT_MAPPING.update(copy.deepcopy(cls._saved_event_mapping))

    def test_labels_match_golden(self) -> None:
        pd.testing.assert_frame_equal(
            _normalized(self.actual["labels"]), _normalized(self.golden["labels"]), check_exact=True
        )

    def test_event_kinematics_match_golden(self) -> None:
        pd.testing.assert_frame_equal(
            _normalized(self.actual["event_kinematics"]), _normalized(self.golden["event_kinematics"]),
            check_exact=False, rtol=_FLOAT_RTOL, atol=_FLOAT_ATOL,
        )

    def test_matched_features_match_golden(self) -> None:
        pd.testing.assert_frame_equal(
            _normalized(self.actual["matched_features"]), _normalized(self.golden["matched_features"]),
            check_exact=False, rtol=_FLOAT_RTOL, atol=_FLOAT_ATOL,
        )

    def test_sdt_measures_match_golden(self) -> None:
        actual_sdt = _normalized(self.actual["sdt_measures"])
        golden_sdt = _normalized(self.golden["sdt_measures"])
        self.assertEqual(
            set(actual_sdt.index.get_level_values("metric").unique()),
            {"match_ratio", "precision", "recall", "f1", "false_alarm_rate", "d_prime", "criterion"},
        )
        pd.testing.assert_frame_equal(
            actual_sdt, golden_sdt, check_exact=False, rtol=_FLOAT_RTOL, atol=_FLOAT_ATOL,
        )


if __name__ == "__main__":
    unittest.main()
