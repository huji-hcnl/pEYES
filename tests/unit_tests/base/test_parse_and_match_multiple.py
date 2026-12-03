import unittest

import numpy as np
import pandas as pd

import peyes
from peyes._DataModels.Event import BaseEvent
from peyes._DataModels.EventLabelEnum import EventLabelEnum as L


def _event(label: L, t0: float, n: int = 6) -> BaseEvent:
    return BaseEvent.make(
        label, t=t0 + np.arange(n) * 2.0, x=np.linspace(100, 200, n), y=np.zeros(n),
        pupil=np.ones(n), viewer_distance=60.0, pixel_size=0.0277,
    )


class TestParseData(unittest.TestCase):

    RAW = pd.DataFrame({"time": [0, 1, 2, 3], "px": [10.0, -1.0, 12.0, 13.0], "py": [20.0, 21.0, -1.0, 23.0]})

    def test_columns_are_renamed_and_missing_ones_filled_with_nan(self):
        """ Custom column names map to t/x/y and the absent pupil column is created as NaN. """
        parsed = peyes.parse_data(self.RAW, time_name="time", x_name="px", y_name="py")
        self.assertEqual({"t", "x", "y", "pupil"}, set(parsed.columns))
        self.assertEqual([0, 1, 2, 3], list(parsed["t"]))
        self.assertTrue(parsed["pupil"].isna().all())

    def test_custom_missing_value_becomes_nan_in_both_coordinates(self):
        """ A sample where either x or y equals the missing-data value is NaN in both x and y. """
        parsed = peyes.parse_data(self.RAW, time_name="time", x_name="px", y_name="py", missing_data_value=-1.0)
        self.assertEqual([False, True, True, False], list(parsed["x"].isna()))
        self.assertEqual([False, True, True, False], list(parsed["y"].isna()))
        self.assertEqual(10.0, parsed["x"].iloc[0])
        self.assertEqual(23.0, parsed["y"].iloc[3])

    def test_nan_input_is_propagated_to_both_coordinates(self):
        """ With the default NaN marker, a NaN in x alone blanks the whole sample. """
        raw = pd.DataFrame({"t": [0, 1, 2], "x": [1.0, np.nan, 3.0], "y": [4.0, 5.0, 6.0]})
        parsed = peyes.parse_data(raw)
        self.assertEqual([False, True, False], list(parsed["y"].isna()))

    def test_samples_with_false_status_are_blanked(self):
        """ A boolean `status` column marks invalid samples with False. """
        raw = pd.DataFrame({"t": [0, 1, 2], "x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0], "status": [True, False, True]})
        parsed = peyes.parse_data(raw)
        self.assertEqual([False, True, False], list(parsed["x"].isna()))

    def test_int_float_status_and_finite_missing_preserve_preexisting_nans(self):
        raw = pd.DataFrame({
            "t": [0, 1, 2, 3],
            "x": [10, -1, 30, 40],
            "y": [20.0, 21.0, np.nan, 41.0],
            "status": [1, 1, 1, 0],
        })
        parsed = peyes.parse_data(raw, missing_data_value=-1)
        self.assertEqual([False, True, True, True], list(parsed["x"].isna()))
        self.assertEqual([False, True, True, True], list(parsed["y"].isna()))
        with self.assertRaises(ValueError):
            peyes.parse_data(pd.DataFrame({"t": [0, 1], "x": [1.0, 2.0], "y": [3.0, 4.0], "status": [1, 2]}))

    def test_input_frame_is_not_modified(self):
        """ parse_data works on a copy, so the caller's frame keeps its names and values. """
        raw = self.RAW.copy()
        peyes.parse_data(raw, time_name="time", x_name="px", y_name="py", missing_data_value=-1.0)
        pd.testing.assert_frame_equal(self.RAW, raw)

    def test_numpy_array_input_uses_integer_column_names(self):
        """ An ndarray is wrapped in a frame whose columns are 0, 1, 2 and renamed through the *_name arguments. """
        arr = np.array([[0.0, 1.0, 2.0], [1.0, 3.0, 4.0]])
        parsed = peyes.parse_data(arr, time_name=0, x_name=1, y_name=2)
        self.assertEqual([1.0, 3.0], list(parsed["x"]))
        self.assertEqual([2.0, 4.0], list(parsed["y"]))

    def test_other_types_are_rejected(self):
        """ Lists are not valid input and raise TypeError. """
        with self.assertRaises(TypeError):
            peyes.parse_data([[0, 1, 2]])


class TestMatchMultiple(unittest.TestCase):

    GT = [_event(L.SACCADE, 0.0), _event(L.SACCADE, 100.0), _event(L.FIXATION, 200.0)]
    PREDICTIONS = {
        "close": [_event(L.SACCADE, 2.0), _event(L.SACCADE, 103.0), _event(L.FIXATION, 202.0)],
        "far": [_event(L.SACCADE, 40.0)],
    }

    def test_keys_are_preserved_and_values_equal_single_match(self):
        """ Each prediction name maps to exactly what `match` returns for that prediction alone. """
        result = peyes.match_multiple(self.GT, self.PREDICTIONS, "onset")
        self.assertEqual(["close", "far"], list(result.keys()))
        for name, pred in self.PREDICTIONS.items():
            self.assertEqual(peyes.match(self.GT, pred, "onset"), result[name])

    def test_hand_counted_match_sizes(self):
        """ The close prediction pairs all 3 GT events; the lone distant saccade pairs only one. """
        result = peyes.match_multiple(self.GT, self.PREDICTIONS, "onset")
        self.assertEqual(3, len(result["close"]))
        self.assertEqual(1, len(result["far"]))

    def test_keyword_arguments_are_forwarded(self):
        """ max_onset_difference=10 prevents the 40 ms-late saccade from matching anything. """
        result = peyes.match_multiple(self.GT, self.PREDICTIONS, "onset", max_onset_difference=10)
        self.assertEqual(3, len(result["close"]))
        self.assertEqual({}, result["far"])

    def test_ignore_events_is_forwarded(self):
        """ Ignoring fixations leaves only the two saccade pairs for the close prediction. """
        result = peyes.match_multiple(self.GT, self.PREDICTIONS, "onset", ignore_events={L.FIXATION})
        self.assertEqual(2, len(result["close"]))

    def test_empty_predictions_give_an_empty_dict(self):
        """ No predictions, no matches. """
        self.assertEqual({}, peyes.match_multiple(self.GT, {}, "onset"))


if __name__ == "__main__":
    unittest.main()
