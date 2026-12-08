import json
import os
import tempfile
import unittest

import numpy as np
import plotly.graph_objects as go

import peyes
from peyes._DataModels.Event import BaseEvent
from peyes._DataModels.EventLabelEnum import EventLabelEnum as L

V = peyes.visualization


def _event(label: L, t0: float, n: int, x0: float, x1: float, y0: float, y1: float) -> BaseEvent:
    return BaseEvent.make(
        label, t=t0 + np.arange(n) * 2.0, x=np.linspace(x0, x1, n), y=np.linspace(y0, y1, n),
        pupil=np.ones(n), viewer_distance=60.0, pixel_size=0.0277,
    )


# durations and amplitudes both vary, so the main-sequence regressions are not degenerate
SACCADES = [_event(L.SACCADE, i * 100.0, 6 + i, 100, 100 + 20 * (i + 1) ** 1.5, 200, 200 + 3 * i) for i in range(8)]
FIXATIONS = [_event(L.FIXATION, i * 200.0, 60 + i, 300 + 10 * i, 305 + 10 * i, 300, 305) for i in range(6)]


class TestSaveFigure(unittest.TestCase):

    FIG = go.Figure(go.Scatter(x=[0, 1, 2], y=[3, 1, 2], name="demo"))

    def test_html_only_writes_a_single_html_file(self):
        """ as_html=True writes <name>.html containing the plotly payload and nothing else, creating the directory. """
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "nested", "dir")
            V.save_figure(self.FIG, "fig", out, as_html=True)
            self.assertEqual(["fig.html"], os.listdir(out))
            with open(os.path.join(out, "fig.html"), encoding="utf-8") as fh:
                self.assertIn("demo", fh.read())

    def test_json_only_round_trips_the_figure(self):
        """ as_json=True writes a JSON file that loads back to the same trace data. """
        with tempfile.TemporaryDirectory() as tmp:
            V.save_figure(self.FIG, "fig", tmp, as_json=True)
            self.assertEqual(["fig.json"], os.listdir(tmp))
            with open(os.path.join(tmp, "fig.json"), encoding="utf-8") as fh:
                payload = json.load(fh)
        self.assertEqual("demo", payload["data"][0]["name"])

    def test_no_format_flag_writes_nothing(self):
        """ With every format flag off, only the (empty) output directory is created. """
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "empty")
            V.save_figure(self.FIG, "fig", out)
            self.assertEqual([], os.listdir(out))


class TestGazeFigures(unittest.TestCase):
    X, Y, T = np.arange(10.0), np.arange(10.0) * 2, np.arange(10) * 2.0

    def test_gaze_trajectory_has_a_background_image_and_a_marker_trace(self):
        """ gaze_trajectory builds an Image plus one Scatter of 10 markers, sized to the resolution. """
        fig = V.gaze_trajectory(self.X, self.Y, self.T, (200, 100), title="traj")
        self.assertEqual(["Image", "Scatter"], [type(d).__name__ for d in fig.data])
        self.assertEqual(10, len(fig.data[1].x))
        self.assertEqual((200, 100), (fig.layout.width, fig.layout.height))
        self.assertEqual("traj", fig.layout.title.text)

    def test_gaze_over_time_has_x_y_traces_and_optional_velocity(self):
        """ gaze_over_time draws x and y, adds v on a secondary axis when given, and one vline per marker. """
        fig = V.gaze_over_time(self.X, self.Y, self.T, v=self.X, vert_lines=[4, 8])
        self.assertEqual(["x", "y", "v"], [d.name for d in fig.data])
        self.assertEqual(2, len(fig.layout.shapes))
        self.assertIn("ms", fig.layout.xaxis.title.text)
        without_v = V.gaze_over_time(self.X, self.Y, self.T)
        self.assertEqual(["x", "y"], [d.name for d in without_v.data])

    def test_gaze_over_time_rejects_mismatched_lengths(self):
        """ x, y and t must be the same length. """
        with self.assertRaises(ValueError):
            V.gaze_over_time(self.X, self.Y[:-1], self.T)


class TestEventFigures(unittest.TestCase):

    def test_fixation_summary_has_three_violins_and_a_center_scatter(self):
        """ fixation_summary is a 2x2 figure: duration, area and velocity violins plus the fixation-center scatter. """
        fig = V.fixation_summary(FIXATIONS)
        self.assertEqual(["Violin", "Violin", "Violin", "Scatter"], [type(d).__name__ for d in fig.data])
        self.assertEqual(len(FIXATIONS), len(fig.data[3].x))

    def test_saccade_summary_has_three_violins_and_an_azimuth_polar_histogram(self):
        """ saccade_summary ends in a barpolar trace of azimuths, and ignores non-saccade events. """
        fig = V.saccade_summary(SACCADES + FIXATIONS)
        self.assertEqual(["Violin", "Violin", "Violin", "Barpolar"], [type(d).__name__ for d in fig.data])
        self.assertEqual(len(SACCADES), len(fig.data[0].x))
        self.assertEqual(len(SACCADES), sum(fig.data[3].r))

    def test_feature_relationship_returns_figure_and_trendline_stats(self):
        """ feature_relationship titles the axes from the feature names and returns a one-row trendline table. """
        fig, stats = V.feature_relationship(SACCADES, "amplitude", "duration", trendline="overall")
        self.assertEqual("Amplitude", fig.layout.xaxis.title.text)
        self.assertEqual("Duration", fig.layout.yaxis.title.text)
        self.assertEqual(1, len(stats))

    def test_feature_relationship_rejects_unknown_features(self):
        """ A feature missing from the event summary raises KeyError. """
        with self.assertRaises(KeyError):
            V.feature_relationship(SACCADES, "amplitude", "not_a_feature")

    def test_main_sequence_titles_follow_the_y_feature(self):
        """ main_sequence supports duration and peak_velocity on the y-axis and rejects anything else. """
        fig, stats = V.main_sequence(SACCADES)
        self.assertEqual("Main Sequence: Duration vs. Amplitude", fig.layout.title.text)
        self.assertGreater(len(stats), 0)
        fig, _ = V.main_sequence(SACCADES, y_feature="peak_velocity")
        self.assertEqual("Main Sequence: Peak Velocity vs. Amplitude", fig.layout.title.text)
        with self.assertRaises(KeyError):
            V.main_sequence(SACCADES, y_feature="amplitude")


class TestScarfplotComparison(unittest.TestCase):

    T = np.arange(20.0)
    A = [L.FIXATION] * 10 + [L.SACCADE] * 10
    B = [L.FIXATION] * 8 + [L.SACCADE] * 12

    def test_one_heatmap_per_sequence_with_named_ticks(self):
        """ Two sequences give two heatmaps, tick labels from `names`, and a y range of 1 + 1.25 * (2 - 1) = 2.25. """
        fig = V.scarfplot_comparison_figure(self.T, self.A, self.B, names=["gt", "pred"])
        self.assertEqual(["Heatmap", "Heatmap"], [type(d).__name__ for d in fig.data])
        self.assertEqual(("gt", "pred"), tuple(fig.layout.yaxis.ticktext))
        self.assertEqual((0, 2.25), tuple(fig.layout.yaxis.range))
        self.assertEqual("Scarfplot Comparison", fig.layout.title.text)

    def test_wrong_number_of_names_is_rejected(self):
        """ names must match the number of sequences. """
        with self.assertRaises(ValueError):
            V.scarfplot_comparison_figure(self.T, self.A, self.B, names=["only one"])


if __name__ == "__main__":
    unittest.main()
