import unittest

import peyes
import peyes._DataModels.config as cnfg
import peyes._utils.constants as cnst
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from peyes._utils.visualization_utils import to_rgb, get_label_colormap, make_empty_figure


class TestVisualizationUtils(unittest.TestCase):

    def test_to_rgb_from_hex(self):
        self.assertEqual((255, 0, 0), to_rgb("#ff0000"))
        self.assertEqual((0, 17, 34), to_rgb("#001122"))
        self.assertEqual((255, 255, 255), to_rgb("#FFFFFF"))

    def test_to_rgb_from_tuple(self):
        self.assertEqual((1, 2, 3), to_rgb((1, 2, 3)))

    def test_to_rgb_rejects_bad_input(self):
        self.assertRaises(ValueError, to_rgb, "ff0000")      # no leading '#'
        self.assertRaises(ValueError, to_rgb, "#fff")        # too short
        self.assertRaises(ValueError, to_rgb, (1, 2))        # not 3 elements
        self.assertRaises(ValueError, to_rgb, 42)            # unsupported type

    def test_get_label_colormap_covers_every_label(self):
        colormap = get_label_colormap(None)
        for label in EventLabelEnum:
            self.assertIn(label, colormap)
            self.assertEqual(3, len(colormap[label]))

    def test_get_label_colormap_override(self):
        colormap = get_label_colormap({EventLabelEnum.FIXATION: "#010203"})
        self.assertEqual((1, 2, 3), colormap[EventLabelEnum.FIXATION])
        # untouched labels keep their default
        self.assertEqual(get_label_colormap(None)[EventLabelEnum.SACCADE],
                         colormap[EventLabelEnum.SACCADE])

    def test_get_label_colormap_preserves_sequence_names_and_reads_live_config(self):
        orig_color = cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.COLOR_STR]
        try:
            peyes.set_event_configurations("fixation", hex_color="#123456")
            self.assertEqual((18, 52, 86), get_label_colormap(None)[EventLabelEnum.FIXATION])
            custom = get_label_colormap({"RA": "#112233", "A": "#445566", "saccade": "#778899"})
            self.assertEqual((17, 34, 51), custom["RA"])
            self.assertEqual((17, 34, 51), custom["ra"])
            self.assertEqual((68, 85, 102), custom["A"])
            self.assertEqual((119, 136, 153), custom[EventLabelEnum.SACCADE])
            self.assertEqual(get_label_colormap(None)[EventLabelEnum.UNDEFINED], custom[EventLabelEnum.UNDEFINED])
        finally:
            cnfg.EVENT_MAPPING[EventLabelEnum.FIXATION][cnst.COLOR_STR] = orig_color

    def test_make_empty_figure_grid_dimensions(self):
        _, nrows, ncols = make_empty_figure([f"s{i}" for i in range(11)])
        self.assertEqual((4, 3), (nrows, ncols))
        self.assertRaises(ValueError, make_empty_figure, [])
