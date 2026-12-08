import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

import peyes
from peyes._DataModels.DatasetLoader import (
    Lund2013DatasetLoader, IRFDatasetLoader, HFCDatasetLoader, GazeComDatasetLoader,
)

# public wrapper name -> (dataset name accepted by load_dataset, loader class)
_WRAPPERS = {
    "lund2013": ("Lund2013", Lund2013DatasetLoader),
    "irf": ("IRF", IRFDatasetLoader),
    "hfc": ("HFC", HFCDatasetLoader),
    "gazecom": ("GazeCom", GazeComDatasetLoader),
}
_DF = pd.DataFrame({"t": [0.0, 1.0], "x": [1.0, 2.0], "y": [3.0, 4.0]})


class TestWrappersDispatch(unittest.TestCase):

    def test_each_wrapper_calls_its_own_loader_with_the_given_arguments(self):
        """ lund2013/irf/hfc/gazecom forward (directory, save, verbose) to their own loader and return its frame. """
        for fn_name, (_, loader) in _WRAPPERS.items():
            with self.subTest(wrapper=fn_name), mock.patch.object(loader, "load", return_value=_DF) as load:
                result = getattr(peyes.datasets, fn_name)("some_dir", True, True)
                load.assert_called_once_with("some_dir", True, True)
                self.assertIs(_DF, result)

    def test_wrappers_default_to_no_directory_no_save_not_verbose(self):
        """ Calling a wrapper bare asks its loader for (None, False, False). """
        for fn_name, (_, loader) in _WRAPPERS.items():
            with self.subTest(wrapper=fn_name), mock.patch.object(loader, "load", return_value=_DF) as load:
                getattr(peyes.datasets, fn_name)()
                load.assert_called_once_with(None, False, False)

    def test_other_loaders_are_not_touched(self):
        """ Calling one wrapper never invokes the three other loaders. """
        with mock.patch.object(Lund2013DatasetLoader, "load", return_value=_DF), \
                mock.patch.object(IRFDatasetLoader, "load") as irf, \
                mock.patch.object(HFCDatasetLoader, "load") as hfc, \
                mock.patch.object(GazeComDatasetLoader, "load") as gazecom:
            peyes.datasets.lund2013()
        for other in (irf, hfc, gazecom):
            other.assert_not_called()


class TestLoadDataset(unittest.TestCase):

    def test_name_is_case_and_whitespace_insensitive(self):
        """ "  LUND2013 " and "lund2013" both reach the Lund2013 loader. """
        for name in ("  LUND2013 ", "lund2013"):
            with self.subTest(name=name), mock.patch.object(Lund2013DatasetLoader, "load", return_value=_DF) as load:
                self.assertIs(_DF, peyes.datasets.load_dataset(name))
                load.assert_called_once_with(None, False, False)

    def test_unknown_dataset_is_rejected(self):
        """ An unrecognised name raises NotImplementedError. """
        with self.assertRaises(NotImplementedError):
            peyes.datasets.load_dataset("not_a_dataset")

    def test_saving_requires_a_directory(self):
        """ save=True without a directory raises ValueError before any download starts. """
        with mock.patch("peyes._DataModels.DatasetLoader.req.get") as get:
            with self.assertRaises(ValueError):
                peyes.datasets.load_dataset("Lund2013", None, save=True)
        get.assert_not_called()

    def test_cached_pickle_is_read_without_touching_the_network(self):
        """ A Lund2013.pkl in the directory is returned as-is and no HTTP request is made. """
        with tempfile.TemporaryDirectory() as tmp, mock.patch("peyes._DataModels.DatasetLoader.req.get") as get:
            _DF.to_pickle(os.path.join(tmp, "Lund2013.pkl"))
            result = peyes.datasets.lund2013(tmp)
        pd.testing.assert_frame_equal(_DF, result)
        get.assert_not_called()

    def test_download_is_saved_to_the_directory_when_requested(self):
        """ With no cache and save=True, the mocked download result is pickled to <directory>/<name>.pkl. """
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(IRFDatasetLoader, "download", return_value=_DF) as download:
            result = peyes.datasets.irf(os.path.join(tmp, "new_dir"), save=True)
            saved = pd.read_pickle(os.path.join(tmp, "new_dir", "IRF.pkl"))
        download.assert_called_once_with(False)
        pd.testing.assert_frame_equal(_DF, result)
        pd.testing.assert_frame_equal(_DF, saved)

    def test_failed_http_status_raises_connection_error(self):
        """ A non-200 response from the dataset host raises ConnectionError naming the status code. """
        response = mock.Mock(status_code=404)
        with mock.patch("peyes._DataModels.DatasetLoader.req.get", return_value=response):
            with self.assertRaisesRegex(ConnectionError, "404"):
                peyes.datasets.hfc()


class TestGetMetadata(unittest.TestCase):

    def test_metadata_matches_the_loader_for_every_dataset(self):
        """ get_metadata returns the loader's name, url, articles and license under the documented keys. """
        for key, (_, loader) in _WRAPPERS.items():
            with self.subTest(dataset=key):
                meta = peyes.datasets.get_metadata(key, show=False)
                self.assertEqual({"name", "url", "articles", "license"}, set(meta))
                self.assertEqual(loader.name(), meta["name"])
                self.assertEqual(loader.url(), meta["url"])
                self.assertEqual(loader.articles(), meta["articles"])
                self.assertEqual(loader.license(), meta["license"])

    def test_name_lookup_is_case_insensitive(self):
        """ "GazeCom" and "  gazecom " resolve to the same dataset. """
        self.assertEqual(peyes.datasets.get_metadata("GazeCom", show=False),
                         peyes.datasets.get_metadata("  gazecom ", show=False))

    def test_show_prints_name_url_license_and_articles(self):
        """ show=True prints each field to stdout, and show=False prints nothing. """
        meta = peyes.datasets.get_metadata("lund2013", show=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            peyes.datasets.get_metadata("lund2013", show=True)
        out = buf.getvalue()
        for text in (meta["name"], meta["url"], meta["license"], *meta["articles"]):
            self.assertIn(text, out)
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet):
            peyes.datasets.get_metadata("lund2013", show=False)
        self.assertEqual("", quiet.getvalue())

    def test_unknown_dataset_is_rejected(self):
        """ An unrecognised name raises NotImplementedError. """
        with self.assertRaises(NotImplementedError):
            peyes.datasets.get_metadata("nope")

    def test_mutating_returned_articles_does_not_mutate_loader_state(self):
        meta = peyes.datasets.get_metadata("lund2013", show=False)
        meta["articles"].append("mutated")
        self.assertNotIn("mutated", Lund2013DatasetLoader.articles())


if __name__ == "__main__":
    unittest.main()
