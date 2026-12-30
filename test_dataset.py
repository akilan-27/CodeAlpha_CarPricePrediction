import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import dataset


class DatasetTests(unittest.TestCase):
    def test_download_and_cache(self):
        snapshot = dataset.dataset().read_bytes()
        with tempfile.TemporaryDirectory() as directory, patch.object(dataset, "ROOT", Path(directory)):
            with patch.object(dataset, "urlopen", return_value=io.BytesIO(snapshot)) as request:
                self.assertEqual(dataset.dataset().read_bytes(), snapshot)
                self.assertTrue(dataset.dataset().is_file())
                request.assert_called_once_with(dataset.URL, timeout=30)

    def test_reject_changed_data(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(dataset, "ROOT", Path(directory)):
            with patch.object(dataset, "urlopen", return_value=io.BytesIO(b"unexpected data")):
                with self.assertRaises(ValueError):
                    dataset.dataset()
                self.assertFalse((Path(directory) / "input.csv").exists())
