"""Offline checks for the downloadable release loader."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from example import HERE, download, forecast, unpack
from patch_forecast import history


class ExampleTests(TestCase):
    def test_history(self):
        day, x = history(HERE / "examples/example.csv")
        self.assertEqual(str(day.date()), "2027-01-01")
        self.assertEqual(x.shape, (1, 7, 7))
        self.assertEqual(x[0, -1, 0], 2.0)

    def test_corrupt_download(self):
        data = io.BytesIO()
        with ZipFile(data, "w") as z:
            z.writestr("weights/A-binance/direct.txt", b"corrupt")
            z.writestr("../unrelated", b"unexpected")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "weights"
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                unpack(data, folder)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_wrong_version(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected RC1 manifest"):
                forecast(HERE / "examples/example.csv", folder)

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp, patch("example.requests.get") as get:
            with self.assertRaises(FileExistsError):
                download(tmp)
            get.assert_not_called()
