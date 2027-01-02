"""Offline release checks. Set RC2_BUNDLE to exercise a local Full archive."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from rc2 import HERE, forecast, read_csv, stages

CSV = HERE / "examples/example.csv"


class ReleaseTests(unittest.TestCase):
    def test_csv(self):
        day, venue, fam, x = read_csv(CSV)
        self.assertEqual(
            (day, venue, fam, x.shape), ("2027-01-01", "binance", "BTC", (1, 7, 7))
        )
        with TemporaryDirectory() as d:
            f = Path(d) / "bad.csv"
            for a, b in (
                ("12-26", "12-25"),
                ("BTC,2026-12-26", "ETH,2026-12-26"),
                ("2,1,0,1", "3,1,0,1"),
                ("2,1,0,1", "nan,1,0,1"),
                ("1,1,1\n", "1,0.5,1\n"),
            ):
                f.write_text(CSV.read_text().replace(a, b, 1))
                with self.assertRaises(ValueError):
                    read_csv(f)

    def test_reject_corruption(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "rc2.json"
            f.write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                forecast(CSV, d, lite=True)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                stages(read_csv(CSV)[3], {"sha256": "0" * 64}, f)

    @unittest.skipUnless(os.environ.get("RC2_BUNDLE"), "requires unpacked RC2")
    def test_bundle(self):
        root = Path(os.environ["RC2_BUNDLE"])
        full = forecast(CSV, root)
        lite = forecast(CSV, root, lite=True)
        for answer, name in ((full, "rc2"), (lite, "rc2-lite")):
            ref = json.loads((HERE / f"examples/{name}.json").read_text())
            self.assertEqual(answer["day"], ref["day"])
            for source, p in answer["predictions"].items():
                e = ref["predictions"][source]
                self.assertEqual(set(p), set(e))
                for k, v in p.items():
                    self.assertAlmostEqual(v, e[k], places=5)
                    self.assertEqual(v, full["predictions"][source][k])
        for p in full["predictions"].values():
            self.assertAlmostEqual(
                p["blend3"],
                (p["joint"] + (p["net17"] + p["net29"] + p["net43"]) / 3) / 2,
            )
        with TemporaryDirectory() as d:
            f = Path(d) / "query.csv"
            f.write_text(CSV.read_text().replace("binance", "bybit"))
            switched = forecast(f, root, lite=True)
            self.assertEqual(switched["predictions"]["X"], lite["predictions"]["S"])
            f.write_text(CSV.read_text().replace("BTC", "DOT"))
            self.assertNotEqual(forecast(f, root, lite=True), lite)
            f.write_text(CSV.read_text().replace("BTC", "UNKNOWN"))
            with self.assertRaises(ValueError):
                forecast(f, root, lite=True)
