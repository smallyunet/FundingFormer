import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from settlements import daily, HOUR, DAY
from patch_forecast import example, forecast, history


class ReleaseTests(unittest.TestCase):
    def test_intraday_boundaries(self):
        events = pd.DataFrame(
            dict(
                id="one",
                fam="A",
                venue="test",
                time_ms=[DAY, DAY + 8 * HOUR + 30000, DAY + 16 * HOUR, 2 * DAY],
                rate=[1.0, 0.0001, -0.0002, 0.0003],
            )
        )
        self.assertTrue(daily(events).empty)
        x = daily(events, intraday=True)
        np.testing.assert_allclose(
            x[["bp", "r0", "r1", "r2", "n0", "n1", "n2"]], [[2, 1, -2, 3, 1, 1, 1]]
        )
        self.assertTrue(daily(events.iloc[1:], intraday=True).empty)
        events.loc[1, "venue"] = "different"
        with self.assertRaises(ValueError):
            daily(events, intraday=True)

    def test_demo(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "example"
            result = example(path)
            h = path / "history.csv"
            self.assertTrue(np.isfinite(result))
            self.assertEqual(result, forecast(h, path / "toy.npz"))
            a = pd.read_csv(h)
            for bad in (a.iloc[::-1], a.iloc[:6], a.assign(bp=99), a.assign(n1=0)):
                bad.to_csv(h, index=False)
                with self.assertRaises(ValueError):
                    history(h)
