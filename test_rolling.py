import unittest
import numpy as np
import pandas as pd
from rolling import label, windows
from regimes import losses, resample, daily


class RollingTests(unittest.TestCase):
    def test_time(self):
        folds = list(windows())
        self.assertEqual(len(folds), 22)
        self.assertEqual(folds[0][0], pd.Timestamp("2023-01-01"))
        self.assertEqual(folds[-1][-1], pd.Timestamp("2027-01-01"))
        for i, (a, b, c) in enumerate(folds):
            self.assertEqual(a + pd.DateOffset(months=4), b)
            if i:
                self.assertEqual(folds[i - 1][2], b)

    def test_labels_ignore_target(self):
        x = np.zeros((3, 7, 7))
        x[:, -1, 0] = [0, -6, 20]
        x[:, -1, 4:] = [1, 1, 1]
        x[2, -1, 4:] = 2
        df = pd.DataFrame(dict(date=[1, 1, 2], bp=[1.0, 3.0, 4.0]))
        a = label(df, x)
        self.assertEqual(a.vol.tolist(), ["low", "mid", "high"])
        self.assertEqual(a.market.tolist(), ["active", "active", "active"])
        self.assertEqual(a["count"].tolist(), ["regular", "regular", "fast"])
        self.assertEqual(a["sign"].tolist(), ["zero", "negative", "positive"])
        self.assertEqual(a["tail"].tolist(), ["normal", "normal", "extreme"])
        self.assertTrue(
            a.drop(columns="bp").equals(label(df.assign(bp=-99), x).drop(columns="bp"))
        )

    def test_weights(self):
        q = pd.DataFrame(
            dict(
                date=[1] * 3,
                venue=["a", "a", "b"],
                bp=0.0,
                net17=-1.0,
                net29=1.0,
                net43=1.0,
                joint=[1.0, 1.0, 5.0],
                fixed=0.0,
                direct=0.0,
                vol=["low", "low", "high"],
            )
        )
        d = daily(losses(q)).iloc[0]
        self.assertEqual(d.net, 1.0)
        self.assertEqual(d.gap, 2.0)
        self.assertEqual(d.switch_gain, 2.0)

    def test_resampling(self):
        x = np.arange(73.0, dtype=float).reshape(-1, 1)
        x[::4] = np.nan
        for block in [7, 14, 28]:
            idx = (
                np.random.default_rng(17).integers(
                    73, size=(100, (73 + block - 1) // block)
                )[:, :, None]
                + np.arange(block)
            ).reshape(100, -1)[:, :73] % 73
            np.testing.assert_allclose(
                resample(x, block, 100), np.nanmean(x[idx], axis=1)
            )
