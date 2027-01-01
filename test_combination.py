import unittest
import numpy as np
import pandas as pd

from combination import anchors, combine, derivatives, static, boost
from combination_score import MODELS, paired


class CombinationTests(unittest.TestCase):
    def test_anchors_and_head(self):
        x = np.zeros((1, 7, 7))
        x[0, :, 0] = [1, 3, 3, 5, 7, 8, 15]
        x[0, -1, 3] = -1
        a = anchors(x)
        np.testing.assert_allclose(a, [[15, 5, 6, -3, 0]])
        pred, _ = combine(a, np.array([[0, 0, 0, 0, 0, 1.0]]))
        np.testing.assert_allclose(pred, a.mean(1) + 3)

    def test_smooth_loss_gradient(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=(7, 5))
        y = rng.normal(size=7)
        for n in (5, 6):
            raw = rng.normal(size=(7, n))

            def loss(z):
                p, _ = combine(a, z)
                return np.sqrt((p - y) ** 2 + 0.01)

            g, h = derivatives(a, raw, y)
            self.assertTrue((h > 0).all())
            for k in range(n):
                dx = 1e-6 * np.eye(n)[k]
                np.testing.assert_allclose(
                    g[:, k], (loss(raw + dx) - loss(raw - dx)) / 2e-6, atol=1e-8
                )

    def test_learnable(self):
        rng = np.random.default_rng(17)
        a = rng.normal(size=(200, 5))
        y = a[:, 1]
        w = static(a, y)
        self.assertGreater(w[1], 0.999)
        self.assertAlmostEqual(w.sum(), 1)
        for n in (5, 6):
            model = boost(a, a, y, n)
            raw = model.predict(a, raw_score=True, num_threads=2)
            self.assertEqual(raw.shape, (len(y), n))
            pred, _ = combine(a, raw)
            self.assertLess(np.abs(pred - y).mean(), np.abs(a.mean(1) - y).mean() / 2)

    def test_gap(self):
        dates = pd.date_range("2024-05-01", periods=61, name="date")
        daily = pd.DataFrame(2.0, index=dates, columns=MODELS)
        daily["joint"] = 1.0
        table = paired(daily)
        self.assertTrue(
            table.loc[table.model == "joint", ["low", "high", "gap"]].eq(-1).all().all()
        )
        with self.assertRaises(ValueError):
            paired(daily.iloc[1:])
