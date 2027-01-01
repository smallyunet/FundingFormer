import unittest
from compare import compare
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from panel import synthetic, windows, match, split, FEATURES, KEY
from settlements import daily, HOUR, DAY
from model import fit, predict, save, load
from benchmark import baselines


class Checks(unittest.TestCase):
    def setUp(self):
        self.df = synthetic()

    def test_no_future(self):
        a = self.df.iloc[:9].copy()
        a.bp = np.arange(9)
        w = windows(a)
        self.assertEqual(
            w[FEATURES].values.tolist(), [list(range(7)), list(range(1, 8))]
        )
        self.assertEqual(w.bp.tolist(), [7, 8])
        self.assertTrue(windows(a.drop(index=2)).empty)

    def test_bad_rows(self):
        a = self.df.iloc[:10].copy()
        with self.assertRaises(ValueError):
            windows(pd.concat([a, a]))
        a.loc[0, "bp"] = np.inf
        with self.assertRaises(ValueError):
            windows(a)

    def test_isolation(self):
        a = windows(self.df)
        tr, val = split(a, "2026-10-01", "2026-11-01")
        self.assertFalse(set(tr.fam) & set(val.fam))
        self.assertLess(tr.date.max(), val.date.min())
        self.assertFalse(set(a[a.fold >= 8].fam) & set(tr.fam))
        s, x = match(tr, "east", 17)
        pd.testing.assert_frame_equal(s[KEY], x[KEY])
        self.assertEqual(set(s.venue), {"east"})
        self.assertNotIn("east", set(x.venue))
        with self.assertRaises(ValueError):
            match(s, "east", 17)

    def test_boundaries(self):
        a = pd.DataFrame(
            dict(
                venue="east",
                id="a",
                fam="f",
                time_ms=[DAY, DAY + 8 * HOUR + 3, DAY + 16 * HOUR, DAY * 2],
                rate=[0.2, 0.0001, 0.0002, -0.0001],
            )
        )
        self.assertAlmostEqual(daily(a).bp.item(), 2)
        self.assertTrue(daily(a.drop(index=1)).empty)
        self.assertTrue(daily(a.drop(index=0)).empty)
        with self.assertRaises(ValueError):
            daily(pd.concat([a, a]))

    def test_paired_errors(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for group, delta in [("S", 1), ("X", 3)]:
                folder = path / f"east-{group}"
                folder.mkdir()
                frame = self.df.iloc[:14].copy()
                frame["model"] = frame.bp + delta
                frame["control"] = frame.bp + 2
                frame.to_csv(folder / "predictions.csv.gz", index=False)
            diffs = compare(path, "model", "control")
            np.testing.assert_allclose(diffs.delta_bp, [2, -1, 1])
            frame.iloc[1:].to_csv(folder / "predictions.csv.gz", index=False)
            with self.assertRaises(AssertionError):
                compare(path, "model", "control")

    def test_fit_and_reload(self):
        torch.set_num_threads(2)
        a = windows(self.df).iloc[:160]
        x = a[FEATURES].to_numpy()
        y = a.bp.to_numpy()
        out = baselines(x, y, x[:2], 17)
        self.assertTrue(
            all(np.isfinite(v).all() and v.shape == (2,) for v in out.values())
        )
        model = fit("nano", x, y, "cpu", 17, 1)
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "weights.npz"
            save(model, file)
            np.testing.assert_allclose(
                predict(model, x[:3]), predict(load("nano", file), x[:3])
            )


if __name__ == "__main__":
    unittest.main()
