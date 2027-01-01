"""P10 training, aggregation, error attribution and inference invariants."""

import unittest

import numpy as np
import pandas as pd

from combination import anchors
from residual_score import MODELS, contributions, daily, intervals, leave_one, loss
from residuals import predict, refit


class Residuals(unittest.TestCase):
    def test_offset_and_cap(self):
        rng = np.random.default_rng(48)
        x = rng.normal(size=(100, 7, 7))
        y = x[:, -1, 0] + rng.normal(size=len(x)) * 0.05
        u = x[:12] * 100
        pred, meta = predict((x, y), u)
        self.assertEqual(set(MODELS), set(pred))
        np.testing.assert_allclose(pred["convex"], anchors(u) @ meta["weights"])
        np.testing.assert_allclose(pred["cap"], pred["fixed"].clip(y.min(), y.max()))
        np.testing.assert_allclose(
            pred["omit"], anchors(u)[:, [0, 1, 2, 4]] @ meta["omit"]
        )
        self.assertGreater(np.max(abs(pred["fixed"])), y.max())

    def test_no_overlap(self):
        train = pd.DataFrame(dict(date=[pd.Timestamp("2022-01-01")], fam=["A"]))
        for date, fam in [("2022-01-01", "B"), ("2022-01-02", "A")]:
            test = pd.DataFrame(dict(date=[pd.Timestamp(date)], fam=[fam]))
            with self.assertRaisesRegex(ValueError, "Leakage"):
                refit([train], None, test, None, ["same"])

    def test_accounting(self):
        q = pd.DataFrame(0.0, index=range(5), columns=MODELS)
        q["bp"] = [2, 2, 2, 0, -1]
        q["fixed"] = [1, 5, -1, 1, -1.5]
        q["fixed20"] = q.fixed / 2
        e = loss(q)
        np.testing.assert_allclose(
            e.convex - e.fixed20, e.gross20 - e.wrong20 - e.overshoot20
        )
        np.testing.assert_allclose(e.move20, e.move / 2)
        np.testing.assert_allclose(e.gross, [1, 0, 0, 0, 0.5])
        np.testing.assert_allclose(e.wrong, [0, 0, 1, 1, 0])
        np.testing.assert_allclose(e.overshoot, [0, 1, 0, 0, 0])
        np.testing.assert_allclose(e.convex - e.fixed, e.gross - e.wrong - e.overshoot)

    def test_weights_and_deletion(self):
        rows = []
        for d in pd.date_range("2021-01-01", periods=2):
            for v in ["a", "b"]:
                for fam in "ABC" if v == "a" else ("AB" if d.day == 1 else "B"):
                    for s in ("L", "R"):
                        for source in ("a", "b"):
                            rows.append(
                                dict(
                                    date=d,
                                    venue=v,
                                    fam=fam,
                                    split=s,
                                    source=source,
                                    window="one",
                                    vol="low",
                                    outside=False,
                                    direct=float(v == "a"),
                                    convex=float(fam == "A"),
                                    fixed=float(fam == "B"),
                                    joint=0.0,
                                    net=0.0,
                                    mix=0.0,
                                    cap=0.0,
                                    feature=0.0,
                                    daily_tree=0.0,
                                    omit_tree=0.0,
                                    gross=0.0,
                                    wrong=0.0,
                                    overshoot=0.0,
                                    improved=0.0,
                                    worse=0.0,
                                    move=0.0,
                                )
                            )
        p = pd.DataFrame(rows)
        d = daily(p, ["a", "b"], 2)
        np.testing.assert_allclose(d.direct, 0.5)
        for r in leave_one(p):
            ref = daily(p[p.fam != r["drop"]], ["a", "b"], 2)
            self.assertEqual(len(ref), r["days"])
            self.assertAlmostEqual(ref.convex.mean(), r["convex"])
            self.assertAlmostEqual(ref.fixed.mean(), r["fixed"])
        parts = pd.DataFrame(contributions(p))
        np.testing.assert_allclose(parts.groupby("kind").weight.sum(), 1.0)
        np.testing.assert_allclose(
            parts.groupby("kind").direct.sum(), (d.direct - d.fixed).mean()
        )

    def test_paired_blocks(self):
        idx = pd.date_range("2021-01-01", periods=90).delete(6)
        d = pd.DataFrame(1.0, index=idx, columns=MODELS)
        d["fixed"] = 0.25
        r = next(intervals(d, "new"))
        self.assertEqual(r["level"], 0.9875)
        self.assertEqual(r["wins"], 89)
        self.assertAlmostEqual(r["lo"], 0.75)
        self.assertAlmostEqual(r["hi"], 0.75)
