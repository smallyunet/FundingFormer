"""P11 tests for chronological isolation, calibration and paired inference."""

import unittest

import numpy as np
import pandas as pd

from adaptive import (
    DEFAULT,
    REF,
    STAGES,
    WEIGHTS,
    apply_policy,
    calibrate,
    inner_splits,
    policy,
    state,
)
from adaptive_score import MODELS, breakdown, intervals, leave_one, losses
from residual_score import daily
from breadth import market


class AdaptiveTests(unittest.TestCase):
    def test_broad_signal_requires_prior_history(self):
        df = pd.MultiIndex.from_product(
            [pd.date_range("2024-01-01", periods=9), list("ABCX")],
            names=["date", "fam"],
        ).to_frame(index=False)
        df["venue"] = "v"
        df["id"] = df.fam
        df["bp"] = np.where(df.date.dt.day == 8, 100.0, 0.0)
        signal = market(df, list("ABC")).loc["v"]
        self.assertEqual(signal.index.min(), pd.Timestamp("2024-01-08"))
        self.assertEqual(signal.iloc[0], 0)
        self.assertEqual(signal.iloc[1], 1)
        # Neither a held-out ticker nor a future target supplies a missing lag.
        incomplete = df[~((df.fam == "A") & (df.date.dt.day == 6))]
        self.assertTrue(market(incomplete, list("ABC")).eq(-1).all())

    def test_state(self):
        x = np.zeros((6, 7, 7))
        x[:, :, 0] = (
            np.array([-1, 1, -1, 1, -1, 1, 0]) * np.repeat([0.0, 2.0, 7.0], 2)[:, None]
        )
        x[1::2, -1, 3] = 5.0
        np.testing.assert_array_equal(state(x), np.arange(6))

    def test_temporal_asset_holdout(self):
        df = pd.MultiIndex.from_product(
            [pd.date_range("2022-01-01", periods=120), list("ABCDEF")],
            names=["date", "fam"],
        ).to_frame(index=False)
        folds = list(inner_splits(df))
        self.assertEqual(len(folds), 4)
        for a, b in folds:
            self.assertLess(a.date.max(), b.date.min())
            self.assertFalse(set(a.fam) & set(b.fam))
        self.assertEqual(len(set().union(*(set(b.index) for a, b in folds))), 56 * 6)

    def test_policy_and_missing_state(self):
        z = np.tile([0.0, 1.0, 2.0, 3.0], (200, 1))
        labels = np.arange(200) % 2
        history = pd.DataFrame(z, columns=STAGES).assign(
            date=pd.date_range("2022-01-01", periods=20).repeat(10),
            state=labels,
            y=3.0 * labels,
        )
        table = policy(history)
        p = apply_policy(z, labels, table)
        self.assertTrue((p.adaptive[labels == 0] < 1).all())
        self.assertTrue((p.adaptive[labels == 1] > 2).all())
        np.testing.assert_allclose(p[WEIGHTS].sum(1), 1.0)
        np.testing.assert_allclose(table[3]["weights"], table[3]["pooled"])
        fallback = policy(history.iloc[:4])
        np.testing.assert_allclose(fallback[0]["weights"], DEFAULT)
        np.testing.assert_allclose(apply_policy(z, labels, fallback).adaptive, 1.0)
        np.testing.assert_allclose(p.adaptive, (1 - p.w0) + (p.w80 + p.w160) + p.w160)
        self.assertTrue(
            np.array_equal(
                apply_policy(z[:1], labels[:1], table).adaptive, p.adaptive[:1]
            )
        )

    def test_equal_date_weight(self):
        dates = pd.date_range("2022-01-01", periods=10)
        h = pd.DataFrame(np.tile([0.0, 1.0, 2.0, 3.0], (50, 1)), columns=STAGES).assign(
            date=dates.repeat(5), y=np.arange(50) % 4
        )
        v = pd.concat([h] + [h.iloc[:5]] * 10, ignore_index=True)
        np.testing.assert_allclose(calibrate(h)[0], calibrate(v)[0], atol=1e-7)

    def test_seed_pairing(self):
        q = pd.DataFrame(0.0, index=range(1), columns=MODELS + ["bp"])
        q[REF] = [0.0, -6.0, 0.0, 6.0]
        e = losses(q)
        self.assertEqual(e.mix[0], 2.0)
        self.assertEqual(e.mix3[0], 0.0)
        self.assertEqual(e.net[0], 4.0)

    def test_group_and_deletion(self):
        records = []
        for day in pd.date_range("2025-01-01", periods=2):
            for venue in ["a", "b"]:
                for split in ["i", "j"]:
                    for fam in "AB" if day.day == 1 or venue == "a" else "A":
                        records.append(
                            dict(
                                date=day,
                                venue=venue,
                                split=split,
                                fam=fam,
                                state=int(fam == "A"),
                                source="a",
                                window="w",
                                adaptive=0.0,
                                fixed20=float(venue == "a"),
                                mix=1.0,
                                pooled=0.0,
                                volatility=0.0,
                                scaled=0.0,
                                convex=0.0,
                                placebo=0.0,
                                multiplier=1.0,
                                move=0.0,
                                move20=0.0,
                                change=0.0,
                                w0=0.0,
                                w20=1.0,
                                w80=0.0,
                                w160=0.0,
                            )
                        )
        p = pd.DataFrame(records)
        a = pd.DataFrame(breakdown(p, "test"))
        np.testing.assert_allclose(a.groupby("kind").mass.sum(), 1)
        np.testing.assert_allclose(a.groupby("kind").contribution_fixed20.sum(), 0.5)
        for r in leave_one(p, "test"):
            d = daily(p[p.fam != r["drop"]], ["a", "b"], 2)
            self.assertEqual(r["days"], len(d))
            self.assertAlmostEqual(r["fixed20"], d.fixed20.mean())

    def test_bonferroni(self):
        d = pd.DataFrame(
            1.0, index=pd.date_range("2022-01-01", periods=100), columns=MODELS
        )
        d["adaptive"] = 0.5
        c = pd.DataFrame(intervals(d, "new"))
        self.assertEqual(set(c[c.level == 0.9875].contrast), {"fixed20", "mix"})
        self.assertAlmostEqual(c[c.contrast == "mix"].lo.min(), 0.5)
