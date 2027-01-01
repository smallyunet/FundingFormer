from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd

from combination import derivatives
from fusion_audit import weighted, cancellation
from fusion_score import (
    TREE,
    errors,
    aggregate,
    contrasts,
    interval,
    check_panel,
    leave_one,
    replication,
)
from random_panels import smooth, splits, windows


class FusionTests(unittest.TestCase):
    def test_repeated_complements(self):
        spec = json.loads(Path(__file__).with_name("original.json").read_text())
        seq = list(splits(spec))
        self.assertEqual(len(seq), 10)
        for (_, train, test), (_, reverse, hold) in zip(seq[::2], seq[1::2]):
            self.assertFalse(set(train) & set(test))
            self.assertEqual(len(train), 24)
            self.assertEqual(hold, train)
            self.assertEqual(reverse, test)
        self.assertEqual(len({tuple(t) for _, _, t in seq}), 10)
        self.assertTrue(
            pd.Series([k for _, _, t in seq for k in t]).value_counts().eq(5).all()
        )

    def test_same_smooth_surrogate(self):
        y = np.array([0.0, -1.0, 3.0, 12.0])
        raw = np.array([-2.0, 0.0, 3.0, 11.0])
        g, h = smooth(raw, y)
        self.assertTrue((h > 0).all())

        def f(p):
            return np.sqrt((p - y) ** 2 + 0.01)

        np.testing.assert_allclose(g, (f(raw + 1e-5) - f(raw - 1e-5)) / 2e-5, atol=1e-8)
        # Unit Jacobian is the same update as an anchor at unit local slope.
        a = np.tile([5.0, 0.0, 0.0, 0.0, -5.0], (len(y), 1))
        logits = np.zeros((len(y), 5))
        gj, hj = derivatives(a, logits, y - raw)
        np.testing.assert_allclose(g, gj[:, 0])
        np.testing.assert_allclose(h, hj[:, 0])

    def example(self):
        _, a, b = next(windows())
        p = pd.MultiIndex.from_product(
            [
                pd.date_range(a, b, inclusive="left"),
                ["binance", "bybit"],
                ["A", "B"],
                ["S", "X"],
            ],
            names=["date", "venue", "fam", "source"],
        ).to_frame(index=False)
        p["id"] = p.venue + p.fam
        p[TREE] = 0.0
        return p.assign(
            bp=0.0, net17=2.0, net29=-2.0, net43=2.0, joint=-2.0, raw=2.0, vol="low"
        )

    def test_average_forecasts_before_losses(self):
        p = self.example()
        e = errors(p)
        self.assertAlmostEqual(e.net.iloc[0], 2.0)
        self.assertAlmostEqual(e.mix.iloc[0], 2 / 3)
        self.assertAlmostEqual(e.two_net.iloc[0], 2 / 3)
        self.assertAlmostEqual(e.two_tree.iloc[0], 0.0)
        self.assertAlmostEqual(e.raw_mix.iloc[0], 4 / 3)
        self.assertAlmostEqual(e.balanced_mix.iloc[0], 1.0)
        self.assertAlmostEqual(e.switch.iloc[0], 2.0)
        d = aggregate(e, p)
        self.assertAlmostEqual(contrasts(d)["joint-mix"].mean(), 4 / 3)
        tab = interval(d, "example", [14])
        self.assertAlmostEqual(tab[0][4], 4 / 3)
        self.assertAlmostEqual(tab[0][6], 0.975)
        self.assertAlmostEqual(tab[2][6], 0.95)

    def test_joint_replication_criterion(self):
        p = self.example()
        d = aggregate(errors(p), p)
        d["net"] = 2.0
        d["joint"] = 2.0
        d["mix"] = 1.0
        stacked = pd.concat(
            [
                d.assign(split=f"{i}{direction}")
                for i in range(801, 806)
                for direction in "AB"
            ]
        )
        ci = pd.DataFrame(
            [
                dict(scope=scope, contrast=key, block=14, lower=0.1)
                for scope in ["all", "2023"]
                for key in ["joint-mix", "net-mix"]
            ]
        )
        self.assertTrue(replication(stacked, ci).passes.all())
        ci.loc[0, "lower"] = 0.0
        self.assertFalse(replication(stacked, ci).passes.iloc[0])
        ci.loc[0, "lower"] = 0.1
        stacked.loc[stacked.split.isin(["801A", "801B"]), "net"] = 0.0
        stacked.loc[stacked.split.isin(["802A", "802B"]), "joint"] = 0.0
        self.assertFalse(replication(stacked, ci).passes.any())

    def test_cancellation(self):
        p = self.example()
        p = p[~((p.venue == "bybit") & (p.fam == "A"))].copy()
        p.loc[p.venue == "binance", "joint"] = 3.0
        e = errors(p)
        ref = aggregate(e, p)
        check = weighted(p)
        for name in ("net", "mix", "joint"):
            np.testing.assert_allclose(check[name], ref[name])
        m = cancellation(p[p.venue == "bybit"])
        np.testing.assert_allclose(m.opposite, 2 / 3)
        np.testing.assert_allclose(m.cancel, 4 / 3)

    def test_paired_rows_and_loo(self):
        p = self.example()
        _, a, b = next(windows())
        check_panel(p, ["C"], ["A", "B"], a, b)
        for bad in (
            p.iloc[1:],
            p.iloc[:-8],
            pd.concat([p, p.iloc[:1]]),
            p.assign(fam="C"),
        ):
            with self.assertRaises(ValueError):
                check_panel(bad, ["C"], ["A", "B"], a, b)
        p.loc[p.fam == "B", "joint"] = 5
        m = errors(p)
        loo = leave_one(m, p)
        self.assertAlmostEqual(loo.loc["A", "joint"], 5.0)
        self.assertAlmostEqual(loo.loc["B", "joint"], 2.0)
