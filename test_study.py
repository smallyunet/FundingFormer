import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from lightgbm import Booster

from architectures import build, forward
from study import panel, training, neural, tree, tree_features
from confirm import forecast, losses, intervals
from model import save


class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "panel.csv"
        self.a = pd.DataFrame(
            dict(
                venue="v",
                fam="ABC",
                id="v-ABC",
                date=pd.date_range("2026-09-23", periods=10),
                bp=np.arange(10),
                r0=0,
                r1=0,
                r2=np.arange(10),
                n0=0,
                n1=0,
                n2=1,
            )
        )

    def test_contract_order_and_gaps(self):
        self.a.iloc[::-1].to_csv(self.file, index=False)
        a, x = panel(self.file)
        self.assertEqual(a.bp.tolist(), [7, 8, 9])
        self.assertEqual(x[0, :, 0].tolist(), list(range(7)))
        self.a.drop(index=3).to_csv(self.file, index=False)
        self.assertTrue(panel(self.file)[0].empty)

    def test_bad_intraday(self):
        for col, value in [("n2", 0), ("bp", 88), ("n0", -0.5)]:
            b = self.a.copy()
            b[col] = value
            b.to_csv(self.file, index=False)
            with self.assertRaises(ValueError):
                panel(self.file)

    def test_dev_rejects_mixed_file(self):
        a = pd.concat([self.a.assign(id=str(i), fam=str(i)) for i in range(100)])
        a.to_csv(self.file, index=False)
        with self.assertRaises(ValueError):
            training(self.file)

    def test_daily_blind_to_bins(self):
        u = torch.randn(5, 7, 7)
        v = u.clone()
        v[:, :, 1:] += 8
        for kind in ("daily", "nano"):
            net = build(kind).eval()
            torch.testing.assert_close(forward(net, kind, u), forward(net, kind, v))

    def test_roundtrip(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(70, 7, 7))
        y = rng.normal(size=70)
        t = x[:3]
        _, pred, tmodel = next(tree((x, y), t, 5, [3]))
        tmodel.booster_.save_model(str(self.root / "tree.txt"))
        self.assertIsInstance(Booster(model_file=str(self.root / "tree.txt")), Booster)
        self.assertEqual(tree_features(t, "daily").shape, (3, 7))
        for cfg in (0, 2, 4, 6):
            _, est, net = next(neural((x, y), t, cfg, [1], 17, "cpu"))
            save(net, self.root / "net.npz")
            tp, npred = forecast(
                {"tree": {"cfg": 5}, "net": {"cfg": cfg}}, self.root, t
            )
            np.testing.assert_allclose(tp, pred)
            np.testing.assert_allclose(npred, est)

    def test_bootstrap_preserves_equal_date_weights(self):
        a = pd.DataFrame(
            dict(
                date=pd.date_range("2026-11-01", periods=30),
                venue="A",
                fam="p",
                source="S",
                seed=17,
                bp=0,
                net=2,
                tree=1,
                last=4,
            )
        )
        b = pd.concat(
            [a, a.assign(venue="B", net=0), a.assign(venue="B", fam="q", net=0)],
            ignore_index=True,
        )
        out = intervals(losses(b))
        np.testing.assert_allclose(out[["delta", "low", "high"]], 0)
        with self.assertRaises(ValueError):
            losses(pd.concat([a, a]))


class ProtocolTests(unittest.TestCase):
    def test_fit_lock_and_score(self):
        import json
        import contextlib
        import io
        from study_data import demo, split_files
        from study import freeze
        from confirm import refit, score

        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            base = Path(folder)
            split_files(demo(), base / "data")
            dev = base / "data/dev.csv.gz"
            held = base / "data/held.csv.gz"
            # A deterministic fixture chooses the first 5-epoch patch and 20-round tree.
            from study import VENUES, EPOCHS, ROUNDS

            rows = [
                (v, s, m, c, k, float(c != 6) + k / 1000)
                for v in VENUES
                for s in "SX"
                for m in ("tree", "net")
                for c in range(8)
                for k in (EPOCHS if m == "net" else ROUNDS)
            ]
            df = pd.DataFrame(
                rows, columns=["venue", "src", "algo", "cfg", "step", "mae"]
            )
            with self.assertRaises(ValueError):
                freeze(df.iloc[:-1], dev, base, "cpu")
            freeze(df, dev, base, "cpu")
            lock = base / "lock.json"
            self.assertEqual(json.loads(lock.read_text())["net"]["cfg"], 6)
            refit(dev, lock, base / "fits")
            score(held, base / "fits", base / "out")
            self.assertEqual(len(pd.read_csv(base / "out/result.csv")), 3)
            (base / "fits/binance-S-17/tree.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                score(held, base / "fits", base / "out2")
