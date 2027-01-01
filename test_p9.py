import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

import prospective as p
import score_p9 as s
from candidate import groups


class Protocol(unittest.TestCase):
    def test_clock(self):
        o = p.ORIGINS[0]
        self.assertEqual(p.stamp(o), "20270102T00")
        self.assertEqual(p.stamp(p.ORIGINS[-1]), "20270401T00")
        self.assertNotIn(p.PILOT, p.ORIGINS)
        self.assertEqual(p.stamp(p.END), "20270405T00")
        for offset, expected in [
            (179999, False),
            (180000, True),
            (2699999, True),
            (2700000, False),
        ]:
            self.assertEqual(p.window(o + offset, o, "pred"), expected)
        self.assertFalse(p.window(o + p.DAY, o, "labels"))
        self.assertTrue(p.window(o + p.DAY + 180000, o, "labels"))
        self.assertFalse(p.window(o + 4 * p.DAY, o, "labels"))
        self.assertEqual(len(set(sum(groups().values(), []))), 48)

    def test_atomic(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p"
            h = p.write_once(path, dict(value=1))
            with self.assertRaises(FileExistsError):
                p.write_once(path, dict(value=2))
            self.assertEqual(p.digest(path), h)

    def test_grid(self):
        for o in (p.PILOT, p.ORIGINS[0]):
            seq = [
                dict(
                    symbol="BTCUSDT",
                    fundingTime=o + i * 8 * p.HOUR + 1,
                    fundingRate="0.0001",
                )
                for i in range(-21, 1)
            ]

            def raw(a):
                return dict(
                    status=200,
                    body=json.dumps(a),
                    received=o + 180000,
                    params=dict(limit=1000),
                )

            x, first = p.blocks(raw(seq), o, "pred", "binance", "BTC")
            self.assertIsNone(first)
            np.testing.assert_allclose(x, [[3, 1, 1, 1, 1, 1, 1]] * 7)
            for bad in (
                seq[1:],
                seq[:-1],
                seq + seq[:1],
                seq + [dict(seq[-1], fundingTime=o + p.HOUR)],
                seq[:-1] + [dict(seq[-1], fundingRate="nan")],
            ):
                with self.assertRaises(ValueError):
                    p.blocks(raw(bad), o, "pred", "binance", "BTC")
            a = [
                dict(
                    symbol="BTCUSDT",
                    fundingRateTimestamp=str(o + i * 8 * p.HOUR - 1),
                    fundingRate="0.0001",
                )
                for i in range(4)
            ]
            b = raw(dict(retCode=0, result=dict(list=a[::-1])))
            b["received"] += p.DAY
            y, first = p.blocks(b, o, "labels", "bybit", "BTC")
            self.assertEqual(first, o + 8 * p.HOUR - 1)
            self.assertAlmostEqual(y[0, 0], 3)

    def test_endpoints(self):
        f = dict(net17=1, net29=-1, net43=0, last=0, direct=1, joint=0)
        np.testing.assert_allclose(
            s.losses(dict(S=f, X=f), 0), [2 / 3, 0, 1 / 3, 0, 1, 0, 0]
        )
        x = np.tile([2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0], (90, 1))
        self.assertEqual(s.evaluate(x, 8640)["decision"], "pass")
        self.assertEqual(s.evaluate(x, 7343)["decision"], "inconclusive")
        x[:, 1] = 1
        self.assertEqual(s.evaluate(x, 8640)["decision"], "not established")
        x[:16] = np.nan
        self.assertFalse(s.evaluate(x, 8640)["coverage_pass"])


class EndToEnd(unittest.TestCase):
    def test_embargo_and_pairing(self):
        from unittest.mock import patch
        from contextlib import ExitStack
        import candidate

        o = p.ORIGINS[0]
        f = dict(net17=1.0, net29=2.0, net43=3.0, joint=1.0, direct=2.0, last=2.0)

        def example(task):
            _, kind, _, fam = task
            indices = range(-21, 1) if kind == "pred" else range(4)
            body = [
                dict(
                    symbol=fam + "USDT",
                    fundingTime=o + i * 8 * p.HOUR,
                    fundingRate="0.0001",
                )
                for i in indices
            ]
            return task, dict(
                status=200,
                body=json.dumps(body),
                received=p.now(),
                params=dict(limit=1000),
            )

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            for obj, key, val in [
                (p, "ROOT", Path(tmp)),
                (p, "fetch", example),
                (candidate, "verify", lambda w: None),
                (s, "verify", lambda w: None),
                (s, "MARKETS", ["binance"]),
                (s, "groups", lambda: {"A": ["BTC"]}),
                (p, "now", lambda: o + 180000),
            ]:
                stack.enter_context(patch.object(obj, key, val))
            for obj in (candidate, s):
                stack.enter_context(
                    patch.object(obj, "predict", return_value={"S": f, "X": f})
                )
            p.collect([(o, "pred", "binance", "BTC")], "test")
            with patch.object(p, "now", return_value=o + p.DAY + 180000):
                p.collect([(o, "labels", "binance", "BTC")], "test")
            with self.assertRaises(ValueError):
                s.report("test", final=True)
            self.assertNotIn("primary", s.report("test"))
            with patch.object(p, "now", return_value=p.END):
                out = s.report("test", final=True)
                self.assertEqual(
                    out["dates"][p.stamp(o)]["coverage"]["binance"]["eligible"], 1
                )
                self.assertEqual(out["primary"]["decision"], "inconclusive")
