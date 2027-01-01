import unittest
import numpy as np
import pandas as pd

from historical import END, TRAIN, TEST, folds, reduce_events, HOUR
from historical_fetch import parse
from historical_score import METRICS, daily, intervals


class HistoricalTests(unittest.TestCase):
    def test_sources(self):
        rows = parse(
            "deribit",
            "BTC",
            {
                "result": [
                    dict(timestamp=3600000, interest_1h=0.00002, interest_8h=0.002)
                ]
            },
        )
        self.assertEqual(rows, [(3600000, 0.00002)])
        self.assertEqual(parse("kucoin", "BTC", dict(code="200000", data=None)), [])
        with self.assertRaises(ValueError):
            parse(
                "binance", "XRP", [dict(symbol="BTCUSDT", fundingTime=0, fundingRate=0)]
            )

    def test_clock(self):
        t = 1577836800000
        e = [(t + (4 + 8 * i) * HOUR + 1, 0.0001 * i) for i in range(4)]
        q = reduce_events(e, "kucoin", "ETH")
        self.assertEqual(q[0][3], pd.Timestamp("2020-01-01"))
        np.testing.assert_allclose(q[0][4:], [6, 1, 2, 3, 1, 1, 1])
        self.assertEqual(reduce_events(e, "binance", "ETH"), [])
        self.assertEqual(reduce_events(e[:-1], "kucoin", "ETH"), [])
        self.assertEqual(
            reduce_events(e + [(t + 5 * HOUR + 61000, 0.0)], "kucoin", "ETH"), []
        )
        with self.assertRaises(ValueError):
            reduce_events(e + e[:1], "kucoin", "ETH")
        hours = [(t + i * HOUR, 0.00001) for i in range(25)]
        self.assertEqual(len(reduce_events(hours, "deribit", "ETH")), 1)
        self.assertEqual(reduce_events(hours[::2], "deribit", "ETH"), [])

    def test_pair_and_cutoff(self):
        self.assertFalse(set(TRAIN) & set(TEST))
        b = pd.DataFrame(
            [
                ("bybit", TRAIN[0], "2022-10-01"),
                ("binance", TRAIN[0], "2022-10-01"),
                ("binance", TRAIN[1], "2022-10-01"),
                ("kucoin", TEST[0], "2022-12-23"),
                ("bybit", TEST[1], "2022-12-24"),
                ("binance", TRAIN[0], "2022-11-01"),
            ],
            columns=["venue", "fam", "date"],
        )
        b.date = pd.to_datetime(b.date)
        _, date, sets, te = list(folds(b))[-2]
        self.assertEqual([len(x) for x in sets], [1, 1])
        self.assertLess(sets[0].date.max(), date)
        self.assertLess(te.date.max(), END)
        self.assertEqual(te.fam.tolist(), [TEST[0]])

    def test_venue_and_day_weights(self):
        days = pd.date_range("2021-04-01", periods=90)
        q = pd.DataFrame(
            [
                dict(date=d, venue=v, **{k: float(v == "a") for k in METRICS})
                for d in days
                for v in ("a", "a", "b")
            ]
        )
        q = q.iloc[:-1]
        d = daily(q, ["a", "b"])
        self.assertEqual(len(d), 89)
        np.testing.assert_allclose(d.to_numpy(), 0.5)
        self.assertTrue(all(x == 0 for x in intervals(d, ["net", "joint"]).values()))
