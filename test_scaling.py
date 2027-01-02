import unittest

import numpy as np
import pandas as pd

from scaling import SIZES, VENUES, roster, subset
from scaling_score import interval


class ScalingTests(unittest.TestCase):
    def test_nested_and_balanced(self):
        pool = pd.MultiIndex.from_product(
            [VENUES, range(260), pd.date_range("2026-09-26", periods=24)],
            names=["venue", "fam", "date"],
        ).to_frame(index=False)
        plan = roster(pool, 1201)
        self.assertTrue(plan.fam.is_unique)
        previous = set()
        for size in SIZES:
            full = subset(pool, plan, size, False)
            self.assertTrue(previous < set(full.fam))
            previous = set(full.fam)
            self.assertEqual(len(full), 24 * size)
            if size >= 64:
                fixed = subset(pool, plan, size, True)
                self.assertEqual(set(fixed.fam), previous)
                self.assertEqual(len(fixed), 1536)
                self.assertTrue(fixed.groupby(["venue", "date"]).size().eq(16).all())
        with self.assertRaises(ValueError):
            roster(pool[pool.fam < 255], 1201)

    def test_paired_constant(self):
        np.testing.assert_allclose(interval(np.full(61, -0.35)), [-0.35, -0.35])
