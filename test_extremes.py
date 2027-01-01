import unittest

import numpy as np
import torch
from ablation import Control
from combination import anchors
from mechanisms import flags, parts, raw, swaps


class MechanismTests(unittest.TestCase):
    def test_heads(self):
        x = np.random.default_rng(17).normal(size=(32, 7, 7)) * 100
        for name in ("attention", "uniform", "flat"):
            net = Control(name, "adaptive").eval()
            gate, res = parts(anchors(x), raw(net, x))
            with torch.no_grad():
                expected = net(torch.tensor(x, dtype=torch.float32)).numpy()
            np.testing.assert_allclose(gate + res, expected, rtol=2e-6, atol=2e-5)

    def test_swaps(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([-4.0, 4.0, 2.0])
        c = np.zeros_like(a)
        for other in [(a, c), (c, b), (b, a)]:
            gate, res = swaps(a, (a, b), other)
            np.testing.assert_allclose(gate + res, abs(b) - abs(sum(other) - a))
            if other[0] is a:
                np.testing.assert_allclose(gate, 0)
            if other[1] is b:
                np.testing.assert_allclose(res, 0)

    def test_inputs_and_labels(self):
        x = np.zeros((2, 7, 7))
        x[1, :, 0] = 3
        y = np.array([-1, 2])
        u = x.copy()
        u[0, 1, 0] = -2
        target = np.array([2, -3])
        f = flags(x, y, u, target)
        np.testing.assert_array_equal(f["lag_out"], [True, False])
        np.testing.assert_array_equal(f["target_out"], [False, True])
        np.testing.assert_array_equal(
            flags(x, y, u, target * 100)["lag_out"], f["lag_out"]
        )

    def test_anchors_scale_with_fixed_logits(self):
        x = np.random.default_rng(17).normal(size=(5, 7, 7))
        r = np.ones((5, 6))
        a, b = parts(anchors(x), r)
        x[:, :, :4] *= 4
        c, d = parts(anchors(x), r)
        np.testing.assert_allclose(4 * a, c)
        np.testing.assert_allclose(b, d)
