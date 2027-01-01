import unittest
import pandas as pd
import torch
from ablation import Control
from ablation_score import MODELS, summarize
from architectures import PatchEncoder


class Ablations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        self.x = torch.randn(12, 7, 7)

    @torch.no_grad()
    def test_uniform_equals_zero_queries_and_keys(self):
        torch.manual_seed(17)
        full = PatchEncoder("patch").eval()
        torch.manual_seed(17)
        uniform = Control("uniform", "adaptive").eval()
        for layer in full.blocks:
            att = layer.self_attn
            att.in_proj_weight[: 2 * att.embed_dim].zero_()
            att.in_proj_bias[: 2 * att.embed_dim].zero_()
        torch.testing.assert_close(full(self.x), uniform(self.x))

    @torch.no_grad()
    def test_heads(self):
        ref = PatchEncoder("patch").eval()
        full = Control("attention", "adaptive").eval()
        full.load_state_dict(ref.state_dict())
        torch.testing.assert_close(full(self.x), ref(self.x))
        for kind in ["median", "static", "adaptive"]:
            net = Control("attention", kind).eval()
            net.out.weight.zero_()
            net.out.bias.zero_()
            net.out.bias[5] = 1
            d = self.x[:, :, 0]
            mid = d.median(1).values
            anchor = (
                mid
                if kind == "median"
                else (mid + d[:, -1] + d.mean(1) + 3 * self.x[:, -1, 3]) / 5
            )
            torch.testing.assert_close(net(self.x), anchor + 3)

    def test_paired_gain(self):
        dates = pd.date_range("2026-11-01", periods=16, name="date")
        daily = pd.DataFrame(1.0, index=dates, columns=MODELS)
        daily["tree"] = 3.0
        daily["uniform_adaptive"] = 0.0
        table = summarize(daily)
        for key, expected in [("tree_gain", 2), ("attention_gain", -1)]:
            self.assertTrue(
                table.loc[table.contrast == key, ["gain", "low", "high"]]
                .eq(expected)
                .all()
                .all()
            )
        with self.assertRaises(ValueError):
            summarize(daily.drop(dates[7]))
