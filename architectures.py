"""Transformer encoders for daily and intraday funding histories."""

import torch
from torch import nn
from model import FundingFormer


# Width of the patch projection is independent of the number of payments.
class PatchEncoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.patch = nn.Linear(1 if kind == "daily" else 7, 32)
        self.position = nn.Parameter(torch.randn(1, 7, 32) * 0.025)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    32, 4, 64, 0.0, activation="gelu", batch_first=True
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Linear(32, 1 if kind == "plain" else 6)

    def forward(self, x):
        # Each token holds one completed day. Every token precedes the target.
        daily = x[:, :, 0]
        features = x[:, :, :1] if self.kind == "daily" else x
        h = self.blocks(self.patch(torch.asinh(features / 3)) + self.position)
        y = self.out(h[:, -1])
        mid = daily.median(1).values
        if self.kind == "plain":
            return mid + 3 * y[:, 0]
        # Learn a mixture of forecast anchors plus a free additive correction.
        latest = daily[:, -1] if self.kind == "daily" else x[:, -1, 3] * 3
        anchors = torch.stack(
            (daily[:, -1], mid, daily.mean(1), latest, torch.zeros_like(mid)), dim=1
        )
        return (y[:, :5].softmax(1) * anchors).sum(1) + 3 * y[:, 5]


def build(kind):
    if kind == "nano":
        return FundingFormer("nano")
    if kind not in ("daily", "plain", "patch"):
        raise ValueError(kind)
    return PatchEncoder(kind)


def forward(model, kind, x):
    return model(x[:, :, 0] if kind == "nano" else x)
