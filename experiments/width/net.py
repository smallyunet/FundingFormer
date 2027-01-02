import torch
from torch import nn
from base import Long


class Wide(Long):
    def __init__(self, w):
        nn.Module.__init__(self)
        self.patch = nn.Linear(7, w)
        self.position = nn.Parameter(torch.randn(1, 14, w) * 0.025)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    w, 4, w * 2, 0.0, activation="gelu", batch_first=True
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Linear(w, 6)
