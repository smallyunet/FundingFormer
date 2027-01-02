from net import Wide
from base import Long
import torch


def inputs(x, device):
    x = torch.tensor(x, dtype=torch.float32)
    d = x[:, -7:, 0]
    a = torch.stack(
        [
            d[:, -1],
            d.median(1).values,
            d.mean(1),
            3 * x[:, -1, 3],
            torch.zeros_like(d[:, 0]),
        ],
        1,
    )
    return torch.asinh(x / 3).to(device), a.to(device)


def model(w):
    return Long(14) if w == 32 else Wide(w)
