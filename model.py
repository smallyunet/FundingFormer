"""Small residual forecasters. Inputs and outputs are in daily bp."""

import torch
from torch import nn
import numpy as np

SIZES = {"nano": (64, 2), "tiny": (128, 5), "small": (384, 6)}


class FundingFormer(nn.Module):
    def __init__(self, size):
        super().__init__()
        if size == "mlp":
            self.net = nn.Sequential(
                nn.Linear(7, 312),
                nn.GELU(),
                nn.Linear(312, 312),
                nn.GELU(),
                nn.Linear(312, 1),
            )
        else:
            width, layers = SIZES[size]
            self.proj = nn.Linear(1, width)
            self.pos = nn.Parameter(torch.randn(1, 7, width) * 0.02)
            self.encoder = nn.Sequential(
                *[
                    nn.TransformerEncoderLayer(
                        width,
                        width // 32,
                        width * 4,
                        0.0,
                        activation="gelu",
                        batch_first=True,
                    )
                    for _ in range(layers)
                ]
            )
            self.head = nn.Linear(width, 1)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 7:
            raise ValueError("Expected seven daily values per window")
        # Residual around the window median. The target is never an input.
        z = torch.asinh(x / 3)
        if hasattr(self, "net"):
            delta = self.net(z)
        else:
            delta = self.head(
                self.encoder(self.proj(z.unsqueeze(-1)) + self.pos)[:, -1]
            )
        return x.median(dim=1).values + 3 * delta.squeeze(-1)


def fit(size, x, y, device, seed, epochs):
    torch.manual_seed(seed)
    model = FundingFormer(size).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.00015 if size == "small" else 0.0005, foreach=False
    )
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            idx = order[start : start + 128]
            u = torch.tensor(x[idx], dtype=torch.float32, device=device)
            t = torch.tensor(y[idx], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = (model(u) - t).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.cpu().eval()


def save(model, path):
    np.savez(
        path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    )


def load(size, path):
    model = FundingFormer(size)
    with np.load(path, allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    return model.eval()


@torch.no_grad()
def predict(model, x):
    return np.concatenate(
        [model(t).numpy() for t in torch.as_tensor(x, dtype=torch.float32).split(128)]
    )
