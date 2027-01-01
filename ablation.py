"""Fixed-budget attention and prediction-head controls for FundingFormer."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from architectures import PatchEncoder
from model import save
from study import arrays, digest, match, panel, training, tree, VENUES

SEEDS = (17, 29, 43)
VARIANTS = [
    (m, h)
    for m in ["attention", "uniform", "flat"]
    for h in ["median", "adaptive", "static"]
    if not (m == "flat" and h == "static")
]


class UniformMix(nn.Module):
    """Replace QK attention by fixed 1/T weights while retaining Wv and Wo."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        w, b = layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias
        width = layer.self_attn.embed_dim
        self.value_weight = nn.Parameter(w[2 * width :].detach().clone())
        self.value_bias = nn.Parameter(b[2 * width :].detach().clone())
        self.projection = layer.self_attn.out_proj
        del layer.self_attn

    def forward(self, h):
        context = F.linear(h.mean(1, keepdim=True), self.value_weight, self.value_bias)
        h = self.layer.norm1(h + self.projection(context))
        return self.layer.norm2(h + self.layer.linear2(F.gelu(self.layer.linear1(h))))


class Control(PatchEncoder):
    """All variants retain the same residual scale and seven-day input."""

    def __init__(self, mixer, head):
        super().__init__("patch")
        if (mixer, head) not in VARIANTS:
            raise ValueError("Unknown ablation")
        self.mixer = mixer
        self.head_kind = head
        if mixer == "uniform":
            self.blocks = nn.Sequential(*(UniformMix(layer) for layer in self.blocks))
        elif mixer == "flat":
            del self.patch, self.position, self.blocks
            self.flat = nn.Sequential(
                nn.Linear(49, 108),
                nn.GELU(),
                nn.Linear(108, 108),
                nn.GELU(),
                nn.Linear(108, 6),
            )
            del self.out
        if head == "static":
            self.logits = nn.Parameter(torch.zeros(5))

    def forward(self, x):
        if self.mixer == "attention" and self.head_kind == "adaptive":
            return super().forward(x)
        z = torch.asinh(x / 3)
        if self.mixer == "flat":
            y = self.flat(z.flatten(1))
        else:
            y = self.out(self.blocks(self.patch(z) + self.position)[:, -1])
        d = x[:, :, 0]
        mid = d.median(1).values
        if self.head_kind == "median":
            return mid + 3 * y[:, 5]
        anchors = torch.stack(
            (d[:, -1], mid, d.mean(1), 3 * x[:, -1, 3], torch.zeros_like(mid)), 1
        )
        logits = self.logits[None, :] if self.head_kind == "static" else y[:, :5]
        return (logits.softmax(1) * anchors).sum(1) + 3 * y[:, 5]


def fit(data, mixer, head, seed, epochs=10):
    torch.manual_seed(seed)
    net = Control(mixer, head)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, foreach=False)
    x, y = [torch.tensor(a, dtype=torch.float32) for a in data]
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for first in range(0, len(y), 512):
            i = torch.tensor(order[first : first + 512])
            err = net(x[i]) - y[i]
            loss = torch.sqrt(err.square() + 0.01).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return net.eval()


def restore(file, mixer, head):
    net = Control(mixer, head)
    with np.load(file, allow_pickle=False) as weights:
        net.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    return net.eval()


def fit_panel(path, out, external=False):
    if external:
        tr, x = panel(path)
        if tr.date.min() < pd.Timestamp("2025-01-01") or tr.date.max() >= pd.Timestamp(
            "2025-05-01"
        ):
            raise ValueError("Unexpected training period")
        venues = VENUES[:2]
    else:
        tr, _, x = training(path)
        venues = VENUES
    out.mkdir(exist_ok=False, parents=True)
    for venue in venues:
        for seed in SEEDS:
            for src, frame in zip("SX", match(tr, venue, seed)):
                run = out / f"{venue}-{src}-{seed}"
                run.mkdir()
                frame[["venue", "fam", "id", "date"]].to_csv(
                    run / "keys.csv.gz", index=False
                )
                data = arrays(frame, x)
                _, _, model = next(tree(data, data[0][:10], 6, [160]))
                model.booster_.save_model(str(run / "tree.txt"))
                for mixer, head in VARIANTS:
                    net = fit(data, mixer, head, seed)
                    file = run / f"{mixer}_{head}.npz"
                    save(net, file)
                    with torch.no_grad():
                        u = torch.tensor(data[0][:16], dtype=torch.float32)
                        torch.testing.assert_close(
                            net(u), restore(file, mixer, head)(u)
                        )
                print(run.name, len(frame), flush=True)
    spec = dict(
        train=digest(path),
        venues=venues,
        seeds=SEEDS,
        external=external,
        families=sorted(tr.fam.unique()),
        files={str(p.relative_to(out)): digest(p) for p in sorted(out.glob("*/*"))},
    )
    (out / "manifest.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    fit_panel(args.data, args.out, args.external)
