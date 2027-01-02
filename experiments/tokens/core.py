import torch
from torch import nn
import mlx.core as mx
import numpy as np

LENGTH = {d * s: (d, s) for d in [14, 30, 90] for s in [3, 24]}


class Query(nn.Module):
    channels = 2

    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(self.channels, 32)
        self.day = nn.Parameter(torch.randn(90, 32) * 0.025)
        self.hour = nn.Parameter(torch.randn(24, 32) * 0.025)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    32, 4, 64, 0.0, activation="gelu", batch_first=True
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Linear(32, 6)

    def forward(self, x, a):
        d, s = LENGTH[x.shape[1]]
        pos = self.day[-d:, None, :] + self.hour[24 // s - 1 :: 24 // s][None, :, :]
        tokens = self.patch(x) + pos.flatten(0, 1)
        z = tokens[:, -1:]
        for l in self.blocks:
            z = l.norm1(z + l.self_attn(z, tokens, tokens, need_weights=False)[0])
            z = l.norm2(z + l.linear2(nn.functional.gelu(l.linear1(z))))
        y = self.out(z[:, 0])
        return (y[:, :5].softmax(1) * a).sum(1) + 3 * y[:, 5]


def forward(p, x, a):
    def lin(z, k):
        return mx.addmm(p[k + ".bias"], z, p[k + ".weight"].T)

    b, t, _ = x.shape
    d, s = LENGTH[t]
    pos = (
        p["day"][-d:, None, :] + p["hour"][24 // s - 1 :: 24 // s][None, :, :]
    ).reshape(t, 32) + p["patch.bias"]
    z = lin(x[:, -1], "patch") + p["day"][-1] + p["hour"][-1]
    for j in [0, 1]:
        k = f"blocks.{j}."

        def norm(z, t):
            return mx.fast.layer_norm(z, p[k + t + ".weight"], p[k + t + ".bias"], 1e-5)

        qw, kw, vw = mx.split(p[k + "self_attn.in_proj_weight"], 3, axis=0)
        qb, kb, vb = mx.split(p[k + "self_attn.in_proj_bias"], 3, axis=0)
        q = mx.addmm(qb, z, qw.T).reshape(b, 4, 8).transpose(1, 0, 2)
        # Apply shared affine maps before materializing token logits. Key bias cancels in softmax.
        r = (q @ kw.reshape(4, 8, 32)).transpose(1, 0, 2)
        w = mx.softmax(
            ((r @ pos.T) + (r @ p["patch.weight"]) @ x.transpose(0, 2, 1)) * 8**-0.5,
            axis=-1,
        )
        h = (w @ pos + (w @ x) @ p["patch.weight"].T).transpose(1, 0, 2)
        v = (h @ vw.reshape(4, 8, 32).transpose(0, 2, 1)).transpose(1, 0, 2).reshape(
            b, 32
        ) + vb
        z = norm(z + lin(v, k + "self_attn.out_proj"), "norm1")
        g = lin(z, k + "linear1")
        z = norm(z + lin(0.5 * g * (1 + mx.erf(g * 2**-0.5)), k + "linear2"), "norm2")
    y = lin(z, "out")
    return (mx.softmax(y[:, :5], axis=-1) * a).sum(-1) + 3 * y[:, 5]


def loss(p, x, a, y):
    e = forward(p, x, a) - y
    return mx.sqrt(e * e + 0.01).mean()


grad = mx.grad(loss)


@mx.compile
def step(p, m, v, t, x, a, y):
    g = grad(p, x, a, y)
    c = mx.minimum(1.0, 1 / (mx.sqrt(sum((z * z).sum() for z in g.values())) + 1e-6))
    gs = {k: z * c for k, z in g.items()}
    m = {k: 0.9 * m[k] + 0.1 * z for k, z in gs.items()}
    v = {k: 0.999 * v[k] + 0.001 * z * z for k, z in gs.items()}
    t = t + 1
    p = {
        k: z * (1 - 0.002 * 0.01)
        - (0.002 / (1 - 0.9**t)) * m[k] / (mx.sqrt(v[k]) / mx.sqrt(1 - 0.999**t) + 1e-8)
        for k, z in p.items()
    }
    return p, m, v, t


def init(net):
    p = {k: mx.array(t.detach().numpy()) for k, t in net.named_parameters()}
    m = {k: mx.zeros_like(z) for k, z in p.items()}
    return p, m, m, mx.array(0.0)


def train(x, a, y, u, c, seed):
    torch.manual_seed(seed)
    state = init(Query())
    X = mx.array(np.arcsinh(x / 3).astype("float32"))
    A = mx.array(a.astype("float32"))
    Y = mx.array(y.astype("float32"))
    rng = np.random.default_rng(seed)
    for _ in range(10):
        order = rng.permutation(len(y)).astype("int32")
        for j in range(0, len(order), 512):
            i = mx.array(order[j : j + 512])
            state = step(*state, X[i], A[i], Y[i])
            mx.async_eval(state)
        mx.eval(state)
    return np.concatenate(
        [
            np.array(
                forward(
                    state[0],
                    mx.array(np.arcsinh(u[j : j + 512] / 3).astype("float32")),
                    mx.array(c[j : j + 512].astype("float32")),
                )
            )
            for j in range(0, len(u), 512)
        ]
    )


def check():
    for n in sorted(LENGTH):
        torch.manual_seed(17)
        model = Query()
        x = torch.randn(9, n, Query.channels)
        a = torch.randn(9, 5)
        y = torch.randn(9)
        ref = model(x, a)
        torch.sqrt((ref - y) ** 2 + 0.01).mean().backward()
        p = init(model)[0]
        X, A, Y = [mx.array(z.numpy()) for z in (x, a, y)]
        diff = np.max(abs(np.array(forward(p, X, A)) - ref.detach().numpy()))
        g = grad(p, X, A, Y)
        mx.eval(g)
        u = np.concatenate(
            [np.array(g[k]).flatten() for k, v in model.named_parameters()]
        )
        v = np.concatenate([v.grad.numpy().flatten() for v in model.parameters()])
        err = np.linalg.norm(u - v) / np.linalg.norm(v)
        print("check", n, len(v), diff, err, flush=True)
        assert diff < 1e-4 and err < 1e-4
