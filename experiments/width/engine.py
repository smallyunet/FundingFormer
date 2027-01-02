import time

import mlx.core as mx
import torch
from prep import inputs, model
import numpy as np


def forward(p, x, a):
    def lin(x, k):
        return mx.addmm(p[k + ".bias"], x, p[k + ".weight"].T)

    h = lin(x, "patch") + p["position"]
    b, n, w = h.shape
    for j in [0, 1]:
        k = f"blocks.{j}."

        def norm(x, t):
            return mx.fast.layer_norm(x, p[k + t + ".weight"], p[k + t + ".bias"], 1e-5)

        q, r, v = mx.split(
            mx.addmm(
                p[k + "self_attn.in_proj_bias"], h, p[k + "self_attn.in_proj_weight"].T
            ),
            3,
            axis=-1,
        )
        q, r, v = [t.reshape(b, n, 4, w // 4).transpose(0, 2, 1, 3) for t in [q, r, v]]
        if j:
            q = q[:, :, -1:, :]
            h = h[:, -1:, :]
        att = mx.fast.scaled_dot_product_attention(q, r, v, scale=(w // 4) ** -0.5)
        h = norm(
            h
            + lin(
                att.transpose(0, 2, 1, 3).reshape(b, -1, w), k + "self_attn.out_proj"
            ),
            "norm1",
        )
        z = lin(h, k + "linear1")
        h = norm(h + lin(0.5 * z * (1 + mx.erf(z * 2**-0.5)), k + "linear2"), "norm2")
    y = lin(h[:, -1], "out")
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


def encode(x):
    return [mx.array(t.numpy()) for t in inputs(x, "cpu")]


if __name__ == "__main__":
    for w in [32, 80, 176, 248]:
        torch.manual_seed(17)
        net = model(w)
        x = torch.randn(512, 14, 7)
        pred = net(x)
        y = torch.randn(512)
        torch.sqrt((pred - y) ** 2 + 0.01).mean().backward()
        state = init(net)
        args = (*encode(x.numpy()), mx.array(y.numpy()))
        diff = mx.max(
            mx.abs(forward(state[0], *args[:2]) - mx.array(pred.detach().numpy()))
        ).item()
        g = grad(state[0], *args)
        mx.eval(g)
        g1 = np.concatenate(
            [np.array(g[k]).flatten() for k, t in net.named_parameters()]
        )
        g0 = np.concatenate([t.grad.numpy().flatten() for t in net.parameters()])
        err = np.linalg.norm(g1 - g0) / np.linalg.norm(g0)
        print(w, "errors", diff, err, flush=True)
        assert diff < 1e-4 and err < 1e-4
        for steps in [2, 60]:
            t = time.time()
            for i in range(steps):
                state = step(*state, *args)
                mx.async_eval(state)
            mx.eval(state)
            print(w, steps, (time.time() - t) / steps, flush=True)
