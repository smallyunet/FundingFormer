"""Mechanistic diagnostics on paired rolling predictions and saved models."""

import argparse
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import softmax
import torch

from ablation import restore, SEEDS
from combination import anchors
from extremes import batches, KEY, MIXERS
from study import tree_features, digest


@torch.no_grad()
def raw(net, x):
    t = torch.as_tensor(x, dtype=torch.float32)
    z = torch.asinh(t / 3)
    if net.mixer == "flat":
        result = net.flat(z.flatten(1))
    else:
        result = net.out(net.blocks(net.patch(z) + net.position)[:, -1])
    return result.numpy().astype(float)


def parts(a, r):
    return (a * softmax(r[:, :5], axis=1)).sum(1), 3 * r[:, 5]


def swaps(y, tree, net):
    a, b = tree
    c, d = net
    l00 = abs(a + b - y)
    l10 = abs(c + b - y)
    l01 = abs(a + d - y)
    l11 = abs(c + d - y)
    return (l00 - l10 + l01 - l11) / 2, (l00 - l01 + l10 - l11) / 2


def flags(x, y, u, target):
    low, high = x[:, :, 0].min(), x[:, :, 0].max()
    lo, hi = y.min(), y.max()
    return dict(
        lag_out=((u[:, :, 0] < low) | (u[:, :, 0] > high)).any(1),
        target_out=(target < lo) | (target > hi),
        lo=lo,
        hi=hi,
        lag_lo=low,
        lag_hi=high,
    )


def analyze(old, run, training, p, u):
    x, y = training
    target = p.bp.to_numpy()
    lo, hi = y.min(), y.max()
    info = flags(x, y, u, target)
    a = anchors(u)
    info["anchor_out"] = ((a < lo) | (a > hi)).any(1)
    tree = lgb.Booster(model_file=str(old / "joint.txt"))
    plain = lgb.Booster(model_file=str(old / "direct.txt"))

    def logits(z):
        return tree.predict(tree_features(z, "intraday"), raw_score=True, num_threads=2)

    def direct(z):
        return plain.predict(tree_features(z, "intraday"), num_threads=2)

    tree_raw = logits(u)
    base, corr = parts(a, tree_raw)
    np.testing.assert_allclose(base + corr, p.joint, atol=1e-7)
    np.testing.assert_allclose(direct(u), p.direct, atol=1e-7)
    result = p[
        KEY + ["source", "fold_start", "bp", "vol", "tail", "sd", "joint", "direct"]
    ].copy()
    info.update(
        joint_base=base,
        joint_res=corr,
        joint_acap=parts(a.clip(lo, hi), tree_raw)[0] + corr,
    )
    stress = []
    for scale in [1, 2, 4]:
        active = p.vol.eq("high").to_numpy()
        if not active.any():
            continue
        z = u[active].copy()
        z[:, :, :4] *= scale
        b = anchors(z)
        left, right = parts(b, logits(z))
        row = dict(
            run=old.name,
            scale=scale,
            n=len(z),
            direct=abs(direct(z)).mean(),
            joint=abs(left + right).mean(),
            joint_base=abs(left).mean(),
            joint_res=abs(right).mean(),
        )
        stress.append((row, z, b))
    for name in ["net"] + MIXERS:
        for seed in SEEDS:
            key = f"{name}{seed}"
            path = old if name == "net" else run
            model = restore(
                path / (key + ".npz"),
                "attention" if name == "net" else name,
                "adaptive",
            )
            r = raw(model, u)
            left, right = parts(a, r)
            pred = left + right
            if name == "net":
                np.testing.assert_allclose(pred, p[key], atol=2e-5, rtol=2e-6)
                info["gate" + str(seed)], info["res" + str(seed)] = swaps(
                    target, (base, corr), (left, right)
                )
            info[key] = pred
            info[key + "_base"] = left
            info[key + "_res"] = right
            info[key + "_acap"] = parts(a.clip(lo, hi), r)[0] + right
            for row, z, b in stress:
                scaled_base, r2 = parts(b, raw(model, z))
                for suffix, val in [
                    ("", scaled_base + r2),
                    ("_base", scaled_base),
                    ("_res", r2),
                ]:
                    col = name + suffix
                    row[col] = row.get(col, 0) + abs(val).mean() / len(SEEDS)
    return result.assign(**info), [row for row, _, _ in stress]


def run(data, folder, controls, out):
    spec = json.loads((controls / "manifest.json").read_text())
    if spec["data"] != digest(data) or any(
        digest(controls / k) != h for k, h in spec["models"].items()
    ):
        raise ValueError("Panel or controls changed")
    out.mkdir(exist_ok=False)
    frames = []
    rows = []
    for old, training, p, u in batches(data, folder):
        result, stress = analyze(old, controls / old.name, training, p, u)
        frames.append(result)
        rows.extend(stress)
        print(old.name, len(result), flush=True)
    pd.concat(frames).to_csv(out / "parts.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(out / "stress.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "folder", "controls", "out"]:
        parser.add_argument(key, type=Path)
    torch.set_num_threads(3)
    run(**vars(parser.parse_args()))
