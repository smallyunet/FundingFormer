"""Forecast combination controls for matched funding panels."""

import argparse
from pathlib import Path
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
import torch

from ablation import fit, SEEDS
from model import save
from study import arrays, digest, match, panel, training, tree, tree_features, VENUES


def anchors(x):
    d = x[:, :, 0]
    return np.column_stack(
        (d[:, -1], np.median(d, 1), d.mean(1), 3 * x[:, -1, 3], np.zeros(len(d)))
    )


def combine(a, raw):
    w = softmax(raw[:, :5], axis=1)
    base = (w * a).sum(1, keepdims=True)
    jac = w * (a - base)
    if raw.shape[1] == 6:
        base = base + 3 * raw[:, 5:]
        jac = np.column_stack((jac, np.full(len(a), 3.0)))
    return base.ravel(), jac


def derivatives(a, raw, y):
    pred, j = combine(a, raw)
    err = (pred - y)[:, None]
    scale = np.sqrt(err**2 + 0.01)
    g = j * err / scale
    # Positive diagonal surrogate, not the indefinite exact Hessian.
    return g, j * j / scale + abs(g) + 1e-4


def boost(f, a, y, n):
    def objective(raw, dataset):
        return derivatives(a, raw, y)

    return lgb.train(
        dict(
            objective=objective,
            num_class=n,
            metric="None",
            num_leaves=15,
            learning_rate=0.05,
            num_threads=2,
            verbosity=-1,
            seed=17,
            force_col_wise=True,
        ),
        lgb.Dataset(f, label=y),
        num_boost_round=160,
    )


def static(a, y):
    def loss(w):
        e = a @ w - y
        s = np.sqrt(e**2 + 0.01)
        return s.mean(), a.T @ (e / s) / len(y)

    result = minimize(
        loss,
        np.full(5, 0.2),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * 5,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        tol=1e-9,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def controls(data, u, run):
    x, y = data
    a, b = anchors(x), anchors(u)
    f, t = [tree_features(v, "intraday") for v in (x, u)]
    weights = static(a, y)
    np.save(run / "weights.npy", weights)

    def residual(base, target, name):
        _, pred, model = next(tree((x, y - base), u, 6, [160]))
        model.booster_.save_model(str(run / (name + ".txt")))
        return target + pred

    base, target = a @ weights, b @ weights
    out = dict(
        combo=target,
        static_tree=residual(base, target, "static"),
        tree=residual(0, 0, "plain"),
    )
    mean, std = f.mean(0), f.std(0)
    std[std < 1e-8] = 1
    z = (f - mean) / std
    r = y - base
    coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (r - r.mean()))
    out["ridge"] = target + r.mean() + (t - mean) / std @ coef
    np.savez(run / "ridge.npz", mean=mean, std=std, coef=coef, intercept=r.mean())
    for n in (5, 6):
        model = boost(f, a, y, n)
        model.save_model(str(run / f"logits{n}.txt"))

        def predict(features, values):
            return combine(
                values, model.predict(features, raw_score=True, num_threads=2)
            )[0]

        if n == 5:
            out["gate"] = predict(t, b)
            out["staged"] = residual(predict(f, a), out["gate"], "staged")
        else:
            out["joint"] = predict(t, b)
    return out


def experiment(year, dev, tests, out):
    if year == 2026:
        tr, _, x = training(dev)
        venues = VENUES
    else:
        tr, x = panel(dev)
        venues = VENUES[:2]
        if tr.date.min() < pd.Timestamp(year, 1, 1) or tr.date.max() >= pd.Timestamp(
            year, 5, 1
        ):
            raise ValueError("Training dates outside Jan-Apr")
    month = 11 if year == 2026 else 5
    dates = pd.date_range(pd.Timestamp(year, month, 1), periods=61)
    panels = [panel(path) for path in tests]
    seen = set(tr.fam)
    for b, _ in panels:
        if seen.intersection(b.fam):
            raise ValueError("Overlapping families")
        seen.update(b.fam)
        for v in venues:
            if set(b.date[b.venue == v]) != set(dates):
                raise ValueError("Calendar mismatch")
    out.mkdir(parents=True, exist_ok=False)
    frames = []
    for v in venues:
        parts = [(b[b.venue == v], u) for b, u in panels]
        query = np.concatenate([arrays(q, u)[0] for q, u in parts])
        meta = pd.concat(
            [q.assign(sample=i) for i, (q, _) in enumerate(parts)], ignore_index=True
        )
        cache = {}
        for seed in SEEDS:
            for src, df in zip("SX", match(tr, v, seed)):
                run = out / f"{v}-{src}-{seed}"
                run.mkdir()
                df[["date", "fam", "id", "venue"]].to_csv(
                    run / "keys.csv.gz", index=False
                )
                data = arrays(df, x)
                key = df.row.to_numpy().tobytes()
                if key not in cache:
                    cache[key] = (run.name, controls(data, query, run))
                origin, pred = cache[key]
                net = fit(data, "attention", "adaptive", seed)
                save(net, run / "attention.npz")
                with torch.no_grad():
                    y = net(torch.tensor(query, dtype=torch.float32)).numpy()
                frames.append(
                    meta[["date", "venue", "fam", "id", "bp", "sample"]].assign(
                        source=src, seed=seed, net=y, trees=origin, **pred
                    )
                )
                print(run.name, len(df), origin, flush=True)
    pd.concat(frames).to_csv(out / "predictions.csv.gz", index=False)
    (out / "inputs.json").write_text(
        json.dumps(
            dict(
                year=year,
                code=digest(__file__),
                train=digest(dev),
                tests=list(map(digest, tests)),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("year", type=int, choices=range(2023, 2027))
    p.add_argument("out", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("tests", type=Path, nargs="+")
    torch.set_num_threads(3)
    experiment(**vars(p.parse_args()))
