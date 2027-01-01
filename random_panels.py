"""Repeated complementary holdouts on the fixed rolling universe."""

import argparse
import hashlib
import json
import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from ablation import fit, SEEDS
from combination import anchors, combine, derivatives, static
from rolling import label, windows
from study import VENUES, arrays, digest, match, panel, tree_features

DRAWS = range(801, 806)


def splits(spec):
    names = sorted((spec["external_train"] + " " + spec["external_test"]).split())
    if len(set(names)) != 48 or len(names) != 48:
        raise ValueError("Require 48 distinct families")
    seen = set()
    for seed in DRAWS:
        shuffled = np.random.default_rng(seed).permutation(names).tolist()
        for direction, idx in zip("AB", [0, 24]):
            train = sorted(shuffled[idx : idx + 24])
            if tuple(train) in seen:
                raise ValueError("Repeated split")
            seen.add(tuple(train))
            yield str(seed) + direction, train, sorted(set(names) - set(train))


def smooth(raw, y):
    err = raw - y
    scale = np.sqrt(err**2 + 0.01)
    g = err / scale
    return g, 1 / scale + abs(g) + 1e-4


def trees(x, y, u):
    a, b = anchors(x), anchors(u)
    w = static(a, y)
    f, t = [tree_features(v, "intraday") for v in (x, u)]
    d = x[:, :, 0]
    h = u[:, :, 0]
    z = (d - d.mean(0)) / d.std(0).clip(1e-6)
    beta = np.linalg.solve(z.T @ z + np.eye(7) * len(y) * 0.01, z.T @ (y - y.mean()))
    intercept, slope = np.linalg.lstsq(
        np.column_stack([np.ones(len(x)), d[:, -1]]), y, rcond=None
    )[0]
    result = dict(
        last=b[:, 0],
        median=b[:, 1],
        latest=b[:, 3],
        equal=b.mean(1),
        convex=b @ w,
        ar1=intercept + slope * h[:, -1],
        ridge=y.mean() + (h - d.mean(0)) / d.std(0).clip(1e-6) @ beta,
    )
    params = dict(
        num_leaves=15,
        learning_rate=0.05,
        num_threads=1,
        verbosity=-1,
        seed=17,
        force_col_wise=True,
        metric="None",
    )

    def train(features, target, obj, rounds, **kwargs):
        return lgb.train(
            dict(params, objective=obj, **kwargs),
            lgb.Dataset(features, label=target),
            num_boost_round=rounds,
        )

    def predict(model, features, n):
        return model.predict(features, num_iteration=n, raw_score=True, num_threads=1)

    for name, base, offset in [("direct", 0, 0), ("fixed", a @ w, b @ w)]:
        result[name] = offset + predict(
            train(f, y - base, "regression_l1", 160), t, 160
        )
    model = train(f, y, lambda scores, data: smooth(scores, y), 960)
    for n in [160, 960]:
        result[f"smooth{n}"] = predict(model, t, n)
    for name, features, query, fraction in [
        ("joint", f, t, 1.0),
        ("raw", x.reshape(len(x), -1), u.reshape(len(u), -1), 1.0),
        ("sub", f, t, 0.8),
    ]:
        model = train(
            features,
            y,
            lambda scores, data: derivatives(a, scores, y),
            160,
            num_class=6,
            feature_fraction=fraction,
        )
        result[name] = combine(b, predict(model, query, 160))[0]
        if name == "joint":
            result["short"] = combine(b, predict(model, query, 26))[0]
    return result


def predict(data, u):
    start = time.perf_counter()
    result = trees(*data, u)
    cut = time.perf_counter()
    query = torch.as_tensor(u, dtype=torch.float32)
    for seed in SEEDS:
        net = fit(data, "attention", "adaptive", seed)
        with torch.no_grad():
            result[f"net{seed}"] = net(query).numpy()
    if not np.isfinite(np.column_stack(list(result.values()))).all():
        raise ValueError("Nonfinite prediction")
    return result, cut - start, time.perf_counter() - cut


def run(data, spec, out, draw):
    torch.set_num_threads(1)
    b, x = panel(data)
    if set(b.venue) != set(VENUES[:2]):
        raise ValueError("Need Binance and Bybit")
    for tag, train, test in splits(json.loads(spec.read_text())):
        if not tag.startswith(str(draw)):
            continue
        dest = out / tag
        dest.mkdir(exist_ok=True, parents=True)
        meta = dict(
            train=train,
            test=test,
            data=digest(data),
            code=digest(__file__),
            deps={
                f: digest(Path(__file__).with_name(f + ".py"))
                for f in [
                    "rolling",
                    "ablation",
                    "study",
                    "combination",
                    "panel",
                    "architectures",
                ]
            },
        )
        lock = dest / "split.json"
        if lock.exists() and json.loads(lock.read_text()) != meta:
            raise ValueError("Changed experiment")
        lock.write_text(json.dumps(meta, indent=2))
        for start, date, end in windows():
            month = date.strftime("%Y-%m")
            file = dest / (month + ".csv.gz")
            check = dest / (month + ".json")
            if check.exists():
                if digest(file) != json.loads(check.read_text())["predictions"]:
                    raise ValueError("Changed file")
                continue
            tr = b[b.fam.isin(train) & b.date.between(start, date, inclusive="left")]
            te = b[b.fam.isin(test) & b.date.between(date, end, inclusive="left")]
            u, _ = arrays(te, x)
            q = label(te[["venue", "fam", "id", "date", "bp"]], u)
            frames = []
            paired = None
            audit = {}
            for v, frame in zip(VENUES[:2], match(tr, "binance", 17)):
                if (
                    not frame.venue.eq(v).all()
                    or set(frame.date)
                    != set(pd.date_range(start, date, inclusive="left"))
                    or set(te.date[te.venue == v])
                    != set(pd.date_range(date, end, inclusive="left"))
                ):
                    raise ValueError("Unbalanced fold")
                keys = frame[["fam", "date"]].to_csv(index=False)
                if frames and keys != paired:
                    raise ValueError("Training mismatch")
                paired = keys
                pred, other_s, net_s = predict(arrays(frame, x), u)
                audit[v] = dict(
                    n=len(frame),
                    keys=hashlib.sha256(keys.encode()).hexdigest(),
                    reference_s=other_s,
                    net_s=net_s,
                )
                frames.append(q.assign(source=np.where(q.venue == v, "S", "X"), **pred))
            pd.concat(frames).to_csv(file, index=False)
            audit["predictions"] = digest(file)
            check.write_text(json.dumps(audit))
            print(
                tag,
                month,
                len(q),
                round(
                    sum(
                        r["net_s"] + r["reference_s"] for r in list(audit.values())[:2]
                    ),
                    2,
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["data", "spec", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("draw", choices=DRAWS, type=int)
    run(**vars(p.parse_args()))
