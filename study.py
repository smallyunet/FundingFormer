"""Development sweep for matched forecasting experiments."""

import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from panel import fold, match
from architectures import build, forward

FIELDS = ["bp", "r0", "r1", "r2", "n0", "n1", "n2"]
VENUES = ["binance", "bybit", "mexc", "okx"]
RATES = [0.0005, 0.002]
CONFIGS = [(kind, lr) for kind in ["nano", "daily", "plain", "patch"] for lr in RATES]
EPOCHS = [5, 10, 15, 20, 25, 30, 35, 40]
# Each family has eight variants, each evaluated at eight checkpoints.
TREES = [
    (form, leaves, lr)
    for form in ["daily", "intraday"]
    for leaves in (7, 15)
    for lr in (0.05, 0.12)
]
ROUNDS = [20, 40, 60, 80, 100, 120, 140, 160]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def panel(path):
    a = pd.read_csv(
        path, keep_default_na=False, dtype={"id": str, "fam": str, "venue": str}
    )
    a.date = pd.to_datetime(a.date, format="%Y-%m-%d")
    if a.duplicated(["id", "date"]).any() or not np.isfinite(a[FIELDS]).all().all():
        raise ValueError("Invalid contract day")
    if a.groupby("id")[["fam", "venue"]].nunique().gt(1).any().any():
        raise ValueError("Unstable contract ID")
    if not np.allclose(a.bp, a[["r0", "r1", "r2"]].sum(1), atol=1e-7):
        raise ValueError("Invalid daily sum")
    counts = a[["n0", "n1", "n2"]].values
    if (
        (counts < 0).any()
        or (counts % 1 != 0).any()
        or (counts.sum(1) == 0).any()
        or ((counts == 0) & (a[["r0", "r1", "r2"]].values != 0)).any()
    ):
        raise ValueError("Invalid settlement counts")
    a = a.sort_values(["id", "date"]).reset_index(drop=True)
    ok = (a.date - a.groupby("id").date.shift(7)) == pd.Timedelta(days=7)
    b = (
        a[ok]
        .drop_duplicates(["venue", "fam", "date"])
        .sort_values(["venue", "fam", "date"])
        .copy()
    )
    b["fold"] = b.fam.map(fold)
    b["row"] = np.arange(len(b))
    x = a[FIELDS].to_numpy()[b.index.to_numpy()[:, None] + np.arange(-7, 0)]
    return b.reset_index(drop=True), x


def arrays(frame, x):
    return x[frame.row.to_numpy()], frame.bp.to_numpy()


def tree_features(x, form):
    d = x[:, :, 0]
    if form == "daily":
        return d
    return np.column_stack(
        [
            x.reshape(len(x), -1),
            np.median(d, 1),
            d.mean(1),
            d.std(1),
            np.diff(d, axis=1),
            np.diff(x[:, :, 1:4].reshape(len(x), -1), axis=1),
        ]
    )


def tree(data, query, cfg, steps):
    x, y = data
    form, leaves, lr = TREES[cfg]
    model = LGBMRegressor(
        objective="regression_l1",
        learning_rate=lr,
        num_leaves=leaves,
        n_estimators=max(steps),
        n_jobs=2,
        verbosity=-1,
        random_state=17,
    )
    model.fit(tree_features(x, form), y)
    u = tree_features(query, form)
    for n in steps:
        yield n, model.predict(u, num_iteration=n), model


def neural(data, query, cfg, steps, seed, device):
    kind, lr = CONFIGS[cfg]
    torch.manual_seed(seed)
    net = build(kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, foreach=False)
    x, y, t = [
        torch.tensor(a, dtype=torch.float32, device=device) for a in (*data, query)
    ]
    rng = np.random.default_rng(seed)
    for epoch in range(1, max(steps) + 1):
        net.train()
        order = rng.permutation(len(y))
        for first in range(0, len(y), 512):
            idx = torch.tensor(order[first : first + 512], device=device)
            err = forward(net, kind, x[idx]) - y[idx]
            # Smooth absolute error at the origin, in bp.
            loss = torch.sqrt(err.square() + 0.01).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if epoch in steps:
            net.eval()
            with torch.no_grad():
                pred = forward(net, kind, t).cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError(kind)
            yield epoch, pred, net


def training(path):
    a, x = panel(path)
    tr = a[(a.fold < 6) & (a.date < "2026-10-01")]
    val = a[a.fold.isin([6, 7]) & (a.date >= "2026-10-01") & (a.date < "2026-11-01")]
    if tr.empty or val.empty or (a.fold >= 8).any() or (a.date >= "2026-11-01").any():
        raise ValueError("Expected development data only")
    return tr, val, x


def evaluate(y, pred, dates):
    return pd.Series(abs(y - pred)).groupby(dates.to_numpy()).mean().mean()


def sweep(path, out, device):
    tr, val, x = training(path)
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    for venue in VENUES:
        test = val[val.venue == venue]
        u, y = arrays(test, x)
        for src, frame in zip("SX", match(tr, venue, 17)):
            data = arrays(frame, x)
            start = time.monotonic()
            for algo, configs in [("tree", TREES), ("net", CONFIGS)]:
                for cfg in range(len(configs)):
                    gen = (
                        tree(data, u, cfg, ROUNDS)
                        if algo == "tree"
                        else neural(data, u, cfg, EPOCHS, 17, device)
                    )
                    for step, pred, _ in gen:
                        rows.append(
                            dict(
                                venue=venue,
                                src=src,
                                algo=algo,
                                cfg=cfg,
                                step=step,
                                mae=evaluate(y, pred, test.date),
                            )
                        )
                    print(
                        venue,
                        src,
                        algo,
                        cfg,
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
                    pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
    freeze(pd.DataFrame(rows), path, out, device)


def freeze(df, path, out, device):
    protocol = dict(
        dev=digest(path),
        device=device,
        seeds=[17, 29, 43],
        checksums={
            p: digest(Path(__file__).with_name(p))
            for p in ["study.py", "architectures.py", "model.py", "panel.py"]
        },
    )
    for algo, configs in [("tree", TREES), ("net", CONFIGS)]:
        a = df[df.algo == algo]
        if (
            len(a) != 512
            or a.duplicated(["venue", "src", "cfg", "step"]).any()
            or not np.isfinite(a.mae).all()
        ):
            raise ValueError("Incomplete sweep")
        best = a.groupby(["cfg", "step"]).mae.mean().idxmin()
        protocol[algo] = dict(
            cfg=int(best[0]), step=int(best[1]), settings=configs[best[0]]
        )
    (out / "lock.json").write_text(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(3)
    sweep(a.data, a.out, a.device)
