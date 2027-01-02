import sys, time, os
from pathlib import Path
import pandas as pd, numpy as np, torch
from study import panel, match, tree_features
from random_panels import splits
from combination import anchors, boost, combine
from concurrent.futures import ProcessPoolExecutor

import base
from base import Long, file, spec, init


def train(x, y, u, seed):
    torch.manual_seed(seed)
    n = x.shape[1]
    net = Long(n)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, foreach=False)
    x, y, u = [torch.tensor(t, dtype=torch.float32) for t in (x, y, u)]
    rng = np.random.default_rng(seed)
    chunk = {180: 32, 90: 128, 60: 256}.get(n, 512)
    for _ in range(10):
        for idx in torch.tensor(rng.permutation(len(y))).split(512):
            opt.zero_grad(set_to_none=True)
            for i in idx.split(chunk):
                err = net(x[i]) - y[i]
                (torch.sqrt(err.square() + 0.01).sum() / len(idx)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(z) for z in u.split(chunk)]).numpy()


def task(args):
    a, raw = base.a, base.raw
    year, direction, n, seed = args
    dest = Path(f"{year}{direction}-{seed}-{n}.csv.gz")
    if dest.exists():
        return
    t = time.time()
    _, tr, te = list(splits(spec))[direction == "B"]
    date = pd.Timestamp(year, 11, 1)
    b = a[a.ok & a.date.between(pd.Timestamp(year, 7, 1), pd.Timestamp(year, 12, 31))]
    trainrows = b[(b.date < date) & b.fam.isin(tr)]
    test = b[(b.date >= date) & b.fam.isin(te)].copy()
    assert set(tr).isdisjoint(te)

    def features(frame):
        i = frame.row.values
        return raw[i[:, None] + np.arange(-n, 0)]

    results = []
    for frame in match(trainrows, "binance", 17):
        venue = frame.venue.iloc[0]
        q = test[test.venue == venue][["venue", "fam", "date", "bp", "row"]].copy()
        x, y, u = features(frame), frame.bp.values, features(q)
        assert len(q) > 0 and frame.date.max() < q.date.min()
        if seed:
            q["pred"] = train(x, y, u, seed)
        else:
            model = boost(tree_features(x, "intraday"), anchors(x[:, -7:]), y, 6)
            q["pred"] = combine(
                anchors(u[:, -7:]),
                model.predict(
                    tree_features(u, "intraday"), raw_score=True, num_threads=1
                ),
            )[0]
        q["train"] = len(frame)
        results.append(q)
    r = pd.concat(results)
    assert np.isfinite(r.pred).all()
    r.to_csv(f"tmp-{os.getpid()}-" + str(dest), index=False)
    os.replace(f"tmp-{os.getpid()}-" + str(dest), dest)
    print(dest, len(r), round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    panel(file)
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=init) as pool:
        list(
            pool.map(
                task,
                [
                    (y, d, n, s)
                    for s in map(int, sys.argv[2].split(","))
                    for n in map(int, sys.argv[3].split(","))
                    for y in [2023, 2024, 2025, 2026]
                    for d in "AB"
                ],
            )
        )
