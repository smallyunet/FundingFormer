from pathlib import Path
import numpy as np, pandas as pd
from study import match, panel
from combination import anchors, boost, combine
import base as b
from random_panels import splits
import time, os


def init():
    global hours, coarse
    panel(b.file)
    b.init()
    hours = np.load("hours.npy", mmap_mode="r")
    coarse = hours.reshape(len(hours), 3, 8, 2).sum(2)
    assert np.isfinite(hours).all()


def folds():
    for month in [7, 9, 11]:
        date = pd.Timestamp(2026, month, 1)
        start = date - pd.DateOffset(months=24)
        a = b.a[b.a.ok]
        for tag, tr, te in list(splits(b.spec))[:2]:
            assert set(tr).isdisjoint(te)
            rows = a[a.date.between(start, date, inclusive="left") & a.fam.isin(tr)]
            test = a[
                a.date.between(date, date + pd.DateOffset(months=2), inclusive="left")
                & a.fam.isin(te)
            ]
            pairs = []
            for frame in match(rows, "binance", 17):
                assert set(frame.date) == set(
                    pd.date_range(start, date, inclusive="left")
                )
                q = test[test.venue == frame.venue.iloc[0]][
                    ["venue", "fam", "date", "bp", "row"]
                ].copy()
                assert frame.date.max() < q.date.min()
                q["train"] = len(frame)
                pairs.append((frame, q))
            yield f"{month:02}{tag[-1]}", pairs


def features(f, n, h):
    idx = f.row.values[:, None] + np.arange(-n, 0)
    x = (hours if h == 1 else coarse)[idx].reshape(len(f), -1, 2)
    np.testing.assert_allclose(
        x.reshape(len(x), n, -1, 2)[:, :, :, 0].sum(-1), b.raw[idx, 0], atol=1e-8
    )
    a = anchors(b.raw[idx[:, -7:]])
    return (x.reshape(len(f), n, 6) if h == 24 else x), a


def tree(x, a, y, u, c, seed):
    def flat(z):
        return z.reshape(len(z), -1).astype("float32")

    model = boost(flat(x), a, y, 6)
    return combine(c, model.predict(flat(u), raw_score=True, num_threads=1))[0]


def run(trainer, seeds, hours_per_token=(8, 1)):
    init()
    for seed in seeds:
        for n in [14, 30, 90]:
            for h in hours_per_token:
                for tag, pairs in folds():
                    dest = Path(f"out-{n}-{h}-{seed}-{tag}.csv.gz")
                    if dest.exists():
                        continue
                    t = time.time()
                    res = []
                    for frame, q in pairs:
                        x, a = features(frame, n, h)
                        u, c = features(q, n, h)
                        q["pred"] = trainer(x, a, frame.bp.values, u, c, seed)
                        assert np.isfinite(q.pred).all()
                        res.append(q)
                        del x, u
                    pd.concat(res).to_csv("tmp-" + str(dest), index=False)
                    os.replace("tmp-" + str(dest), dest)
                    print(dest, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    run(tree, [0])
