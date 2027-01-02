from pathlib import Path
import os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import base as b
from study import match, panel
from random_panels import splits


from combination import anchors, boost, combine
from study import tree_features


width: int = 0  # Set by the network runner before a nonzero seed is used.


def train(x, y, u, seed, limit):
    model = boost(tree_features(x, "intraday"), anchors(x[:, -7:]), y, 6)
    pred = combine(
        anchors(u[:, -7:]),
        model.predict(tree_features(u, "intraday"), raw_score=True, num_threads=1),
    )[0]
    return pred, pred, 160


def task(args):
    month, direction, m, seed = args
    dest = Path(
        (f"w{width}-" if seed else "")
        + f"fold-{month:02}-{direction}-{m}-{seed}.csv.gz"
    )
    if dest.exists():
        return
    t = time.time()
    _, tr, te = list(splits(b.spec))[direction == "B"]
    date = pd.Timestamp(2026, month, 1)
    a = b.a[b.a.ok]
    test = a[
        a.date.between(date, date + pd.DateOffset(months=2), inclusive="left")
        & a.fam.isin(te)
    ]
    assert set(tr).isdisjoint(te)

    def frames(length):
        start = date - pd.DateOffset(months=length)
        rows = a[a.date.between(start, date, inclusive="left") & a.fam.isin(tr)]
        paired = match(rows, "binance", 17)
        for frame in paired:
            assert set(frame.date) == set(pd.date_range(start, date, inclusive="left"))
        return paired

    def features(f):
        return b.raw[f.row.values[:, None] + np.arange(-14, 0)]

    results = []
    for frame, short in zip(frames(m), frames(4)):
        assert set(short.row) <= set(frame.row)
        venue = frame.venue.iloc[0]
        q = test[test.venue == venue][["venue", "fam", "date", "bp", "row"]].copy()
        assert frame.date.max() < q.date.min() and not set(q.fam) & set(frame.fam)
        limit = 10 * ((len(short) + 511) // 512)
        q["pred"], q["early"], q["steps"] = train(
            features(frame), frame.bp.values, features(q), seed, limit
        )
        q["limit"] = limit
        q["train"] = len(frame)
        results.append(q)
    r = pd.concat(results)
    assert np.isfinite(r[["pred", "early"]]).all().all()
    r.to_csv("tmp-" + str(dest), index=False)
    os.replace("tmp-" + str(dest), dest)
    print(
        dest,
        len(r),
        len(frame),
        limit,
        r.steps.iloc[0],
        round(time.time() - t, 1),
        flush=True,
    )


if __name__ == "__main__":
    panel(b.file)
    with ProcessPoolExecutor(2, initializer=b.init) as pool:
        list(
            pool.map(
                task,
                [
                    (mo, d, m, s)
                    for s in [0]
                    for m in [4, 12, 24, 36]
                    for mo in [11, 7, 9]
                    for d in "AB"
                ],
            )
        )
