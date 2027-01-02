from pathlib import Path
import pandas as pd
import numpy as np


def load(s, n):
    files = sorted(Path(".").glob(f"202[3-6][AB]-{s}-{n}.csv.gz"))
    assert len(files) == 8
    q = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files]).sort_values(
        "row"
    )
    assert len(q) == 22573 and q.row.is_unique
    return q.set_index("row")


def ci(delta, block=14):
    a = delta.groupby(level="date").agg(["sum", "size"]).values.reshape(4, 61, 2)
    rng = np.random.default_rng(17)
    sims = np.zeros((10000, 2))
    for year in a:
        j = (rng.integers(61, size=(10000, 60 // block + 1, 1)) + np.arange(block)) % 61
        sims += year[j.reshape(10000, -1)[:, :61]].sum(1)
    return np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975])


base = load(17, 7)
rows = []
for n in (7, 14, 30):
    ps = []
    for s in (17, 29, 43):
        f = load(s, n)
        pd.testing.assert_frame_equal(f.drop(columns="pred"), base.drop(columns="pred"))
        ps.append(f.pred)
    loss = (sum(ps) / 3 - base.bp).abs()
    if n == 7:
        ref = loss
    d = loss - ref
    lo, hi = ci(pd.Series(d.values, index=base.date))
    rows.append(
        dict(
            days=n,
            lo=lo,
            hi=hi,
            mae=loss.mean(),
            pct=100 * d.mean() / ref.mean(),
            families_better=(d.groupby(base.fam).mean() < 0).sum(),
            **d.groupby(base.date.str[:4]).mean().to_dict(),
            **d.groupby(base.venue).mean().to_dict(),
        )
    )
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("ensemble.csv", index=False)
