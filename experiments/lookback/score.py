import numpy as np, pandas as pd
from pathlib import Path


def read(s, n):
    paths = sorted(Path(".").glob(f"202[3-6][AB]-{s}-{n}.csv.gz"))
    if len(paths) != 8:
        return None
    q = (
        pd.concat([pd.read_csv(p, keep_default_na=False) for p in paths])
        .set_index(["date", "venue", "fam", "row", "bp", "train"])
        .sort_index()
    )
    assert (
        len(q) == 22573
        and q.index.get_level_values("row").is_unique
        and np.isfinite(q.pred).all()
    )
    return abs(q.pred - q.index.get_level_values("bp"))


base = read(17, 7)


def ci(delta, block=14):
    a = delta.groupby(level="date").agg(["sum", "size"]).values.reshape(4, 61, 2)
    rng = np.random.default_rng(17)
    sims = np.zeros((10000, 2))
    for year in a:
        j = (rng.integers(61, size=(10000, 60 // block + 1, 1)) + np.arange(block)) % 61
        sims += year[j.reshape(10000, -1)[:, :61]].sum(1)
    return np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975])


rows = []
for seeds in [[17], [29], [43], [17, 29, 43], [0]]:
    for n in (7, 14, 30, 60, 90, 180):
        vals = [read(s, n) for s in seeds]
        if any(v is None for v in vals):
            continue
        assert all(v.index.equals(base.index) for v in vals)
        loss = sum(vals) / len(vals)
        if n == 7:
            ref = loss
        diff = loss - ref
        lo, hi = ci(diff)
        rows.append(
            dict(
                seeds="+".join(map(str, seeds)),
                days=n,
                mae=loss.mean(),
                change=diff.mean(),
                pct=100 * diff.mean() / ref.mean(),
                lo=lo,
                hi=hi,
                **diff.groupby(diff.index.get_level_values("date").str[:4])
                .mean()
                .to_dict(),
                **diff.groupby(level="venue").mean().to_dict(),
            )
        )
out = pd.DataFrame(rows)
print(out.round(5).to_string(index=False))
out.to_csv("summary.csv", index=False)
