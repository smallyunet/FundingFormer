from pathlib import Path
import numpy as np, pandas as pd
from functools import lru_cache

seeds = [17, 29, 43]
prev = Path("../lookback")


@lru_cache(None)
def read(m, s):
    files = sorted(Path(".").glob(f"fold-??-?-{m}-{s}.csv.gz"))
    if len(files) != 6:
        return None
    q = (
        pd.concat([pd.read_csv(f, keep_default_na=False) for f in files])
        .set_index("row")
        .sort_index()
    )
    assert q.index.is_unique and q.date.nunique() == 184 and q.fam.nunique() == 48
    assert (q.steps == 10 * ((q.train + 511) // 512)).all()
    if m == 4:
        assert (q.pred == q.early).all()
        for d in "AB":
            old = pd.read_csv(
                prev / f"2026{d}-{s}-14.csv.gz", keep_default_na=False
            ).set_index("row")
            pd.testing.assert_frame_equal(
                q.loc[old.index, old.columns], old, check_exact=True
            )
    else:
        r = read(4, s)
        assert (q.train > r.train).all() and (q.limit == r.steps).all()
    return q


def ci(diff, block=14):
    daily = diff.groupby(base.date).agg(["sum", "size"]).values
    rng = np.random.default_rng(17)
    draws = rng.integers(len(daily), size=(10000, (len(daily) - 1) // block + 1))
    sims = np.zeros((10000, 2))
    for i in range(0, len(daily), block):
        j = (draws[:, i // block, None] + np.arange(min(block, len(daily) - i))) % len(
            daily
        )
        sims += daily[j].sum(1)
    return np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975])


base = read(4, 17)
print("rows", len(base), base.fam.nunique(), base.date.min(), base.date.max())
rows = []
for group in [[17], [29], [43], seeds]:
    for m in [4, 12, 24, 36]:
        frames = [read(m, s) for s in group]
        if any(f is None for f in frames):
            continue
        for q in frames:
            pd.testing.assert_frame_equal(
                q[["date", "bp", "venue", "fam"]],
                base[["date", "bp", "venue", "fam"]],
                check_exact=True,
            )
        for col in ["pred", "early"]:
            for agg in ["single"] if len(group) == 1 else ["mean_loss", "ensemble"]:

                def loss(fs):
                    if agg == "ensemble":
                        return abs(sum(f[col] for f in fs) / len(fs) - base.bp)
                    return sum(abs(f[col] - base.bp) for f in fs) / len(fs)

                err = loss(frames)
                ref = loss([read(4, s) for s in group])
                d = err - ref
                lo, hi = ci(d)
                rows.append(
                    dict(
                        model=str(group[0]) if agg == "single" else agg,
                        mode=col,
                        months=m,
                        mae=err.mean(),
                        pct=d.mean() / ref.mean() * 100,
                        delta=d.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(d.groupby(base.fam).mean() < 0).sum(),
                        low=q.train.min(),
                        high=q.train.max(),
                        **d.groupby(base.venue).mean().to_dict(),
                        **d.groupby(base.date.str[:7]).mean().to_dict(),
                    )
                )
out = pd.DataFrame(rows)
out.to_csv("summary.csv", index=False)
print(out.iloc[:, :9].round(5).to_string(index=False))
