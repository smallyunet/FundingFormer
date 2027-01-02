import score as s
import pandas as pd
from itertools import combinations

assert len(s.out) == 40
base = s.base


def errors(m, col):
    return abs(sum(s.read(m, k)[col] for k in s.seeds) / 3 - base.bp)


rows = []
for small, large in combinations([4, 12, 24, 36], 2):
    for col in ["pred", "early"]:
        a, b = errors(small, col), errors(large, col)
        d = b - a
        lo, hi = s.ci(d)
        rest = ~base.date.str.startswith("2026-08")
        prev = base.date < "2026-11-01"
        rows.append(
            dict(
                months=large,
                reference=small,
                mode=col,
                delta=d.mean(),
                pct=100 * d.mean() / a.mean(),
                lo=lo,
                hi=hi,
                without_aug=100 * d[rest].mean() / a[rest].mean(),
                jul_oct=100 * d[prev].mean() / a[prev].mean(),
                nov_dec=100 * d[~prev].mean() / a[~prev].mean(),
                **d.groupby(base.venue).mean().to_dict(),
            )
        )
out = pd.DataFrame(rows)
out.to_csv("paired.csv", index=False)
print(out.round(5).to_string(index=False))
