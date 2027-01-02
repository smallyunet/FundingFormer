from pathlib import Path
from score import load, base, names, seeds, ci, out
import numpy as np, pandas as pd

assert len(out) == 104 and len(list(Path(".").glob("*fold*.csv.gz"))) == 312
assert len(base) == 16353 and base.date.nunique() == 184 and base.fam.nunique() == 48
assert set(base.venue) == {"binance", "bybit"}
loss = {}
for m in (4, 12, 24, 36):
    for w in (0, 32, 80, 176, 248):
        ps = [load(w, m, s).pred for s in (seeds if w else [0])]
        assert all(np.isfinite(p).all() and p.std() > 0 for p in ps)
        loss[m, w] = abs(sum(ps) / len(ps) - base.bp)
rows = []
for (m, w), d in loss.items():
    for r in [(4, w), (36, 0), (36, 32)]:
        if (m, w) == r:
            continue
        ref = loss[r]
        delta = d - ref
        lo, hi = ci(delta)
        mask = ~base.date.str.startswith("2026-08")
        rows.append(
            dict(
                model=names[w],
                months=m,
                reference=names[r[1]],
                ref_months=r[0],
                delta=delta.mean(),
                pct=delta.mean() / ref.mean() * 100,
                lo=lo,
                hi=hi,
                without_aug_pct=delta[mask].mean() / ref[mask].mean() * 100,
            )
        )
pd.DataFrame(rows).to_csv("pairs.csv", index=False)
for kind in ("ensemble", "single"):
    part = out[out.kind.isin([kind, "0"]) & (out.model != "CPU18K")]
    print(
        part[
            [
                "months",
                "model",
                "mae",
                "tree_pct",
                "tree_lo",
                "tree_hi",
                "small_pct",
                "small_lo",
                "small_hi",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
