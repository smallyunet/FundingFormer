from pathlib import Path
import numpy as np, pandas as pd
from functools import lru_cache

prior = Path("../history")
names = {0: "LGBM", 32: "18K", 80: "100K", 176: "500K", 248: "1M", -1: "CPU18K"}
seeds = [17, 29, 43]


@lru_cache(None)
def load(w, m, s):
    prefix = f"w{w}-" if w > 0 else ""
    files = sorted(
        (prior if w < 0 else Path(".")).glob(f"{prefix}fold-??-?-{m}-{s}.csv.gz")
    )
    if len(files) != 6:
        return None
    q = (
        pd.concat([pd.read_csv(f, keep_default_na=False) for f in files])
        .set_index("row")
        .sort_index()
    )
    assert len(q) == 16353 and q.index.is_unique and np.isfinite(q.pred).all()
    assert (q.steps == (160 if w == 0 else 10 * ((q.train + 511) // 512))).all()
    if w >= 0:
        cols = ["date", "venue", "fam", "bp", "train"]
        pd.testing.assert_frame_equal(q[cols], load(-1, m, 17)[cols], check_exact=True)
    return q


base = load(-1, 4, 17)


def ci(d):
    daily = d.groupby(base.date).agg(["sum", "size"]).values
    assert len(daily) == 184
    rng = np.random.default_rng(17)
    draws = rng.integers(184, size=(10000, 14))
    sims = np.zeros((10000, 2))
    for i in range(0, 184, 14):
        j = (draws[:, i // 14, None] + np.arange(min(14, 184 - i))) % 184
        sims += daily[j].sum(1)
    return np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975])


rows = []
for m in [4, 12, 24, 36]:
    losses = {}
    for w in names:
        preds = []
        for s in seeds if w else [0]:
            q = load(w, m, s)
            if q is None:
                continue
            assert q.bp.equals(base.bp)
            preds.append(q.pred)
            losses[w, str(s)] = abs(q.pred - base.bp)
        if len(preds) == 3:
            losses[w, "single"] = sum(abs(p - base.bp) for p in preds) / 3
            losses[w, "ensemble"] = abs(sum(preds) / 3 - base.bp)
    for (w, kind), loss in losses.items():
        r = dict(months=m, model=names[w], kind=kind, mae=loss.mean())
        for ref, k, label in [(0, "0", "tree"), (32, kind, "small")]:
            if (ref, k) not in losses or ref == w or not w:
                continue
            d = loss - losses[ref, k]
            r[label + "_delta"] = d.mean()
            r[label + "_pct"] = 100 * d.mean() / losses[ref, k].mean()
            if kind in ("single", "ensemble"):
                r[label + "_lo"], r[label + "_hi"] = ci(d)
                r[label + "_wins"] = (d.groupby(base.fam).mean() < 0).sum()
                for venue, v in d.groupby(base.venue):
                    r[label + "_" + venue] = v.mean()
                for month, v in d.groupby(base.date.str[:7]):
                    r[label + "_" + month] = v.mean()
        rows.append(r)
out = pd.DataFrame(rows)
out.to_csv("summary.csv", index=False)
print(
    out.pivot_table(index=["model", "kind"], columns="months", values="mae")
    .round(5)
    .to_string()
)
