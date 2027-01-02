from pathlib import Path
import numpy as np, pandas as pd

prev = Path("../history")


def read(files):
    q = (
        pd.concat([pd.read_csv(f, keep_default_na=False) for f in files])
        .set_index("row")
        .sort_index()
    )
    assert (
        len(q) == 16353
        and q.index.is_unique
        and q.date.nunique() == 184
        and np.isfinite(q.pred).all()
    )
    return q


base = read(sorted(prev.glob("fold-??-?-24-17.csv.gz")))


def pred(n, h, s):
    fs = sorted(Path(".").glob(f"out-{n}-{h}-{s}-*.csv.gz"))
    if len(fs) != 6:
        return None
    q = read(fs)
    cols = ["date", "venue", "fam", "bp", "train"]
    pd.testing.assert_frame_equal(q[cols], base[cols], check_exact=True)
    return q.pred


def ci(d):
    daily = d.groupby(base.date).agg(["sum", "size"]).values
    rng = np.random.default_rng(17)
    draws = rng.integers(184, size=(10000, 14))
    sims = np.zeros((10000, 2))
    for i in range(0, 184, 14):
        j = (draws[:, i // 14, None] + np.arange(min(14, 184 - i))) % 184
        sims += daily[j].sum(1)
    return np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975])


hours = np.load("hours.npy", mmap_mode="r")
cnt = hours[:, :, 1].sum(1)
masks = {}
loss = {}
for n in [14, 30, 90]:
    masks[n] = (cnt[base.index.values[:, None] + np.arange(-n, 0)] > 3).any(1)
    for h in [8, 1, 24]:
        ps = []
        for s in [0, 17, 29, 43]:
            p = pred(n, h, s)
            if p is None:
                continue
            loss[n, h, str(s) if s else "tree"] = abs(p - base.bp)
            if s:
                ps.append(p)
        if len(ps) == 3:
            loss[n, h, "single"] = sum(abs(p - base.bp) for p in ps) / 3
            loss[n, h, "ensemble"] = abs(sum(ps) / 3 - base.bp)
rows = []
comp = []
for (n, h, k), err in loss.items():
    mask = masks[n]
    rows.append(
        dict(
            days=n,
            hours=h,
            model=k,
            mae=err.mean(),
            fast_n=mask.sum(),
            fast=err[mask].mean(),
            regular=err[~mask].mean(),
            **err.groupby(base.venue).mean().to_dict(),
        )
    )
    if k in ("17", "29", "43"):
        continue
    refs = []
    if k != "tree":
        refs.append((n, min(h, 8), "tree"))
    if h == 1:
        refs.append((n, 8, k))
    if h != 24:
        refs.append((n, 24, k))
    if n != 14:
        refs.append((14, h, k))
    if n == 90:
        refs.append((30, h, k))
    for ref in refs:
        if ref not in loss:
            continue
        d = err - loss[ref]
        lo, hi = ci(d)
        comp.append(
            dict(
                days=n,
                hours=h,
                model=k,
                ref_days=ref[0],
                ref_hours=ref[1],
                reference=ref[2],
                delta=d.mean(),
                pct=d.mean() / loss[ref].mean() * 100,
                lo=lo,
                hi=hi,
                fast=d[mask].mean(),
                regular=d[~mask].mean(),
                wins=(d.groupby(base.fam).mean() < 0).sum(),
                **d.groupby(base.venue).mean().to_dict(),
                **d.groupby(base.date.str[:7]).mean().to_dict(),
            )
        )
out = pd.DataFrame(rows)
out.to_csv("summary.csv", index=False)
pd.DataFrame(comp).to_csv("pairs.csv", index=False)
print(
    out.pivot(index=["days", "hours"], columns="model", values="mae")
    .round(5)
    .to_string()
)
