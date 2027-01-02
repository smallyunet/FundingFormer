import pandas as pd
from pathlib import Path


def load(prefix, s):
    files = list(Path(".").glob(prefix + f"fold-??-?-36-{s}.csv.gz"))
    assert len(files) == 6
    return (
        pd.concat([pd.read_csv(p, keep_default_na=False) for p in files])
        .set_index("row")
        .sort_index()
    )


base = load("", 0)
tree = (base.pred - base.bp).abs()
net = (sum(load("w32-", s).pred for s in (17, 29, 43)) / 3 - base.bp).abs()
q = pd.DataFrame(dict(fam=base.fam, tree=tree, net=net, gain=tree - net))
t = (
    q.groupby("fam")
    .agg(
        rows=("net", "size"),
        tree_mae=("tree", "mean"),
        net_mae=("net", "mean"),
        gain=("gain", "mean"),
        total=("gain", "sum"),
    )
    .sort_values("total", ascending=False)
)
t["without_this_pct"] = (
    (q.gain.sum() - t.total) / (tree.sum() - t.tree_mae * t.rows) * 100
)
print(t.head().round(5))
print(
    "median gain",
    t.gain.median(),
    "without top 3",
    100 * (q.gain.sum() - t.total.head(3).sum()) / tree[~q.fam.isin(t.index[:3])].sum(),
)
t.to_csv("assets.csv")
