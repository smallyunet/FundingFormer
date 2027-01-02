from study import panel, match
from random_panels import splits
from ablation import fit
import base as r
import numpy as np, pandas as pd, torch

r.init()
b, x = panel(r.file)
_, tr, te = next(splits(r.spec))
t = r.a[r.a.ok & r.a.fam.isin(tr) & r.a.date.between("2023-07-01", "2023-10-31")]
f = match(t, "binance", 17)[0]
z = r.raw[f.row.values[:, None] + np.arange(-7, 0)]
q = pd.read_csv("2023A-17-7.csv.gz")
q = q[q.venue == "binance"]
u = r.raw[q.row.values[:, None] + np.arange(-7, 0)]
key = ["venue", "fam", "date"]
assert np.array_equal(z, x[f[key].merge(b, on=key).row])
p = fit((z, f.bp.values), "attention", "adaptive", 17)
with torch.no_grad():
    pred = p(torch.tensor(u, dtype=torch.float32)).numpy()
print("max absolute difference against original", np.max(abs(pred - q.pred)))
np.testing.assert_allclose(pred, q.pred, atol=1e-6, rtol=0)
for n in (7, 14, 30, 60, 90, 180):
    torch.manual_seed(17)
    net = r.Long(n)
    print(n, sum(v.numel() for v in net.parameters()))
    assert net.position.size(1) == n
for y in range(2023, 2027):
    d = b[b.date.between(f"{y}-11-01", f"{y}-12-31")]
    a = r.a[r.a.date.between(f"{y}-11-01", f"{y}-12-31") & r.a.ok]
    print(y, len(d), len(a), a.fam.nunique())
