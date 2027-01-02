import base as b
import numpy as np, json, gzip

b.init()
a = b.a.sort_index()
h = np.zeros((len(a), 24, 2))
for id, q in a.groupby("id"):
    path = b.file.parent / "raw" / id
    rates = {}
    for f in path.glob("*.json.gz"):
        for item in json.load(gzip.open(f))["rows"]:
            assert item["symbol"] == id.split("-")[1] + "USDT"
            t = int(item.get("fundingTime") or item["fundingRateTimestamp"])
            u = round(t / 3600000)
            assert abs(t - u * 3600000) <= 60000 and u not in rates
            rates[u] = float(item["fundingRate"]) * 1e4
    assert len(rates) == int((path / "done").read_text())
    for i, date in zip(q.index, q.date):
        t = date.value // 3600000000000
        js = [k for k in range(1, 25) if t + k in rates]
        assert (
            t in rates
            and len(js) in (3, 6, 24)
            and js == list(range(24 // len(js), 25, 24 // len(js)))
        )
        for k in js:
            h[i, k - 1] = rates[t + k], 1
g = h.reshape(len(h), 3, 8, 2).sum(2)
np.testing.assert_allclose(g[:, :, 0], a[["r0", "r1", "r2"]], atol=1e-9)
np.testing.assert_array_equal(g[:, :, 1], a[["n0", "n1", "n2"]])
print(
    len(h),
    h[:, :, 1].sum(),
    h[:, :, 1].mean(),
    np.unique(h[:, :, 1].sum(1), return_counts=True),
)
np.save("hours.npy", h)
