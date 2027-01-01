"""Independent row weights, error cancellation and eligibility checks for P8."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from fusion_score import KEY, NETS, read_panel
from random_panels import splits, windows
from study import panel


def cancellation(p):
    # For absolute error the distance below mean component loss is
    # min(|a|,|b|) for opposite signed errors and zero otherwise.
    a = p[NETS].to_numpy() - p.bp.to_numpy()[:, None]
    b = (p.joint - p.bp).to_numpy()[:, None]
    oppose = a * b < 0
    cancel = np.where(oppose, np.minimum(abs(a), abs(b)), 0)
    net = abs(a).mean(axis=1)
    tree = abs(b).ravel()
    blend = abs((a + b) / 2).mean(axis=1)
    recovered = (net + tree) / 2 - cancel.mean(axis=1)
    np.testing.assert_allclose(recovered, blend, atol=1e-10)
    return pd.DataFrame(
        dict(
            net=net,
            joint=tree,
            mix=blend,
            opposite=oppose.mean(axis=1),
            cancel=cancel.mean(axis=1),
            net_gain=net - blend,
            tree_gain=tree - blend,
        ),
        index=p.index,
    )


def weighted(p):
    n = p.groupby(["date", "venue"]).bp.transform("size")
    k = p.groupby("date").venue.transform("nunique")
    return cancellation(p).div(n * k, axis=0).groupby(p.date).sum()


def verify(data, root, spec, out):
    b, x = panel(data)
    dates = []
    records = []
    events = []
    times = []
    for tag, train, test in splits(json.loads(spec.read_text())):
        folder = root / tag
        p = read_panel(folder, train, test)
        reference = b[
            b.fam.isin(test) & (b.date >= "2023-05-01") & (b.date < "2027-01-01")
        ]
        saved = p[p.source == "S"]
        joined = saved.merge(reference, on=KEY + ["id"], validate="one_to_one")
        if not len(joined) == len(saved) == len(reference):
            raise ValueError("Target coverage")
        np.testing.assert_allclose(joined.bp_x, joined.bp_y, atol=1e-10, rtol=0)
        u = x[joined.row.to_numpy()]
        np.testing.assert_allclose(joined.sd, u[:, :, 0].std(1), atol=1e-9, rtol=0)
        np.testing.assert_allclose(joined["last"], u[:, -1, 0])
        np.testing.assert_allclose(joined.latest, 3 * u[:, -1, 3])
        for start, date, _ in windows():
            tr = b[b.fam.isin(train) & b.date.between(start, date, inclusive="left")]
            match = tr.groupby(["fam", "date"]).venue.nunique()
            keys = match[match == 2].reset_index()[["fam", "date"]]
            h = hashlib.sha256(keys.to_csv(index=False).encode()).hexdigest()
            info = json.loads((folder / date.strftime("%Y-%m.json")).read_text())
            for v in ("binance", "bybit"):
                a = info[v]
                if a["keys"] != h or a["n"] != len(keys):
                    raise ValueError("Matched rows changed")
                times.append(dict(split=tag, venue=v, fold=date, **a))
        d = weighted(p)
        dates.append(d.assign(split=tag))
        for name, g in [("all", p), *p.groupby("vol")]:
            records.append(dict(split=tag, group=name, **weighted(g).mean().to_dict()))
        # Contributions have denominator equal to all observations on the
        # venue-day. They sum to the full gain, unlike conditional means.
        row = cancellation(p).div(
            p.groupby(["date", "venue"]).bp.transform("size") * 2 * len(d), axis=0
        )
        events.append(row.groupby([p.fam, p.vol]).sum().assign(split=tag))
    tab = pd.concat(dates)
    original = pd.read_csv(out / "panel_daily.csv.gz", parse_dates=["date"])
    for name in ["joint", "net", "mix"]:
        idx = ["split", "date"]
        np.testing.assert_allclose(
            tab.reset_index().set_index(idx)[name].sort_index(),
            original.set_index(idx)[name].sort_index(),
            atol=1e-9,
            rtol=0,
        )
    daily = tab.groupby(level=0).mean(numeric_only=True)
    daily.to_csv(out / "cancellation_daily.csv")
    pd.DataFrame(records).to_csv(out / "cancellation.csv", index=False)
    pd.DataFrame(times).to_csv(out / "times.csv", index=False)
    contributions = pd.concat(events).drop(columns="split").groupby(
        level=[0, 1]
    ).sum() / len(dates)
    np.testing.assert_allclose(contributions.sum(), daily.mean())
    contributions.to_csv(out / "contributions.csv")
    print(daily.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "root", "spec", "out"]:
        parser.add_argument(key, type=Path)
    verify(**vars(parser.parse_args()))
