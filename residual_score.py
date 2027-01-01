"""P10 paired date inference, transfer and additive gain diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from historical import NEW, SOURCES
from historical_score import BROAD
from regimes import resample
from residuals import REF, SPEC, splits, windows
from study import digest, VENUES

CORE = ["direct", "convex", "fixed"]
REFS = ["joint", "net", "mix"]
MODELS = CORE + [
    "feature",
    "last",
    "latest",
    "equal",
    "omit",
    "last_tree",
    "latest_tree",
    "equal_tree",
    "omit_tree",
    "daily_tree",
    "shuffle",
    "linear",
    "direct20",
    "direct80",
    "fixed20",
    "fixed80",
    "cap",
]
CELL = ["date", "split", "venue"]
MAIN = ["rolling", "new"]


def loss(q):
    e = q[MODELS].sub(q.bp, axis=0).abs()
    if "joint" in q:
        nets = q[REF[1:]].to_numpy()
        y = q.bp.to_numpy()[:, None]
        e["joint"] = abs(q.joint - q.bp)
        e["net"] = abs(nets - y).mean(1)
        e["mix"] = abs((nets + q.joint.to_numpy()[:, None]) / 2 - y).mean(1)
    need = q.bp - q.convex
    for suffix in ["", "20", "80"]:
        move = q["fixed" + suffix] - q.convex
        gain = e.convex - e["fixed" + suffix]
        away = need * move <= 0
        e["gross" + suffix] = gain.clip(lower=0)
        e["wrong" + suffix] = (-gain).clip(lower=0) * away
        e["overshoot" + suffix] = (-gain).clip(lower=0) * (~away)
        e["improved" + suffix] = (gain > 1e-8).astype(float)
        e["worse" + suffix] = (gain < -1e-8).astype(float)
        e["move" + suffix] = abs(move)
    if not np.isfinite(e).all().all():
        raise ValueError("Bad prediction")
    return e


def load(files, audits):
    frames = []
    for log in sorted(files):
        file = log.with_suffix(".csv.gz")
        name = log.stem
        split = name.split("-")[0]
        info = json.loads(log.read_text())
        if digest(file) != info["sha"] or any(
            digest(Path(__file__).with_name(f)) != h for f, h in info["code"].items()
        ):
            raise ValueError("File mismatch")
        q = pd.read_csv(file, parse_dates=["date"], keep_default_na=False)
        if len(q) != info["targets"] * len(info["fits"]) or set(q.source) != {
            s["source"] for s in info["fits"]
        }:
            raise ValueError("Bad row count")
        for a in info["fits"]:
            weights = a.pop("weights")
            a.pop("omit")
            audits.append(
                dict(
                    name=name,
                    split=split,
                    **a,
                    **dict(zip(["last", "median", "mean", "latest", "zero"], weights)),
                )
            )
        p = q[["date", "fam", "venue", "source"]].copy()
        p["split"] = split
        p["window"] = name[len(split) + 1 :]
        p["vol"] = np.select([q.sd < 1, q.sd < 5], ["low", "mid"], default="high")
        p["outside"] = q.outside
        frames.append(pd.concat([p, loss(q)], axis=1))
    p = pd.concat(frames, ignore_index=True)
    if p.duplicated(CELL + ["fam", "source"]).any():
        raise ValueError("Repeated prediction")
    return p


def daily(p, venues, nsplit=1):
    z = p.groupby(CELL).mean(numeric_only=True)
    counts = z.groupby(level=0).size()
    if set(p.venue) != set(venues) or p.split.nunique() != nsplit:
        raise ValueError("Incomplete grid")
    return z.groupby(level=0).mean().loc[counts == nsplit * len(venues)]


def intervals(d, panel):
    main = panel in MAIN
    contrasts = {k: d[k] - d.fixed for k in MODELS + REFS if k in d and k != "fixed"}
    contrasts.update(
        {f"direct{n}_vs_fixed{n}": d[f"direct{n}"] - d[f"fixed{n}"] for n in [20, 80]}
    )
    # Additional descriptive contrasts after the primary replay.
    contrasts.update(
        direct_vs_convex=d.direct - d.convex,
        direct_vs_cap=d.direct - d.cap,
        convex_vs_fixed20=d.convex - d.fixed20,
        convex_vs_fixed80=d.convex - d.fixed80,
    )
    diff = pd.DataFrame(contrasts)
    grid = diff.reindex(pd.date_range(d.index.min(), d.index.max()))
    for block in [14, 7, 28, 61] if main else [14]:
        samples = resample(grid.to_numpy(), block)
        for k, s in zip(diff, samples.T):
            alpha = 0.00625 if main and k in CORE else 0.025
            if np.isfinite(s).mean() < 0.99:
                raise ValueError("Sparse resample")
            lo, hi = np.nanquantile(s, [alpha, 1 - alpha])
            yield dict(
                panel=panel,
                model=k,
                block=block,
                level=1 - 2 * alpha,
                gain=diff[k].mean(),
                median_daily=diff[k].median(),
                lo=lo,
                hi=hi,
                wins=int((diff[k] > 0).sum()),
                days=len(diff),
            )


def leave_one(p):
    # Drop the ticker in all split directions together. Retain complete dates.
    cols = CORE + REFS
    a = p.groupby(CELL + ["fam"])[cols].mean()
    counts = a.groupby(level=CELL).size()
    totals = a.groupby(level=CELL).sum()
    means = totals.div(counts, axis=0)
    days = means.groupby(level=0).mean()
    cells = p.split.nunique() * p.venue.nunique()
    for fam, g in a.groupby(level="fam"):
        g = g.droplevel("fam")
        c = counts.loc[g.index]
        delta = (totals.loc[g.index] - g).div(
            (c - 1).replace(0, np.nan), axis=0
        ) - means.loc[g.index]
        change = delta.groupby(level=0).sum() / cells
        valid = days.drop(c[c == 1].index.get_level_values(0).unique())
        new = valid.add(change.reindex(valid.index, fill_value=0))
        yield dict(drop=fam, days=len(new), **new.mean().to_dict())


def contributions(p):
    # Compute the contribution to the original unconditional MAE difference.
    mass = 1 / p.groupby(CELL).fam.transform("size")
    mass = mass / mass.sum()
    g = pd.DataFrame({"weight": mass})
    for k in ["direct", "convex", "mix", "cap", "feature", "daily_tree", "omit_tree"]:
        g[k] = mass * (p[k] - p.fixed)
    for k in ["gross", "wrong", "overshoot", "improved", "worse", "move"]:
        g[k] = mass * p[k]
    for key, labels in {
        "vol": p.vol,
        "outside": p.outside,
        "venue": p.venue,
        "source": np.where(p.source == p.venue, "same", "cross"),
        "year": p.date.dt.year,
        "split": p.split,
        "window": p.window,
    }.items():
        for label, frame in g.groupby(labels):
            yield dict(kind=key, label=label, **frame.sum().to_dict())


def report(root, out):
    out.mkdir(exist_ok=True, parents=True)
    audits, stats, tests, parts, loo = [], [], [], [], []
    src = root / "P10/fits"

    def score(name, p, venues=SOURCES, nsplit=1):
        d = daily(p, venues, nsplit)
        d.to_csv(out / (name + ".csv"))
        eligible = p[p.date.isin(d.index)]
        keys = eligible[["date", "venue", "fam"]].drop_duplicates()
        stats.append(
            dict(
                panel=name,
                days=len(d),
                first=d.index.min(),
                end=d.index.max(),
                targets=len(keys),
                tickers=keys.fam.nunique(),
                rows=len(eligible),
                **d.mean().to_dict(),
            )
        )
        tests.extend(intervals(d, name))
        if name in MAIN:
            path = (
                "P8/results/daily.csv"
                if name == "rolling"
                else "P9-A/results/matched-new.csv"
            )
            old = pd.read_csv(root / path, parse_dates=["date"]).set_index("date")
            cols = ["direct", "fixed"] + REFS
            pd.testing.assert_index_equal(old.index, d.index)
            np.testing.assert_allclose(d[cols], old[cols], rtol=0, atol=1e-6)
            parts.extend(dict(panel=name, **r) for r in contributions(eligible))
            loo.extend(dict(panel=name, **r) for r in leave_one(eligible))
        for year, f in d.groupby(d.index.year):
            stats.append(
                dict(
                    panel=f"{name}_{year}",
                    days=len(f),
                    first=f.index.min(),
                    end=f.index.max(),
                    **f.mean().to_dict(),
                )
            )

    files = [
        src / f"{tag}-{date:%Y-%m}.json"
        for tag, _, _ in splits(json.loads(SPEC.read_text()))
        for _, date, _ in windows()
    ]
    p = load(files, audits)
    if not p.groupby(["date", "venue", "fam"]).size().eq(10).all():
        raise ValueError("Expected five orientations and two sources per target")
    score("rolling", p, SOURCES, 10)
    del p
    for tag, count in [("matched", 9), ("long", 16)]:
        files = list(src.glob(tag + "-*.json"))
        if len(files) != count:
            raise ValueError("Historical coverage")
        a = load(files, audits)
        b = a[a.venue.isin(SOURCES)]
        new = b[b.fam.isin(NEW)]
        if tag == "matched":
            score("new", new)
            n = new.groupby(["date", "venue"]).fam.nunique().unstack()
            for k in [2, 5, 10, 20]:
                score("min" + str(k), new[new.date.isin(n.index[(n >= k).all(axis=1)])])
            score(
                "overlap",
                new[new.groupby(["date", "fam"]).venue.transform("nunique") == 2],
            )
            score("strict", new[~new.fam.isin(BROAD)])
            for v in SOURCES:
                score(v, new[new.venue == v], [v])
            score("deribit", a[a.venue == "deribit"], ["deribit"])
            ku = a[a.venue == "kucoin"]
            score("kucoin_new", ku[ku.fam.isin(NEW)], ["kucoin"])
            score("kucoin_control", ku[~ku.fam.isin(NEW)], ["kucoin"])
        else:
            score("long_new", new)
            score("long_binance_new", new[new.venue == "binance"], ["binance"])
        score(tag + "_control", b[~b.fam.isin(NEW)])
    for tag, venues in [("late", SOURCES), ("held", VENUES), ("fresh", VENUES)]:
        q = load([src / f"{tag}-{v}.json" for v in venues], audits)
        score(tag, q, venues)
        for v in venues:
            score(tag + "_" + v, q[q.venue == v], [v])
    for key, rows in [
        ("mae", stats),
        ("intervals", tests),
        ("gains", parts),
        ("leave_one", loo),
        ("audit", audits),
    ]:
        pd.DataFrame(rows).to_csv(out / (key + ".csv"), index=False)
    ci = pd.DataFrame(tests)
    primary = ci[ci.panel.isin(MAIN) & (ci.block == 14) & ci.model.isin(CORE)]
    if len(primary) != 4:
        raise ValueError("Missing primary contrast")
    print(primary.to_string(index=False))
    print("Replicated over both:", primary.lo.gt(0).all())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    report(**vars(parser.parse_args()))
