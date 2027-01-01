"""Paired MAE, eligibility and sensitivity checks for P9-A."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from historical import folds, NEW, SOURCES, KEY, DATES
from fusion_score import errors
from study import digest, panel
from regimes import resample

BROAD = "ANT BEL CTK FIDA GTC HNT HOT MTL RIF VTHO".split()
ID = ["date", "venue", "fam"]
METRICS = [
    "net",
    "joint",
    "mix",
    "last",
    "direct",
    "short",
    "fixed",
    "net3",
    "mix3",
    "two_net",
    "two_tree",
    "switch",
    "raw_mix",
    "raw",
    "smooth960",
]
OTHERS = ["two_net", "two_tree", "net3", "switch", "short", "direct", "last", "fixed"]


def load(data, root):
    b, x = panel(data)
    audit = []
    frames = []
    datahash = digest(data)
    for group, date, sets, te in folds(b):
        tag = group + "-" + date.strftime("%Y-%m")
        meta = json.loads((root / (tag + ".json")).read_text())
        keys = sets[0][KEY].to_csv(index=False).encode()
        if (
            meta["data"] != datahash
            or meta["keys"] != hashlib.sha256(keys).hexdigest()
            or meta["code"] != digest(Path(__file__).with_name("historical.py"))
            or meta["targets"] != len(te)
        ):
            raise ValueError("Fold manifest")
        eligible = len(sets[0]) >= 300 and sets[0].fam.nunique() >= 4
        if eligible != ("sha" in meta):
            raise ValueError("Wrong fold")
        audit.append(meta)
        if not eligible:
            continue
        path = root / (tag + ".csv.gz")
        if digest(path) != meta["sha"]:
            raise ValueError("Changed file")
        p = pd.read_csv(path, parse_dates=["date"], keep_default_na=False)
        if set(p.source) != set(SOURCES[: len(sets)]) or not p.group.eq(group).all():
            raise ValueError("Source")
        for _, q in p.groupby("source"):
            if not q[ID].reset_index(drop=True).equals(
                te[ID].reset_index(drop=True)
            ) or not np.allclose(q.bp, te.bp, atol=1e-9, rtol=0):
                raise ValueError("Evaluation target mismatch")
        loss = errors(p)
        frames.append(pd.concat([p[ID + ["group", "source"]], loss], axis=1))
    a = pd.concat(frames, ignore_index=True)
    if a.duplicated(ID + ["group", "source"]).any():
        raise ValueError("Duplicate")
    return a, pd.DataFrame(audit)


def daily(q, venues):
    if q.empty:
        return pd.DataFrame()
    z = q.groupby(["date", "venue"])[METRICS].mean()
    count = z.groupby(level=0).size()
    return z.groupby(level=0).mean().loc[count == len(venues)]


def stats(q, venues):
    d = daily(q, venues)
    if d.empty:
        return None, None
    subset = q[q.date.isin(d.index)]
    a = dict(
        first=d.index.min().date(),
        last_date=d.index.max().date(),
        days=len(d),
        tickers=subset.fam.nunique(),
        targets=len(subset),
        **d.mean().to_dict(),
    )
    for k in ["net", "joint"]:
        a[k + "_gain"] = a[k] - a["mix"]
        a[k + "_wins"] = int((d[k] > d.mix).sum())
    a["both_wins"] = int(((d.net > d.mix) & (d.joint > d.mix)).sum())
    return a, d


def intervals(d, refs, block=14):
    diff = d[refs].sub(d.mix, axis=0)
    calendar = diff.reindex(pd.date_range(d.index.min(), d.index.max()))
    draws = resample(calendar.to_numpy(), block)
    low, high = np.quantile(draws, [0.0125, 0.9875], axis=0)
    return {
        k + s: float(v)
        for k, lower, upper in zip(refs, low, high)
        for s, v in [("_lo", lower), ("_hi", upper)]
    }


def score(data, root, out):
    raw, audit = load(data, root)
    out.mkdir(exist_ok=False)
    audit.to_csv(out / "folds.csv", index=False)
    rows = []
    sensitivity = []
    gains = []
    loo = []
    controls = []
    for group, individual in raw.groupby("group"):
        averaged = individual.groupby(ID, as_index=False).mean(numeric_only=True)
        for segment in [
            "new",
            "control",
            "strict",
            "overlap",
            "kucoin_new",
            "kucoin_control",
            "deribit",
            "binance_new",
            "bybit_new",
        ]:
            venues = SOURCES
            if "_" in segment or segment == "deribit":
                venues = segment.split("_")[:1]
            q = averaged[averaged.venue.isin(venues)]
            q = q[
                q.fam.isin(NEW)
                == (segment not in ["control", "kucoin_control", "deribit"])
            ]
            if segment == "strict":
                q = q[~q.fam.isin(BROAD)]
            if segment == "overlap":
                q = q[q.groupby(KEY).venue.transform("size") == 2]
            for year in ["all", 2020, 2021, 2022]:
                z = q if year == "all" else q[q.date.dt.year == year]
                a, d = stats(z, venues)
                if a is None:
                    continue
                tag = dict(group=group, segment=segment, year=year)
                ci = intervals(d, ["net", "joint"])
                rows.append(dict(**tag, **a, **ci))
                if year != "all":
                    continue
                d.assign(group=group, segment=segment).reset_index().to_csv(
                    out / f"{group}-{segment}.csv", index=False
                )
                if segment != "new":
                    continue
                for block in (7, 14, 28, 61):
                    sensitivity.append(
                        dict(
                            group=group,
                            block=block,
                            **intervals(d, ["net", "joint"], block),
                        )
                    )
                for m in OTHERS:
                    controls.append(
                        dict(
                            group=group,
                            ref=m,
                            mae=a[m],
                            gain=a[m] - a["mix"],
                            **dict(zip(["low", "high"], intervals(d, [m]).values())),
                        )
                    )
                for f in sorted(q.fam.unique()):
                    r, _ = stats(q[q.fam != f], venues)
                    if r:
                        loo.append(
                            dict(
                                group=group,
                                omit=f,
                                days=r["days"],
                                net=r["net_gain"],
                                joint=r["joint_gain"],
                            )
                        )
                for seed in ["17", "29", "43"]:
                    t = q.copy()
                    t["net"] = t["net" + seed]
                    t["mix"] = t["mix" + seed]
                    stat, _ = stats(t, venues)
                    gains.append(dict(group=group, variant=seed, **stat))
                for src, z2 in individual[
                    individual.venue.isin(venues) & individual.fam.isin(NEW)
                ].groupby("source"):
                    stat, _ = stats(z2, venues)
                    gains.append(dict(group=group, variant=src, **stat))
                for date in DATES:
                    z2 = q[
                        q.date.between(
                            date, date + pd.DateOffset(months=2), inclusive="left"
                        )
                    ]
                    stat, _ = stats(z2, venues)
                    if stat:
                        gains.append(
                            dict(group=group, variant=date.strftime("%Y-%m"), **stat)
                        )
    for name, values in [
        ("summary", rows),
        ("intervals", sensitivity),
        ("leave_one", loo),
        ("variation", gains),
        ("controls", controls),
    ]:
        pd.DataFrame(values).to_csv(out / (name + ".csv"), index=False)
    main = next(
        (
            r
            for r in rows
            if (r["group"], r["segment"], r["year"]) == ("matched", "new", "all")
        ),
        None,
    )
    verdict = "inconclusive"
    if (
        main
        and main["days"] >= 180
        and main["tickers"] >= 10
        and main["targets"] >= 1000
        and np.isfinite([main["net_lo"], main["joint_lo"]]).all()
    ):
        verdict = (
            "replicated"
            if min(main["net_lo"], main["joint_lo"]) > 0
            else "not established"
        )
    print(verdict, main)
    (out / "decision.json").write_text(
        json.dumps(dict(decision=verdict, primary=main), default=str, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "root", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    score(args.data, args.root, args.out)
