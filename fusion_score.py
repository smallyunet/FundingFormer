"""Score the P8 panels. Block draws are shared across splits and models."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from random_panels import splits, windows, digest
from regimes import NETS, resample

TREE = [
    "last",
    "median",
    "latest",
    "equal",
    "convex",
    "ar1",
    "ridge",
    "direct",
    "fixed",
    "smooth160",
    "smooth960",
    "joint",
    "short",
    "raw",
    "sub",
]
KEY = ["date", "venue", "fam"]
CONTROLS = ["joint", "net", "two_net", "two_tree", "bag_tree", "switch", "net3"]
OTHERS = {
    "raw_mix": ["net", "raw", "two_net", "two_tree"],
    "balanced_mix": ["two_net", "two_tree"],
    "joint": ["direct", "smooth160", "smooth960", "short", "raw", "fixed", "convex"],
    "net": ["joint", "direct", "raw", "smooth960", "fixed"],
    "mix3": ["net3", "joint", "mix"],
}


def errors(p):
    values = p[TREE + NETS].to_numpy()
    if not np.isfinite(values).all() or not np.isfinite(p.bp).all():
        raise ValueError("Invalid forecast")
    z = p[NETS].to_numpy()
    y = p.bp.to_numpy()[:, None]
    j = p.joint.to_numpy()[:, None]
    r = p.raw.to_numpy()[:, None]

    def loss(pred):
        return abs(pred - y).mean(axis=1)

    e = p[TREE].sub(p.bp, axis=0).abs()
    e["net"] = loss(z)
    e["mix"] = loss((z + j) / 2)
    e["raw_mix"] = loss((z + r) / 2)
    # Average losses across six mixed pairs, not predictions across six fits.
    e["balanced_mix"] = (e.mix + e.raw_mix) / 2
    e["switch"] = np.where(p.vol == "high", e.net, e.joint)
    e["two_net"] = np.mean(
        [
            loss(z[:, [a, b]].mean(axis=1, keepdims=True))
            for a, b in combinations(range(len(NETS)), 2)
        ],
        axis=0,
    )
    e["two_tree"] = loss((j + r) / 2)
    e["bag_tree"] = loss((j + p["sub"].to_numpy()[:, None]) / 2)
    avg = z.mean(axis=1, keepdims=True)
    e["net3"] = loss(avg)
    e["mix3"] = loss((j + avg) / 2)
    for k in NETS:
        e[k] = (p[k] - p.bp).abs()
        e["mix" + k[3:]] = ((p[k] + p.joint) / 2 - p.bp).abs()
    return e


def check_panel(p, train, test, date, end):
    if set(train) & set(test) or not set(p.fam) <= set(test):
        raise ValueError("Wrong family")
    if (
        set(p.source) != {"S", "X"}
        or p.duplicated(KEY + ["source"]).any()
        or not p.groupby(KEY).size().eq(2).all()
    ):
        raise ValueError("Unpaired sources")
    if not p.groupby(KEY)[["id", "bp", "vol"]].nunique().eq(1).all().all():
        raise ValueError("Inconsistent targets")
    calendar = pd.MultiIndex.from_product(
        [pd.date_range(date, end, inclusive="left"), ["binance", "bybit"]]
    )
    if not p.groupby(["date", "venue"]).size().index.equals(calendar):
        raise ValueError("Incomplete panel")


def read_panel(folder, train, test):
    spec = json.loads((folder / "split.json").read_text())
    if (train, test) != (spec["train"], spec["test"]):
        raise ValueError("Changed family list")
    frames = []
    for _, date, end in windows():
        path = folder / date.strftime("%Y-%m.csv.gz")
        info = json.loads((folder / date.strftime("%Y-%m.json")).read_text())
        if (
            digest(path) != info["predictions"]
            or info["binance"]["keys"] != info["bybit"]["keys"]
        ):
            raise ValueError("Mismatch")
        q = pd.read_csv(path, parse_dates=["date"], keep_default_na=False)
        check_panel(q, train, test, date, end)
        frames.append(q)
    p = pd.concat(frames, ignore_index=True)
    if set(p.fam) != set(test):
        raise ValueError("Missing test families")
    return p


def aggregate(e, p):
    return e.groupby([p.date, p.venue]).mean().groupby(level=0).mean()


def contrasts(d):
    out = {k + "-mix": d[k] - d.mix for k in CONTROLS}
    for ref, models in OTHERS.items():
        for k in models:
            out[k + "-" + ref] = d[k] - d[ref]
    for net in NETS:
        mixed = "mix" + net[3:]
        for k in ["joint", net]:
            out[k + "-" + mixed] = d[k] - d[mixed]
    return pd.DataFrame(out)


def interval(d, scope, blocks):
    diff = contrasts(d)
    ans = []
    for block in blocks:
        samples = resample(diff.to_numpy(), block)
        for k, vals in zip(diff.columns, samples.T):
            alpha = 0.0125 if k in ("joint-mix", "net-mix") else 0.025
            lo, hi = (
                np.nanquantile(vals, [alpha, 1 - alpha])
                if np.isfinite(vals).mean() > 0.99
                else [np.nan, np.nan]
            )
            ans.append(
                [
                    scope,
                    k,
                    block,
                    diff[k].mean(),
                    lo,
                    hi,
                    1 - 2 * alpha,
                    diff[k].count(),
                    (diff[k] > 0).sum(),
                ]
            )
    return ans


def strata(p):
    yield "all", p
    for col in ["venue", "source", "vol"]:
        for key, frame in p.groupby(col):
            yield str(key), frame


def leave_one(e, p):
    g = (
        e[["net", "joint", "mix", "two_net", "two_tree"]]
        .groupby([p.date, p.venue, p.fam])
        .mean()
    )
    grp = g.groupby(level=[0, 1])
    count, total = grp.size(), grp.sum()
    out = {}
    for fam, f in g.groupby(level=2):
        missing = f.droplevel(2).reindex(count.index)
        denom = count - missing["mix"].notna().astype(int)
        if denom.min() < 1:
            raise ValueError("Unbalanced deletion")
        out[fam] = (total - missing.fillna(0)).div(denom, axis=0).mean()
    return pd.DataFrame(out).T


def replication(stacked, intervals):
    """Count paired point wins and evaluate the prespecified interval rule."""
    tests = ["net-mix", "joint-mix"]
    rows = []
    for scope, frame in [("all", stacked), *stacked.groupby(stacked.index.year)]:
        by_split = contrasts(frame.groupby("split").mean())[tests]
        both = (by_split > 0).all(axis=1)
        pairs = by_split.groupby(by_split.index.str[:3]).mean()
        ci = intervals[
            (intervals.scope == str(scope)) & (intervals.block == 14)
        ].set_index("contrast")
        lower = ci.loc[tests, "lower"]
        rows.append(
            dict(
                scope=scope,
                wins=int(both.sum()),
                paired_draws_won=int((pairs > 0).all(axis=1).sum()),
                positive_mean=bool((by_split.mean() > 0).all()),
                passes=bool(both.sum() >= 8 and (lower > 0).all()),
            )
        )
    return pd.DataFrame(rows)


def score(root, spec, out):
    out.mkdir(exist_ok=False)
    groups = {}
    means = []
    deleted = []
    intervals = []
    targets = []
    runid = None
    for tag, train, test in splits(json.loads(spec.read_text())):
        folder = root / tag
        meta = json.loads((folder / "split.json").read_text())
        config = (meta["data"], meta["code"], meta["deps"])
        if runid is not None and config != runid:
            raise ValueError("Mixed code or data")
        runid = config
        p = read_panel(folder, train, test)
        e = errors(p)
        targets.append(p[p.source == "S"][KEY + ["id", "bp"]])
        for name, g in strata(p):
            d = aggregate(e.loc[g.index], g)
            groups.setdefault(name, []).append(d.assign(split=tag))
            if name == "all":
                means.append(dict(split=tag, targets=len(p) // 2, **d.mean().to_dict()))
                intervals.extend(interval(d, tag, [14]))
                deleted.append(leave_one(e, p).assign(split=tag))
        print(tag, len(p) // 2, flush=True)
    t = pd.concat(targets).groupby(KEY)
    if not t.size().eq(5).all() or not t[["id", "bp"]].nunique().eq(1).all().all():
        raise ValueError("Unbalanced complementary holdouts")
    pd.DataFrame(means).to_csv(out / "splits.csv", index=False)
    pd.concat(deleted).to_csv(out / "leave_one.csv", index_label="family")
    summary = []

    def report(d, name, blocks):
        summary.append(dict(scope=name, **d.mean().to_dict()))
        intervals.extend(interval(d, name, blocks))

    for name, frames in groups.items():
        stacked = pd.concat(frames)
        avg = stacked.groupby(level=0).mean(numeric_only=True)
        if name == "all":
            dates = avg.index
            stacked.to_csv(out / "panel_daily.csv.gz")
            avg.to_csv(out / "daily.csv")
            report(avg, name, [7, 14, 28, 61])
            for year, g in avg.groupby(avg.index.year):
                report(g, str(year), [14, 61])
            for draw in range(801, 806):
                both = (
                    stacked[stacked.split.str.startswith(str(draw))]
                    .groupby(level=0)
                    .mean(numeric_only=True)
                )
                report(both, str(draw), [14])
        else:
            report(avg.reindex(dates), name, [14])
    pd.DataFrame(summary).to_csv(out / "means.csv", index=False)
    table = pd.DataFrame(
        intervals,
        columns="scope contrast block gain lower upper coverage days wins".split(),
    )
    table.to_csv(out / "intervals.csv", index=False)
    rep = replication(pd.concat(groups["all"]), table)
    rep.to_csv(out / "replication_check.csv", index=False)
    print(rep)
    print(
        "Temporal criterion",
        bool(rep.positive_mean.all() and rep.passes.iloc[0] and rep.passes.iloc[-1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "spec", "out"]:
        parser.add_argument(key, type=Path)
    score(**vars(parser.parse_args()))
