"""Calendar-paired inference for rolling forecasts. Positive gaps favor the net."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NETS = ["net17", "net29", "net43"]
MODELS = ["joint", "direct", "fixed"] + NETS
METRICS = [
    "net",
    "joint",
    "direct",
    "fixed",
    "switch",
    "gap",
    "switch_gain",
    "vs_direct",
    "vs_fixed",
]


def losses(p):
    if not np.isfinite(p[MODELS + ["bp"]]).all().all():
        raise ValueError("Invalid predictions")
    q = p.copy()
    q[MODELS] = q[MODELS].sub(q.bp, axis=0).abs()
    q["net"] = q[NETS].mean(axis=1)
    q["switch"] = np.where(q.vol == "high", q.net, q.joint)
    q["gap"] = q.joint - q.net
    q["switch_gain"] = q.joint - q.switch
    q["vs_direct"] = q.direct - q.net
    q["vs_fixed"] = q.fixed - q.net
    return q


def daily(q):
    return q.groupby(["date", "venue"])[METRICS + NETS].mean().groupby(level=0).mean()


def groups(q):
    yield "all", q
    for key in ["vol", "market", "tail", "sign", "count", "venue", "source"]:
        for name, f in q.groupby(key):
            yield key + "_" + name, f
    for (vol, m), f in q.groupby(["vol", "market"]):
        yield vol + "_" + m, f


def resample(values, block, draws=10000):
    # A date with no observations in a subgroup has zero weight in its ratio.
    n, k = values.shape
    rng = np.random.default_rng(17)
    valid = np.isfinite(values)
    matrix = np.column_stack((np.where(valid, values, 0), valid))
    # cumulative sums give the same samples as concatenating circular blocks
    cs = np.vstack((np.zeros(2 * k), np.vstack((matrix, matrix)).cumsum(0)))
    m, r = divmod(n, block)
    sums = cs[block : n + block] - cs[:n]
    parts = []
    for start in range(0, draws, 250):
        ix = rng.integers(n, size=(min(250, draws - start), m + int(r > 0)))
        total = sums[ix[:, :m]].sum(1)
        if r:
            last = ix[:, -1]
            total += cs[last + r] - cs[last]
        with np.errstate(invalid="ignore"):
            parts.append(total[:, :k] / total[:, k:])
    return np.vstack(parts)


def report(q, period):
    rows = []
    diffs = {}
    for name, g in groups(q):
        d = daily(g)
        row = dict(
            period=period,
            group=name,
            days=len(d),
            targets=len(g.drop_duplicates(["date", "venue", "fam"])),
            wins=int((d.gap > 0).sum()),
            **d.mean().to_dict(),
        )
        for v, part in g.groupby("venue"):
            row[v] = daily(part).gap.mean()
        rows.append(row)
        diffs[name] = d.gap
        if name == "all":
            d["net_minus_switch"] = d.net - d.switch
            for metric in ["switch_gain", "net_minus_switch", "vs_direct", "vs_fixed"]:
                diffs[metric] = d[metric]
                rows.append(
                    dict(period=period, group=metric, days=len(d), gap=d[metric].mean())
                )
    frame = pd.DataFrame(diffs)
    contrast = "vol_high" in frame and "vol_low" in frame
    if contrast:
        rows.append(
            dict(
                period=period,
                group="high_minus_low",
                gap=frame.vol_high.mean() - frame.vol_low.mean(),
            )
        )
    output = pd.DataFrame(rows).set_index("group")
    for block in (7, 14, 28):
        draws = pd.DataFrame(resample(frame.to_numpy(), block), columns=frame.columns)
        if contrast:
            draws["high_minus_low"] = draws.vol_high - draws.vol_low
        for key, level in [("lo", 0.025), ("hi", 0.975)]:
            output[key + str(block)] = draws.quantile(level).where(
                draws.notna().mean() > 0.99
            )
    return output.reset_index()


def load(folder):
    data = []
    for date in pd.date_range("2023-05-01", "2026-11-01", freq="2MS"):
        p = pd.read_csv(
            folder / date.strftime("%Y-%m.csv.gz"),
            parse_dates=["date", "fold_start"],
            keep_default_na=False,
        )
        if not (p.fold_start == date).all() or set(p.date) != set(
            pd.date_range(date, date + pd.DateOffset(months=2), inclusive="left")
        ):
            raise ValueError("Calendar mismatch")
        data.append(p)
    p = pd.concat(data, ignore_index=True)
    key = ["date", "venue", "fam"]
    if (
        p.duplicated(key + ["source"]).any()
        or set(p.source) != {"S", "X"}
        or not p.groupby(key).size().eq(2).all()
    ):
        raise ValueError("Unpaired predictions")
    return p


def evaluate(folder, out):
    p = load(folder)
    q = losses(p)
    out.mkdir(exist_ok=False)
    d = daily(q)
    d.to_csv(out / "daily.csv")
    d.groupby(d.index.to_period("M")).mean().to_csv(out / "monthly.csv")
    d.groupby(
        q[["date", "fold_start"]].drop_duplicates().set_index("date").fold_start
    ).mean().to_csv(out / "folds.csv")
    tables = [report(q, "all")]
    for year, g in q.groupby(q.date.dt.year):
        tables.append(report(g, str(year)))
    pd.concat(tables).to_csv(out / "summary.csv", index=False)
    for name, g in groups(q):
        daily(g).to_csv(out / (name + ".csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    evaluate(**vars(parser.parse_args()))
