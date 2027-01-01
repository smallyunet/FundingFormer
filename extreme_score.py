"""Stratified paired errors with date-block uncertainty."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from ablation import SEEDS
from regimes import resample

DIFF = [
    "tree_gain",
    "attention",
    "mlp_gap",
    "mlp_gain",
    "margin",
    "gate",
    "res",
    "cap_gap",
    "cap_effect",
    "anchor_gap",
    "anchor_effect",
    "uniform_gain",
    "direct_gain",
]


def metrics(p):
    y = p.bp.to_numpy()[:, None]
    lo = p.lo.to_numpy()[:, None]
    hi = p.hi.to_numpy()[:, None]
    result = {}
    for name in ["joint", "direct", "net", "uniform", "flat"]:
        names = [name] if name in ("joint", "direct") else [f"{name}{s}" for s in SEEDS]
        pred = p[names].to_numpy()
        result[name] = abs(pred - y).mean(1)
        result[name + "_out"] = ((pred < lo) | (pred > hi)).mean(1)
        result[name + "_cap"] = abs(pred.clip(lo, hi) - y).mean(1)
        if name != "direct":
            result[name + "_acap"] = abs(
                p[[k + "_acap" for k in names]].to_numpy() - y
            ).mean(1)
    for k in ("gate", "res"):
        result[k] = p[[k + str(s) for s in SEEDS]].mean(axis=1)
    m = pd.DataFrame(result, index=p.index)
    m["tree_gain"] = m.joint - m.net
    m["direct_gain"] = m.direct - m.net
    m["attention"] = m.uniform - m.net
    m["mlp_gap"] = m.flat - m.net
    m["margin"] = m.flat - 1.02 * m.net
    m["mlp_gain"] = m.joint - m.flat
    m["uniform_gain"] = m.joint - m.uniform
    m["cap_gap"] = m.joint_cap - m.net_cap
    m["cap_effect"] = m.tree_gain - m.cap_gap
    m["anchor_gap"] = m.joint_acap - m.net_acap
    m["anchor_effect"] = m.tree_gain - m.anchor_gap
    np.testing.assert_allclose(m.gate + m.res, m.tree_gain, atol=1e-8)
    if not np.isfinite(m).all().all():
        raise ValueError("Invalid scores")
    return m


def groups(p):
    high = p.vol.eq("high")
    return dict(
        all=p.date.notna(),
        high=high,
        extreme=p["tail"].eq("extreme"),
        lag_out=p.lag_out,
        lag_in=~p.lag_out,
        target_out=p.target_out,
        target_in=~p.target_out,
        realized=p.bp.abs() >= 10,
        high_lag_out=high & p.lag_out,
        high_lag_in=high & ~p.lag_out,
        high_target_out=high & p.target_out,
        high_target_in=high & ~p.target_out,
        high_anchor_out=high & p.anchor_out,
        high_anchor_in=high & ~p.anchor_out,
    )


def daily(m, p):
    return m.groupby([p.date, p.venue]).mean().groupby(level=0).mean()


def summarize(p, m, period):
    calendar = pd.date_range(p.date.min(), p.date.max())
    records = []
    intervals = []
    for group, mask in groups(p).items():
        z = p[mask]
        if not len(z):
            continue
        d = daily(m.loc[z.index], z)
        meta = dict(
            period=period,
            group=group,
            days=len(d),
            pairs=len(z),
            targets=len(z.drop_duplicates(["date", "venue", "fam"])),
        )
        records.append({**meta, **d.mean().to_dict()})
        for block in [7, 14, 28]:
            samples = resample(d[DIFF].reindex(calendar).to_numpy(), block)
            for name, vals in zip(DIFF, samples.T):
                bounds = (
                    np.nanquantile(vals, [0.025, 0.975])
                    if np.isfinite(vals).mean() > 0.99
                    else [np.nan, np.nan]
                )
                intervals.append(
                    dict(
                        **meta,
                        block=block,
                        metric=name,
                        mean=d[name].mean(),
                        lo=bounds[0],
                        hi=bounds[1],
                    )
                )
    return pd.DataFrame(records), pd.DataFrame(intervals)


def score(folder):
    p = pd.read_csv(
        folder / "parts.csv.gz", keep_default_na=False, parse_dates=["date"]
    )
    if (
        p.duplicated(["date", "venue", "fam", "source"]).any()
        or not p.groupby(["date", "venue", "fam"]).size().eq(2).all()
    ):
        raise ValueError("Missing pairs")
    m = metrics(p)
    stats = [
        summarize(q, m, period)
        for period, q in [("all", p), ("2026", p[p.date.dt.year == 2026])]
    ]
    for file, tables in zip(["means", "intervals"], zip(*stats)):
        pd.concat(tables).to_csv(folder / (file + ".csv"), index=False)
    event = pd.concat([p[["date", "venue", "fam", "bp", "sd", "vol"]], m], axis=1)
    events = event.groupby(["date", "venue", "fam", "vol"]).mean()
    events.sort_values("tree_gain", ascending=False).to_csv(folder / "events.csv.gz")
    rows = []
    for key in ["all", "high", "extreme", "lag_out", "target_out", "realized"]:
        z = p[groups(p)[key]]
        for fam in sorted(z.fam.unique()):
            sub = z[z.fam != fam]
            rows.append(
                dict(
                    group=key,
                    excluded=fam,
                    **daily(m.loc[sub.index], sub)[DIFF].mean().to_dict(),
                )
            )
    pd.DataFrame(rows).to_csv(folder / "loo.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    score(**vars(parser.parse_args()))
