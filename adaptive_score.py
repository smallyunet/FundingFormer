"""Calendar-paired P11 inference and diagnostics for the frozen policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import REF, STAGES, WEIGHTS, apply_policy
from historical import NEW, SOURCES
from historical_score import BROAD
from regimes import resample
from residual_score import CELL, MAIN, daily
from residuals import SPEC, splits, windows
from study import VENUES, digest

PRIMARY = ["fixed20", "mix"]
POLICIES = ["adaptive", "pooled", "volatility", "placebo", "scaled", "half"]
MODELS = (
    STAGES
    + POLICIES
    + ["joint", "net", "mix", "mix3"]
    + REF[1:]
    + ["mix" + k[3:] for k in REF[1:]]
)


def losses(q):
    out = q[STAGES + POLICIES + REF].sub(q.bp, axis=0).abs()
    out["net"] = out[REF[1:]].mean(1)
    mixed = q[REF[1:]].add(q.joint, axis=0) / 2
    out["mix3"] = abs(mixed.mean(1) - q.bp)
    for key in REF[1:]:
        out["mix" + key[3:]] = abs(mixed[key] - q.bp)
    out["mix"] = mixed.sub(q.bp, axis=0).abs().mean(1)
    out["move"] = abs(q.adaptive - q.convex)
    out["move20"] = abs(q.fixed20 - q.convex)
    out["change"] = abs(q.adaptive - q.pooled)
    if not np.isfinite(out).all().all():
        raise ValueError("Nonfinite error")
    return out


def load(root, names, audit):
    frames = []
    for name in names:
        log = root / "P11/fits" / (name + ".json")
        file = log.with_suffix(".csv.gz")
        info = json.loads(log.read_text())
        if (
            info["prior"] != digest(root / "P10/fits" / log.name)
            or digest(file) != info["sha"]
            or any(
                digest(Path(__file__).with_name(f)) != h
                for f, h in info["code"].items()
            )
        ):
            raise ValueError("Changed inputs")
        q = pd.read_csv(file, parse_dates=["date"], keep_default_na=False)
        if len(q) != len(info["fits"]) * info["targets"]:
            raise ValueError("Size mismatch")
        for a in info["fits"]:
            b = q[q.source == a["source"]]
            if (
                len(b) != info["targets"]
                or a["end"] >= a["start"]
                or any(
                    f["fit_end"] >= f["begin"] or f["end"] > a["end"]
                    for f in a["folds"]
                )
                or sum(f["m"] for f in a["folds"]) != a["oof"]
            ):
                raise ValueError("Invalid inner/outer timestamps or counts")
            replay = apply_policy(b[STAGES].to_numpy(), b.state.to_numpy(), a["table"])
            np.testing.assert_allclose(b[replay.columns], replay, atol=1e-8, rtol=0)
            audit.append(
                dict(
                    name=name,
                    source=a["source"],
                    n=a["n"],
                    folds=len(a["folds"]),
                    oof=a["oof"],
                    days=a["days"],
                    replay=a["replay"],
                )
            )
        z = q[
            ["venue", "fam", "source", "date", "state", "multiplier"] + WEIGHTS
        ].copy()
        z["split"], z["window"] = name.split("-", 1)
        frames.append(pd.concat([z, losses(q)], axis=1))
    p = pd.concat(frames, ignore_index=True)
    if p.duplicated(CELL + ["fam", "source"]).any():
        raise ValueError("Duplicate forecasts")
    return p


def intervals(d, panel):
    gaps = d[[k for k in MODELS if k != "adaptive"]].sub(d.adaptive, axis=0)
    for k in ["pooled", "volatility", "scaled", "half"]:
        gaps["fixed20_vs_" + k] = d.fixed20 - d[k]
        gaps["mix_vs_" + k] = d.mix - d[k]
    grid = gaps.reindex(pd.date_range(d.index.min(), d.index.max()))
    for block in [14, 7, 28, 61] if panel in MAIN else [14]:
        samples = resample(grid.to_numpy(), block)
        for k, v in zip(gaps, samples.T):
            alpha = 0.00625 if panel in MAIN and k in PRIMARY else 0.025
            if np.isfinite(v).mean() < 0.99:
                raise ValueError("Insufficient coverage")
            lo, hi = np.nanquantile(v, [alpha, 1 - alpha])
            yield dict(
                panel=panel,
                contrast=k,
                block=block,
                level=1 - 2 * alpha,
                gain=gaps[k].mean(),
                lo=lo,
                hi=hi,
                median=gaps[k].median(),
                days=len(d),
                wins=int((gaps[k] > 0).sum()),
            )


def breakdown(p, panel):
    # Keep the original date, venue and orientation weights in every slice.
    mass = 1 / p.groupby(CELL).fam.transform("size")
    mass /= mass.sum()
    cols = [
        "adaptive",
        "fixed20",
        "mix",
        "pooled",
        "convex",
        "volatility",
        "scaled",
        "placebo",
        "multiplier",
        "move",
        "move20",
        "change",
    ] + WEIGHTS
    z = p[cols].mul(mass, axis=0)
    z["mass"] = mass
    for k, g in {
        "state": p.state,
        "venue": p.venue,
        "source": np.where(p.venue == p.source, "same", "cross"),
        "year": p.date.dt.year,
        "window": p.window,
        "split": p.split,
    }.items():
        for label, vals in z.groupby(g):
            r = vals.sum()
            gains = {
                "contribution_" + c: r[c] - r.adaptive for c in PRIMARY + ["pooled"]
            }
            yield dict(
                panel=panel,
                kind=k,
                label=label,
                mass=r.mass,
                **(r[cols] / r.mass).to_dict(),
                **gains,
            )


def leave_one(p, panel):
    cols = ["adaptive", "fixed20", "mix", "pooled"]
    by = p.groupby(CELL + ["fam"])[cols].mean()
    total = by.groupby(level=CELL).sum()
    n = by.groupby(level=CELL).size()
    base = total.div(n, axis=0)
    days = base.groupby(level=0).mean()
    cells = len(base) / len(days)
    for fam, g in by.groupby(level="fam"):
        h = g.droplevel("fam")
        size = n.loc[h.index]
        change = (total.loc[h.index] - h).div(
            (size - 1).replace(0, np.nan), axis=0
        ) - base.loc[h.index]
        delta = change.groupby(level=0).sum() / cells
        valid = days.drop(size[size == 1].index.get_level_values(0).unique())
        modified = valid + delta.reindex(valid.index, fill_value=0)
        yield dict(panel=panel, drop=fam, days=len(valid), **modified.mean().to_dict())


def report(root, out):
    out.mkdir(exist_ok=True, parents=True)
    audit, means, ci, parts, loo = [], [], [], [], []

    def score(name, p, venues=SOURCES, directions=1):
        d = daily(p.drop(columns=["state"]), venues, directions)
        old = pd.read_csv(
            root / "P10/results" / (name + ".csv"), parse_dates=["date"]
        ).set_index("date")
        cols = STAGES + (["joint", "net", "mix"] if "mix" in old else [])
        pd.testing.assert_index_equal(d.index, old.index)
        np.testing.assert_allclose(d[cols], old[cols], atol=1e-6, rtol=0)
        d.to_csv(out / (name + ".csv"))
        ok = p[p.date.isin(d.index)]
        targets = ok[["date", "fam", "venue"]].drop_duplicates()
        means.append(
            dict(
                panel=name,
                days=len(d),
                first=d.index.min(),
                end=d.index.max(),
                tickers=targets.fam.nunique(),
                targets=len(targets),
                rows=len(ok),
                **d.mean().to_dict(),
            )
        )
        ci.extend(intervals(d, name))
        if name in MAIN:
            parts.extend(breakdown(ok, name))
            loo.extend(leave_one(ok, name))
        for year, a in d.groupby(d.index.year):
            means.append(
                dict(
                    panel=f"{name}_{year}",
                    days=len(a),
                    first=a.index.min(),
                    end=a.index.max(),
                    **a.mean().to_dict(),
                )
            )

    names = [
        f"{tag}-{date:%Y-%m}"
        for tag, _, _ in splits(json.loads(SPEC.read_text()))
        for _, date, _ in windows()
    ]
    q = load(root, names, audit)
    if not q.groupby(["date", "fam", "venue"]).size().eq(10).all():
        raise ValueError("Missing P8 orientations")
    score("rolling", q, SOURCES, 10)
    del q
    for group, count in [("matched", 9), ("long", 16)]:
        names = sorted(f.stem for f in (root / "P10/fits").glob(group + "-*.json"))
        if len(names) != count:
            raise ValueError("Unexpected historical grid")
        q = load(root, names, audit)
        b = q[q.venue.isin(SOURCES)]
        new = b[b.fam.isin(NEW)]
        score(group + "_control", b[~b.fam.isin(NEW)])
        if group == "long":
            score("long_new", new)
            score("long_binance_new", new[new.venue == "binance"], ["binance"])
            continue
        score("new", new)
        count = new.groupby(["date", "venue"]).fam.nunique().unstack()
        for k in (2, 5, 10, 20):
            score(
                "min" + str(k),
                new[new.date.isin(count.index[(count >= k).all(axis=1)])],
            )
        score(
            "overlap", new[new.groupby(["date", "fam"]).venue.transform("nunique") == 2]
        )
        score("strict", new[~new.fam.isin(BROAD)])
        for v in SOURCES:
            score(v, new[new.venue == v], [v])
        score("deribit", q[q.venue == "deribit"], ["deribit"])
        ku = q[q.venue == "kucoin"]
        score("kucoin_new", ku[ku.fam.isin(NEW)], ["kucoin"])
        score("kucoin_control", ku[~ku.fam.isin(NEW)], ["kucoin"])
    for name, venues in [("late", SOURCES), ("held", VENUES), ("fresh", VENUES)]:
        q = load(root, [name + "-" + v for v in venues], audit)
        score(name, q, venues)
        for v in venues:
            score(name + "_" + v, q[q.venue == v], [v])
    for name, rows in [
        ("audit", audit),
        ("mae", means),
        ("intervals", ci),
        ("breakdown", parts),
        ("leave_one", loo),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    table = pd.DataFrame(ci)
    main = table[
        table.panel.isin(MAIN) & table.contrast.isin(PRIMARY) & (table.block == 14)
    ]
    if len(main) != 4:
        raise ValueError("Missing tests")
    print(main.to_string(index=False))
    print("Replicated over both:", main.lo.gt(0).all())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    report(**vars(parser.parse_args()))
