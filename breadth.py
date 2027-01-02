"""Exploratory P11 market-wide calibration using lagged source histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from adaptive import STAGES, calibrate, inner
from historical import NEW, SOURCES, TRAIN
from residuals import jobs, keys
from residual_score import daily
from regimes import resample
from study import digest


def market(raw, universe):
    # A seven-day window is known at the NEXT day's opening boundary.
    p = raw[raw.fam.isin(universe)].sort_values(["id", "date"]).copy()
    if p.duplicated(["id", "date"]).any():
        raise ValueError("Duplicate market day")
    group = p.groupby("id")
    full = (p.date - group.date.shift(6)) == pd.Timedelta(days=6)
    p["sd"] = group.bp.rolling(7).std(ddof=0).reset_index(level=0, drop=True)
    p = p[full].drop_duplicates(["venue", "fam", "date"])
    g = p.groupby(["venue", "date"]).sd
    z = g.median().rename("sd").to_frame()
    z["n"] = g.size()
    z = z.reset_index()
    z.date += pd.Timedelta(days=1)
    z["flag"] = np.where(z.n < 3, -1, (z.sd >= 1).astype(int))
    return z.set_index(["venue", "date"]).flag


def fit_table(oof, signal, conditional):
    pooled = calibrate(oof)
    flag = oof.date.map(signal).fillna(-1).to_numpy(dtype=int)
    states = (
        oof.state.to_numpy(dtype=int) // 2
        if conditional
        else np.zeros(len(oof), dtype=int)
    )
    rows = [pooled[0]]
    for s in range(3 if conditional else 1):
        for v in [0, 1]:
            rows.append(calibrate(oof[(flag == v) & (states == s)], pooled)[0])
    return np.array(rows)


def run(root, out, worker, workers):
    if not 0 <= worker < workers:
        raise ValueError("worker")
    out.mkdir(exist_ok=True, parents=True)
    raw = [
        pd.read_csv(root / f, parse_dates=["date"], keep_default_na=False)
        for f in ("P6/daily.csv.gz", "P9-A/data/daily.csv.gz")
    ]
    cache = {}
    for name, sha, sets, x, te, u, sources, path in jobs(root, worker, workers):
        if name.startswith("long"):
            continue
        file = out / (name + ".csv.gz")
        label = name.split("-")[0]
        historical = label == "matched"
        if label not in cache:
            roster = (
                TRAIN
                if historical
                else json.loads((path.parent / "split.json").read_text())["train"]
            )
            if set(roster) & set(te.fam):
                raise ValueError("Roster leakage")
            cache[label] = market(raw[int(historical)], roster)
        log = root / "P11/fits" / (name + ".json")
        lock = json.loads(log.read_text())
        data = log.with_suffix(".csv.gz")
        if digest(data) != lock["sha"] or sha != lock["data"]:
            raise ValueError("Changed P11 data")
        q = pd.read_csv(data, parse_dates=["date"], keep_default_na=False)
        frames = []
        for v, tr, a in zip(sources, sets, lock["fits"]):
            b = q[q.source == v].copy()
            if keys(tr) != a["train"] or tr.date.max() >= b.date.min():
                raise ValueError("Training mismatch")
            oof, folds = inner(tr, x)
            if folds != a["folds"]:
                raise ValueError("Nested splits changed")
            signal = cache[label].loc[v]
            flag = b.date.map(signal).fillna(-1).to_numpy(dtype=int)
            b["flag"] = flag
            for k, c in [("market", False), ("crossed", True)]:
                w = fit_table(oof, signal, c)
                np.testing.assert_allclose(w[0], a["table"][0]["pooled"], atol=1e-8)
                ix = np.where(
                    flag < 0, 0, 1 + flag + (2 * (b.state.to_numpy() // 2) if c else 0)
                )
                b[k] = (b[STAGES].to_numpy() * w[ix]).sum(1)
            frames.append(
                b[["venue", "date", "fam", "source", "flag", "market", "crossed"]]
            )
        pd.concat(frames).to_csv(file, index=False)
        print(name, flush=True)


def score(root, out):
    results = []
    for panel, pattern in [("rolling", "80*.csv.gz"), ("new", "matched-*.csv.gz")]:
        frames = []
        files = sorted((root / "P11/fits").glob(pattern))
        if len(files) != (220 if panel == "rolling" else 9):
            raise ValueError("Missing files")
        for f in files:
            p = pd.read_csv(f, parse_dates=["date"], keep_default_na=False)
            b = pd.read_csv(out / f.name, parse_dates=["date"], keep_default_na=False)
            if not b[["date", "venue", "fam", "source"]].equals(
                p[["date", "venue", "fam", "source"]]
            ):
                raise ValueError("Order mismatch")
            b["split"] = f.stem.split("-")[0]
            b["missing"] = b.flag < 0
            b["active"] = b.flag == 1
            for k in ["market", "crossed"]:
                b[k] = abs(b[k] - p.bp)
            frames.append(b)
        q = pd.concat(frames, ignore_index=True)
        if panel == "new":
            q = q[q.venue.isin(SOURCES) & q.fam.isin(NEW)]
        d = daily(q, SOURCES, 10 if panel == "rolling" else 1)
        old = pd.read_csv(
            root / "P11/results" / (panel + ".csv"), parse_dates=["date"]
        ).set_index("date")
        pd.testing.assert_index_equal(old.index, d.index)
        d.to_csv(out / (panel + "-daily.csv"))
        for key in ["market", "crossed"]:
            for ref in ["fixed20", "mix", "adaptive", "pooled"]:
                dif = old[ref] - d[key]
                lo, hi = np.quantile(
                    resample(dif.to_numpy()[:, None], 14), [0.025, 0.975]
                )
                results.append(
                    dict(
                        panel=panel,
                        policy=key,
                        baseline=ref,
                        mae=d[key].mean(),
                        gain=dif.mean(),
                        lo=lo,
                        hi=hi,
                        missing=d.missing.mean(),
                        active=d.active.mean(),
                    )
                )
    table = pd.DataFrame(results)
    table.to_csv(out / "comparisons.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        score(args.root, args.out)
    else:
        run(args.root, args.out, args.worker, args.workers)
