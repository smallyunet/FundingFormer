"""Paired date-block comparisons for combination.py runs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ["tree", "combo", "ridge", "static_tree", "gate", "staged", "joint", "net"]
KEY = ["date", "venue", "source", "seed"]


def paired(daily):
    avg = daily.groupby(level="date").mean()
    if len(avg) != 61 or not (np.diff(avg.index) == pd.Timedelta(days=1)).all():
        raise ValueError("Incomplete dates")
    rows = []
    for block in (3, 7, 14):
        idx = (
            np.random.default_rng(17).integers(
                61, size=(10000, (61 + block - 1) // block)
            )[:, :, None]
            + np.arange(block)
        ).reshape(10000, -1)[:, :61] % 61
        for m, ref in [(m, "net") for m in MODELS[:-1]] + [
            ("tree", m) for m in ("static_tree", "staged", "joint")
        ]:
            d = (avg[m] - avg[ref]).values
            lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
            rows.append([m, ref, block, d.mean(), lo, hi, int((d > 0).sum())])
    return pd.DataFrame(
        rows, columns=["model", "reference", "block", "gap", "low", "high", "wins"]
    )


def summarize(p, out):
    if not np.isfinite(p[MODELS + ["bp"]]).all().all():
        raise ValueError("Invalid prediction")
    if (
        p.duplicated(KEY + ["fam"]).any()
        or not p.groupby(["venue", "date", "fam"]).size().eq(6).all()
    ):
        raise ValueError("Incomplete pairs")
    e = p[MODELS].sub(p.bp, axis=0).abs()
    daily = e.groupby([p[k] for k in KEY]).mean()
    if not daily.groupby(level="date").size().eq(6 * p.venue.nunique()).all():
        raise ValueError("Incomplete dates or sources")
    table = paired(daily)
    out.mkdir(exist_ok=False)
    daily.mean().to_csv(out / "mae.csv", header=["mae"])
    table.to_csv(out / "paired.csv", index=False)
    for key in KEY:
        daily.groupby(level=key).mean().to_csv(out / f"{key}.csv")
    print(out.name, len(p) // 6, p.fam.nunique(), daily.mean().round(5).to_dict())
    print(
        table[(table.block == 7) & (table.reference == "net")]
        .round(5)
        .to_string(index=False)
    )


def score(root):
    frames = {}
    for year in range(23, 27):
        p = pd.read_csv(
            root / f"fit{year}" / "predictions.csv.gz",
            keep_default_na=False,
            parse_dates=["date"],
        )
        for i, q in p.groupby("sample"):
            frames[f"{year}_{i}"] = q
    common = None
    for key in ("23_0", "24_0", "25_0"):
        p = frames[key]
        n = p.groupby("fam").size()
        full = set(n[n == 61 * 2 * 6].index)
        common = full if common is None else common & full
    print("Full common test families", sorted(common))
    for key, p in frames.items():
        summarize(p, root / key)
        if not key.startswith("26"):
            summarize(p[p.fam.isin(common)], root / (key + "_common"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    score(**vars(parser.parse_args()))
