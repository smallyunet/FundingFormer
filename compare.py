"""Paired forecast errors with date-block resampling across venues."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def compare(run, model, reference, block=7, seed=17):
    rows = []
    keys = ["date", "id", "fam", "bp"]
    for path in sorted(run.glob("*-S/predictions.csv.gz")):
        venue = path.parent.name[:-2]
        s = pd.read_csv(path, keep_default_na=False)
        x = pd.read_csv(run / f"{venue}-X" / path.name, keep_default_na=False)
        pd.testing.assert_frame_equal(s[keys], x[keys])
        for frame, source in [(s, "S"), (x, "X")]:
            e = frame[keys].copy()
            e["venue"] = venue
            e["source"] = source
            e["loss"] = (frame[model] - frame.bp).abs()
            e["reference"] = (frame[reference] - frame.bp).abs()
            rows.append(e)
    if not rows:
        raise ValueError("No predictions")
    errors = pd.concat(rows)
    days = (
        errors.groupby(["date", "venue", "source"])[["loss", "reference"]]
        .mean()
        .unstack()
    )
    if (
        days.isna().any().any()
        or (days.groupby(level=0).size() != errors.venue.nunique()).any()
    ):
        raise ValueError("Unbalanced dates")
    dates = pd.to_datetime(days.index.get_level_values(0).unique())
    if not (np.diff(dates) == pd.Timedelta(days=1)).all():
        raise ValueError("Non-contiguous dates")
    avg = days.groupby(level=0).mean()
    diffs = pd.DataFrame(
        {
            "X minus S": avg.loss.X - avg.loss.S,
            "S minus reference": avg.loss.S - avg.reference.S,
            "X minus reference": avg.loss.X - avg.reference.X,
        }
    )
    n = len(avg)
    if not 1 <= block < n:
        raise ValueError("Invalid block length")
    starts = np.random.default_rng(seed).integers(
        n - block + 1, size=(5000, (n + block - 1) // block)
    )
    indices = (starts[:, :, None] + np.arange(block)).reshape(5000, -1)[:, :n]
    draws = diffs.to_numpy()[indices].mean(1)
    return pd.DataFrame(
        {
            "delta_bp": diffs.mean(),
            "p025": np.quantile(draws, 0.025, axis=0),
            "p975": np.quantile(draws, 0.975, axis=0),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("model")
    p.add_argument("reference")
    p.add_argument("--block", type=int, default=7)
    a = p.parse_args()
    print(compare(a.run, a.model, a.reference, a.block))
