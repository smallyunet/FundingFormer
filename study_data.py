"""Prepare separate development and evaluation files for the 2026 study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from panel import fold
from study import panel


def demo():
    """Small artificial panel for exercising the study, with no market data."""
    rng = np.random.default_rng(432)
    rows = []
    for venue in ("binance", "bybit", "mexc", "okx"):
        for i in range(24):
            fam = f"toy{i}"
            start = "2026-09-01" if fold(fam) < 8 else "2026-10-25"
            end = "2026-10-31" if fold(fam) < 8 else "2026-12-31"
            dates = pd.date_range(start, end)
            x = rng.normal(size=(len(dates), 3))
            x[:, 1:] += x[:, :1] * 0.3
            frame = pd.DataFrame(x, columns=["r0", "r1", "r2"])
            rows.append(
                frame.assign(
                    n0=1,
                    n1=1,
                    n2=1,
                    venue=venue,
                    fam=fam,
                    id=f"{venue}-{fam}",
                    date=dates,
                    bp=x.sum(1),
                )
            )
    return pd.concat(rows, ignore_index=True)


def split_files(data, out):
    data = data.copy()
    data["date"] = pd.to_datetime(data.date, format="%Y-%m-%d")
    idx = data.fam.map(fold)
    dev = data[(idx < 8) & (data.date < "2026-11-01")]
    held = data[(idx >= 8) & (data.date >= "2026-10-25") & (data.date < "2027-01-01")]
    if set(dev.id) & set(held.id):
        raise ValueError("Contract ID crosses family splits")
    out.mkdir(exist_ok=False, parents=True)
    for tag, part in [("dev", dev), ("held", held)]:
        path = out / f"{tag}.csv.gz"
        part.to_csv(path, index=False)
        b, _ = panel(path)
        if b.empty:
            raise ValueError("No complete windows for " + tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = (
        demo()
        if a.demo
        else pd.read_csv(
            a.data, keep_default_na=False, dtype={"id": str, "venue": str, "fam": str}
        )
    )
    split_files(data, a.out)
