"""Build a regular-grid sensitivity panel from public settlement events."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HOUR = 3600000
DAY = 24 * HOUR


def daily(events, intraday=False):
    """Only admit bracketed days with a uniform settlement grid.

    A regular observed grid is not proof of an exchange's historical schedule.
    """
    a = events[["venue", "id", "fam", "time_ms", "rate"]].copy()
    if (
        not np.isfinite(a[["time_ms", "rate"]]).all().all()
        or (a.time_ms % 1 != 0).any()
    ):
        raise ValueError("Expected finite rates and integer epoch milliseconds")
    nearest = (a.time_ms / HOUR).round().astype("int64") * HOUR
    a["tick"] = a.time_ms.where(
        abs(a.time_ms - nearest) > (60000 if intraday else 10000), nearest
    )
    if a.groupby("id")[["venue", "fam"]].nunique().gt(1).any().any():
        raise ValueError("Unstable contract ID")
    if a.duplicated(["id", "tick"]).any():
        raise ValueError("Resolve duplicate ticks first")
    a["day"] = ((a.tick - 1) // DAY) * DAY
    rows = []
    for (venue, market, family), data in a.groupby(["venue", "id", "fam"]):
        ticks = set(data.tick)
        for day, g in data.groupby("day"):
            if day not in ticks or len(g) not in [3, 4, 6, 8, 12, 24]:
                continue
            step = DAY // len(g)
            if sorted(g.tick) != list(range(int(day) + step, int(day) + DAY + 1, step)):
                continue
            row = [
                venue,
                market,
                family,
                pd.Timestamp(day, unit="ms"),
                g.rate.sum() * 10000,
            ]
            if intraday:
                bins = (g.tick - day - 1) // (8 * HOUR)
                rates = g.rate.to_numpy()
                row.extend(np.bincount(bins, weights=rates * 10000, minlength=3))
                row.extend(np.bincount(bins, minlength=3))
            rows.append(row)
    columns = ["venue", "id", "fam", "date", "bp"]
    if intraday:
        columns += ["r0", "r1", "r2", "n0", "n1", "n2"]
    return pd.DataFrame(rows, columns=columns)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--intraday",
        action="store_true",
        help="Include eight-hour features and snap within 60 seconds as in rolling runs",
    )
    args = p.parse_args()
    daily(
        pd.read_csv(
            args.events,
            keep_default_na=False,
            dtype={"venue": str, "id": str, "fam": str},
        ),
        intraday=args.intraday,
    ).to_csv(args.out, index=False, mode="x")
