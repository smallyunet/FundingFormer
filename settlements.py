"""Build a regular-grid sensitivity panel from public settlement events."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HOUR = 3600000
DAY = 24 * HOUR


def daily(events):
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
    a["tick"] = a.time_ms.where(abs(a.time_ms - nearest) > 10000, nearest)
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
            rows.append(
                (
                    venue,
                    market,
                    family,
                    pd.Timestamp(day, unit="ms"),
                    g.rate.sum() * 10000,
                )
            )
    return pd.DataFrame(rows, columns="venue id fam date bp".split())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    daily(
        pd.read_csv(
            args.events,
            keep_default_na=False,
            dtype={"venue": str, "id": str, "fam": str},
        )
    ).to_csv(args.out, index=False, mode="x")
