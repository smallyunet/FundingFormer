"""P12 paired family scaling with fixed dates, venue balance and test rows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from ablation import SEEDS
from candidate import groups
from combination import anchors
from rolling import forecast
from study import VENUES, arrays, digest, panel, tree

DATA = "bfd7b9e4fbae95b7ab95d273a1715f87a53fc3a99acc519dc9f1d34a77196109"
SIZES = [16, 32, 64, 128, 256]
DRAWS = [1201, 1202, 1203]


def roster(pool, seed):
    table = pool.groupby(["venue", "fam"]).size().unstack(fill_value=0).loc[VENUES]
    mask = np.tile(table.to_numpy() == 24, (64, 1))
    costs = np.random.default_rng(seed).random(mask.shape)
    costs[~mask] = np.inf
    i, j = linear_sum_assignment(costs)
    if len(i) != 256:
        raise ValueError("Insufficient families")
    return pd.DataFrame(
        dict(venue=np.tile(VENUES, 64), fam=table.columns[j], slot=i // 4)
    )


def subset(pool, plan, size, fixed):
    q = pool.merge(plan.iloc[:size], on=["venue", "fam"]).sort_values(
        ["venue", "slot", "date"]
    )
    if fixed:
        # Rotate families within each venue. Every date has 16 rows per venue.
        day = (q.date - q.date.min()).dt.days
        q = q[(day + q.slot) % (size // 64) == 0]
    expected = 1536 if fixed else size * 24
    if (
        len(q) != expected
        or q.fam.nunique() != size
        or q.groupby(["venue", "date"]).size().ne(expected // 96).any()
        or q.groupby("fam").size().ne(expected // size).any()
    ):
        raise ValueError("Unbalanced panel")
    return q


def run(path, out, seed):
    if digest(path) != DATA or seed not in DRAWS:
        raise ValueError("Unexpected input")
    torch.set_num_threads(1)
    b, x = panel(path)
    main = set(sum(groups().values(), []))
    tr = b[b.date.between("2026-09-26", "2026-10-19") & ~b.fam.isin(main)]
    complete = tr.groupby(["venue", "fam"]).filter(
        lambda g: len(g) == 24 and g.id.nunique() == 1
    )
    extra = set(
        np.random.default_rng(1212).choice(
            sorted(complete.fam.unique()), 48, replace=False
        )
    )
    pool = complete[~complete.fam.isin(extra)]
    plan = roster(pool, seed)
    test = b[b.date.ge("2026-11-01") & b.fam.isin(main | extra)].copy()
    if (
        set(test.fam) & set(plan.fam)
        or set(test.id) & set(pool.id)
        or tr.date.max() >= test.date.min()
    ):
        raise ValueError("Overlap")
    test["group"] = np.where(test.fam.isin(main), "rc2", "extra")
    u, y = arrays(test, x)
    out.mkdir(parents=True)
    plan.to_csv(out / "plan.csv", index=False)
    print(seed, len(test), test.groupby("group").fam.nunique(), flush=True)
    for size in SIZES:
        for fixed in [False, True] if size > 64 else [False]:
            q = subset(pool, plan, size, fixed)
            folder = out / (("equal" if fixed else "full") + str(size))
            folder.mkdir()
            data = arrays(q, x)
            p = forecast(data, u, folder)
            w = np.load(folder / "weights.npy")
            _, res, _ = next(
                tree((data[0], data[1] - anchors(data[0]) @ w), u, 6, [20])
            )
            p["fixed20"] = anchors(u) @ w + res
            nets = np.stack([p[f"net{s}"] for s in SEEDS])
            p["netmean"] = nets.mean(0)
            p["blend3"] = (p["netmean"] + p["joint"]) / 2
            result = test[["venue", "fam", "id", "date", "bp", "group"]].assign(**p)
            if not np.isfinite(result[list(p)]).all().all():
                raise ValueError("Nonfinite prediction")
            result.to_csv(folder / "pred.csv.gz", index=False)
            print(seed, folder.name, len(q), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
