"""Simple paired reference forecasts on the exact rolling training rows."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from benchmark import baselines
from combination import anchors
from extremes import batches
from regimes import NETS, resample


def references(data, folder, out):
    tables = []
    for old, (x, y), q, u in batches(data, folder):
        ref = baselines(x[:, :, 0], y, u[:, :, 0], 17)
        a = anchors(u)
        ref.update(
            last8x3=a[:, 3],
            equal=a.mean(axis=1),
            convex=a @ np.load(old / "weights.npy"),
        )
        errors = pd.DataFrame(ref).sub(q.bp, axis=0).abs()
        errors["net"] = q[NETS].sub(q.bp, axis=0).abs().mean(axis=1)
        for name in ["joint", "direct", "fixed"]:
            errors[name] = (q[name] - q.bp).abs()
        # Score each seed's forecast blend before averaging absolute errors.
        blend = q[NETS].add(q.joint, axis=0) / 2
        errors["blend"] = blend.sub(q.bp, axis=0).abs().mean(axis=1)
        errors["switch"] = errors.net.where(q.vol == "high", errors.joint)
        if not np.isfinite(errors).all().all():
            raise ValueError(old.name)
        tables.append(errors.assign(date=q.date, venue=q.venue, vol=q.vol))
    e = pd.concat(tables, ignore_index=True)
    dates = pd.date_range(e.date.min(), e.date.max())
    results = []
    for group, part in [
        ("all", e),
        ("high", e[e.vol == "high"]),
        ("low", e[e.vol == "low"]),
    ]:
        d = (
            part.drop(columns="vol")
            .groupby(["date", "venue"])
            .mean()
            .groupby(level=0)
            .mean()
            .reindex(dates)
        )
        diff = d.sub(d.net, axis=0)
        against_tree = d.sub(d.joint, axis=0)
        tree_lo, tree_hi = np.nanquantile(
            resample(against_tree.to_numpy(), 14), [0.025, 0.975], axis=0
        )
        lo, hi = np.nanquantile(resample(diff.to_numpy(), 14), [0.025, 0.975], axis=0)
        results.append(
            pd.DataFrame(
                dict(
                    group=group,
                    mae=d.mean(),
                    minus_net=diff.mean(),
                    low=lo,
                    high=hi,
                    minus_joint=against_tree.mean(),
                    joint_low=tree_lo,
                    joint_high=tree_hi,
                )
            )
        )
    pd.concat(results).to_csv(out, index_label="model", mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "folder", "out"]:
        parser.add_argument(key, type=Path)
    references(**vars(parser.parse_args()))
