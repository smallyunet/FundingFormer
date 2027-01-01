"""Paired ablation scoring. Differences are positive when the component helps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import Booster

from ablation import VARIANTS, restore
from study import arrays, digest, panel, tree_features

MODELS = ["tree", "last"] + [f"{m}_{h}" for m, h in VARIANTS]
CONTRASTS = {
    "tree_gain": ("tree", "attention_adaptive"),
    "attention_gain": ("uniform_adaptive", "attention_adaptive"),
    "head_gain": ("attention_median", "attention_adaptive"),
    "dynamic_gain": ("attention_static", "attention_adaptive"),
    "anchor_gain": ("attention_median", "attention_static"),
    "flat_gap": ("flat_adaptive", "attention_adaptive"),
    "attention_median_gain": ("uniform_median", "attention_median"),
    "attention_static_gain": ("uniform_static", "attention_static"),
    "uniform_head_gain": ("uniform_median", "uniform_adaptive"),
    "flat_head_gain": ("flat_median", "flat_adaptive"),
    "uniform_vs_tree": ("tree", "uniform_adaptive"),
    "flat_vs_tree": ("tree", "flat_adaptive"),
    "static_vs_tree": ("tree", "attention_static"),
}


def summarize(daily):
    avg = daily.groupby(level="date").mean()
    if not (np.diff(avg.index) == pd.Timedelta(days=1)).all():
        raise ValueError("Incomplete dates")
    if daily.groupby(level="date").size().nunique() != 1:
        raise ValueError("Unbalanced dates")
    delta = pd.DataFrame({k: avg[a] - avg[b] for k, (a, b) in CONTRASTS.items()})
    delta["interaction"] = delta.head_gain - delta.uniform_head_gain
    rows = []
    n = len(avg)
    for block in (3, 7, 14):
        if n < block:
            raise ValueError("Too few dates")
        indices = (
            np.random.default_rng(17).integers(
                n, size=(10000, (n + block - 1) // block)
            )[:, :, None]
            + np.arange(block)
        ).reshape(10000, -1)[:, :n] % n
        for name in delta:
            y = delta[name].to_numpy()
            lo, hi = np.quantile(y[indices].mean(1), [0.025, 0.975])
            rows.append([name, block, y.mean(), lo, hi, int((y > 0).sum()), n])
    return pd.DataFrame(
        rows, columns=["contrast", "block", "gain", "low", "high", "wins", "dates"]
    )


def stats(p, out):
    if not np.isfinite(p[MODELS + ["bp"]]).all().all():
        raise ValueError("Invalid predictions")
    if p.duplicated(["venue", "source", "date", "seed", "fam"]).any():
        raise ValueError("Duplicate keys")
    e = p[MODELS].sub(p.bp, axis=0).abs()
    keys = ["date", "venue", "source", "seed"]
    daily = e.groupby([p[k] for k in keys]).mean()
    daily.to_csv(out / "daily.csv")
    table = summarize(daily)
    table.to_csv(out / "contrasts.csv", index=False)
    daily.mean().sort_values().to_csv(out / "mae.csv", header=["mae"])
    for key in keys:
        daily.groupby(level=key).mean().to_csv(out / (key + ".csv"))
    # Each family has the same number of paired predictions in every venue-day it occurs.
    g = e.groupby([p.date, p.venue, p.fam]).mean()
    groups = g.groupby(level=["date", "venue"])
    totals = groups.sum()
    counts = groups.size()
    loo = {}
    for fam, v in g.groupby(level="fam"):
        missing = v.droplevel("fam").reindex(totals.index)
        sizes = counts - missing.iloc[:, 0].notna().astype(int)
        if sizes.min() > 0:
            loo[fam] = (totals - missing.fillna(0)).div(sizes, axis=0).mean()
    pd.DataFrame(loo).T.to_csv(out / "leave_one_out.csv")
    print(daily.mean().sort_values().round(5))
    print(table[table.block == 7].round(5).to_string(index=False))


@torch.no_grad()
def score(data, folder, out):
    spec = json.loads((folder / "manifest.json").read_text())
    for filename, expected in spec["files"].items():
        if digest(folder / filename) != expected:
            raise ValueError("Changed model or training keys")
    b, x = panel(data)
    b = b[b.venue.isin(spec["venues"])]
    if set(b.fam) & set(spec["families"]):
        raise ValueError("Asset leakage")
    begin, end = (
        ("2025-05-01", "2025-06-30")
        if spec["external"]
        else ("2026-11-01", "2026-12-31")
    )
    frames = []
    for venue in spec["venues"]:
        sub = b[b.venue == venue]
        if set(sub.date) != set(pd.date_range(begin, end)):
            raise ValueError(f"Incomplete calendar {venue}")
        u, _ = arrays(sub, x)
        t = torch.tensor(u, dtype=torch.float32)
        for seed in spec["seeds"]:
            for src in "SX":
                run = folder / f"{venue}-{src}-{seed}"
                train = pd.read_csv(run / "keys.csv.gz", keep_default_na=False)
                if (
                    not (train.venue.eq(venue) == (src == "S")).all()
                    or not (train.date < begin).all()
                ):
                    raise ValueError("Wrong source or date")
                if src == "S":
                    keys = train[["date", "fam"]]
                else:
                    pd.testing.assert_frame_equal(keys, train[["date", "fam"]])
                pred = sub[["venue", "date", "fam", "id", "bp"]].assign(
                    source=src, seed=seed, last=u[:, -1, 0]
                )
                pred["tree"] = Booster(model_file=str(run / "tree.txt")).predict(
                    tree_features(u, "intraday"), num_threads=2
                )
                for mixer, head in VARIANTS:
                    name = f"{mixer}_{head}"
                    pred[name] = restore(run / f"{name}.npz", mixer, head)(t).numpy()
                frames.append(pred)
    p = pd.concat(frames, ignore_index=True)
    print("targets", len(b), "families", b.fam.nunique())
    out.mkdir(exist_ok=False, parents=True)
    p.to_csv(out / "predictions.csv.gz", index=False)
    (out / "inputs.json").write_text(
        json.dumps(
            dict(
                panel=digest(data),
                models=digest(folder / "manifest.json"),
                code=digest(__file__),
            )
        )
    )
    stats(p, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["data", "folder", "out"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    score(**vars(args))
