"""Two-venue rolling P5 comparisons with lagged regime labels."""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from ablation import fit, SEEDS
from combination import anchors, boost, combine, static
from study import arrays, digest, match, panel, tree, tree_features, VENUES
from model import save


def windows():
    for date in pd.date_range("2023-05-01", "2026-11-01", freq="2MS"):
        yield date - pd.DateOffset(months=4), date, date + pd.DateOffset(months=2)


def label(df, x):
    d = x[:, :, 0]
    sd = d.std(axis=1)
    q = df.copy()
    q["sd"] = sd
    q["vol"] = np.select([sd < 1, sd < 5], ["low", "mid"], default="high")
    q["market"] = np.where(
        q.groupby("date").sd.transform("median") >= 1, "active", "calm"
    )
    q["tail"] = np.where(abs(d).max(axis=1) >= 10, "extreme", "normal")
    q["sign"] = np.select(
        [d[:, -1] < 0, d[:, -1] > 0], ["negative", "positive"], default="zero"
    )
    q["count"] = np.where(x[:, -1, 4:].sum(1) > 3, "fast", "regular")
    return q


def forecast(data, u, run):
    x, y = data
    a, b = anchors(x), anchors(u)
    model = boost(tree_features(x, "intraday"), a, y, 6)
    model.save_model(str(run / "joint.txt"))
    raw = model.predict(tree_features(u, "intraday"), raw_score=True, num_threads=2)
    pred = {"joint": combine(b, raw)[0]}
    w = static(a, y)
    np.save(run / "weights.npy", w)
    for name, base, offset in [("direct", 0, 0), ("fixed", a @ w, b @ w)]:
        _, p, m = next(tree((x, y - base), u, 6, [160]))
        pred[name] = offset + p
        m.booster_.save_model(str(run / (name + ".txt")))
    with torch.no_grad():
        t = torch.tensor(u, dtype=torch.float32)
    for seed in SEEDS:
        net = fit(data, "attention", "adaptive", seed)
        save(net, run / f"net{seed}.npz")
        with torch.no_grad():
            pred[f"net{seed}"] = net(t).numpy()
    return pred


def roll(data, families, out):
    spec = json.loads(families.read_text())
    train, test = [set(spec[k].split()) for k in ("external_train", "external_test")]
    if train & test or not train or not test:
        raise ValueError("Need two disjoint family lists")
    b, x = panel(data)
    venues = VENUES[:2]
    if set(b.venue) != set(venues):
        raise ValueError("Need Binance and Bybit")
    out.mkdir(exist_ok=False, parents=True)
    (out / "inputs.json").write_text(
        json.dumps(
            {
                k: digest(v)
                for k, v in dict(data=data, families=families, code=__file__).items()
            }
        )
    )
    for start, date, end in windows():
        tr = b[b.fam.isin(train) & (b.date >= start) & (b.date < date)]
        te = b[b.fam.isin(test) & (b.date >= date) & (b.date < end)]
        for v in venues:
            if set(te.date[te.venue == v]) != set(
                pd.date_range(date, end, inclusive="left")
            ):
                raise ValueError("Incomplete test calendar")
        u, _ = arrays(te, x)
        q = label(te[["venue", "fam", "id", "date", "bp"]], u)
        q["fold_start"] = date
        local, other = match(tr, venues[0], 17)
        pd.testing.assert_frame_equal(local[["fam", "date"]], other[["fam", "date"]])
        frames = []
        for v, frame in zip(venues, (local, other)):
            if not frame.venue.eq(v).all() or set(frame.date) != set(
                pd.date_range(start, date, inclusive="left")
            ):
                raise ValueError("Training coverage")
            run = out / (date.strftime("%Y-%m") + "-" + v)
            run.mkdir()
            frame[["venue", "fam", "id", "date"]].to_csv(
                run / "keys.csv.gz", index=False
            )
            pred = forecast(arrays(frame, x), u, run)
            frames.append(q.assign(source=np.where(q.venue == v, "S", "X"), **pred))
            print(run.name, len(frame), len(q), flush=True)
        pd.concat(frames).to_csv(
            out / (date.strftime("%Y-%m") + ".csv.gz"), index=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "families", "out"]:
        parser.add_argument(name, type=Path)
    torch.set_num_threads(3)
    roll(**vars(parser.parse_args()))
