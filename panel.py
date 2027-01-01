"""Daily funding in basis points. Each date names the start of its UTC day."""

import hashlib
import pandas as pd
import numpy as np

FEATURES = [f"lag{j}" for j in range(7, 0, -1)]
KEY = ["fam", "date"]


def fold(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 10


def windows(data):
    a = data[["venue", "id", "fam", "date", "bp"]].copy()
    a["date"] = pd.to_datetime(a.date, format="%Y-%m-%d")
    if (
        (a.date != a.date.dt.normalize()).any()
        or a.duplicated(["id", "date"]).any()
        or not np.isfinite(a.bp).all()
    ):
        raise ValueError("Require unique, finite UTC contract days")
    if (
        a[["id", "fam", "venue"]].isna().any().any()
        or (a[["id", "fam", "venue"]] == "").any().any()
        or a.groupby("id")[["fam", "venue"]].nunique().gt(1).any().any()
    ):
        raise ValueError("Inconsistent contract metadata")
    a = a.sort_values(["id", "date"])
    groups = a.groupby("id")
    for j, key in zip(range(7, 0, -1), FEATURES):
        a[key] = groups.bp.shift(j)
    a = a[(a.date - groups.date.shift(7)) == pd.Timedelta(days=7)].copy()
    a["fold"] = a.fam.map(fold)
    return (
        a.drop_duplicates(["venue", *KEY])
        .sort_values(["venue", *KEY])
        .reset_index(drop=True)
    )


def split(a, train_end, valid_end):
    cutoff, end = pd.Timestamp(train_end), pd.Timestamp(valid_end)
    train = a[(a.fold < 6) & (a.date < cutoff)]
    valid = a[a.fold.isin([6, 7]) & (a.date >= cutoff) & (a.date < end)]
    if train.empty or valid.empty or set(train.fam) & set(valid.fam):
        raise ValueError("Need disjoint training and validation families")
    return train, valid


def match(train, venue, seed):
    local = train[train.venue == venue]
    other = (
        train[train.venue != venue]
        .sample(frac=1, random_state=seed)
        .drop_duplicates(KEY)
    )
    keys = local[KEY].merge(other[KEY], on=KEY, validate="one_to_one")
    if keys.empty:
        raise ValueError("No matched asset-days")
    return tuple(
        keys.merge(frame, on=KEY, validate="one_to_one") for frame in (local, other)
    )


def synthetic():
    rng = np.random.default_rng(17)
    records = []
    for j in range(40):
        for v in ["east", "west"]:
            rate = 0.0
            for d in pd.date_range("2026-07-01", "2026-10-31"):
                rate = 0.6 * rate + rng.normal() + (0.4 if v == "east" else 0)
                records.append((v, f"{v}-{j}", f"asset{j}", d, rate))
    return pd.DataFrame(records, columns="venue id fam date bp".split())
