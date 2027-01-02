"""Paired P12 scores. Equal weight per date and venue, then across draws."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scaling import DRAWS, SEEDS, SIZES, VENUES

MODELS = ["direct", "joint", "fixed20", "single", "netmean", "blend3"]
ARMS = [f"full{s}" for s in SIZES] + ["equal128", "equal256"]


def interval(diff):
    rng = np.random.default_rng(1213)
    n = len(diff)
    starts = rng.integers(n, size=(10000, (n + 6) // 7))
    idx = (starts[:, :, None] + np.arange(7)).reshape(len(starts), -1)[:, :n] % n
    return np.quantile(np.asarray(diff)[idx].mean(1), [0.025, 0.975])


def score(root):
    reference = None
    frames = []
    endpoints = []
    for draw in DRAWS:
        for arm in ARMS:
            p = pd.read_csv(
                root / str(draw) / arm / "pred.csv.gz", keep_default_na=False
            )
            keys = p[["venue", "date", "fam", "id", "bp", "group"]]
            if reference is None:
                reference = keys.copy()
                if (
                    keys.duplicated(["venue", "fam", "date"]).any()
                    or keys.groupby("venue").date.nunique().to_dict()
                    != dict.fromkeys(VENUES, 61)
                    or keys.fam.nunique() != 96
                ):
                    raise ValueError("Invalid evaluation grid")
                keys.groupby(["venue", "group"]).agg(
                    rows=("id", "size"), families=("fam", "nunique")
                ).to_csv(root / "test.csv")
            pd.testing.assert_frame_equal(reference, keys)
            loss = p[MODELS[:3] + MODELS[4:]].sub(p.bp, axis=0).abs()
            loss["single"] = (
                p[[f"net{s}" for s in SEEDS]].sub(p.bp, axis=0).abs().mean(axis=1)
            )
            if not np.isfinite(loss.values).all():
                raise ValueError("Bad loss")
            if arm in ("full16", "full256"):
                sign = 1 if arm == "full16" else -1
                endpoints.append(sign * loss.blend3)
            for group in ["all", "rc2", "extra"]:
                selected = loss if group == "all" else loss[p.group == group]
                day = selected.groupby([p.date, p.venue]).mean().reset_index()
                if len(day) != 244:
                    raise ValueError("Missing venue-date")
                frames.append(day.assign(arm=arm, draw=draw, group=group))
    reference["gain"] = sum(endpoints) / len(DRAWS)
    reference["impact"] = (
        reference.gain
        / reference.groupby(["date", "venue"]).fam.transform("size")
        / 244
    )
    impact = (
        reference.groupby(["fam", "group"]).impact.sum().sort_values(ascending=False)
    )
    impact.to_csv(root / "impact.csv")
    remaining = reference[~reference.fam.isin(impact.head(3).index.get_level_values(0))]
    gains = remaining.groupby(["date", "venue"]).gain.mean().groupby(level=0).mean()
    print("Excluding top three contributors", gains.mean(), interval(gains))
    a = pd.concat(frames)
    a.to_csv(root / "daily_loss.csv", index=False)
    a.groupby(["group", "arm", "venue"])[MODELS].mean().to_csv(root / "venue.csv")
    a.groupby(["group", "arm", "draw"])[MODELS].mean().to_csv(root / "draw.csv")
    daily = a[a.group == "all"].groupby(["arm", "date"])[MODELS].mean()
    result = daily.groupby(level=0).mean().loc[ARMS]
    result.to_csv(root / "scores.csv")
    print(result.round(5).to_string())
    diffs = {}
    for arm, base in [
        ("full256", "full16"),
        ("full256", "full64"),
        ("equal256", "full64"),
    ]:
        gap = daily.loc[arm] - daily.loc[base]
        for model in MODELS:
            diffs[f"{arm}-{base}/{model}"] = gap[model]
        diffs[f"{arm}-{base}/single-joint"] = gap.single - gap.joint
    for arm in ARMS:
        d = daily.loc[arm]
        diffs[arm + "/single-joint"] = d.single - d.joint
        diffs[arm + "/blend3-fixed20"] = d.blend3 - d.fixed20
    ci = pd.DataFrame(
        {k: [v.mean(), *interval(v)] for k, v in diffs.items()},
        index=["delta", "lo", "hi"],
    ).T
    ci.to_csv(root / "intervals.csv")
    print(ci.round(5).to_string())


if __name__ == "__main__":
    score(Path(sys.argv[1]))
