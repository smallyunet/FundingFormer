"""Convert complete fold archives into public daily absolute loss totals."""

from pathlib import Path
import sys
import pandas as pd, numpy as np

root = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True, parents=True)


def collect(stage, cols):
    data = {}
    reference = None
    expected = 8 if stage == "lookback" else 6
    for name, pattern, field, seeds in cols:
        predictions = []
        for s in seeds:
            files = sorted((root / stage).glob(pattern.format(s)))
            assert len(files) == expected, (name, files)
            q = (
                pd.concat([pd.read_csv(f, keep_default_na=False) for f in files])
                .set_index("row")
                .sort_index()
            )
            assert q.index.is_unique and np.isfinite(q[field]).all()
            checks = q[["date", "fam", "venue", "bp"]]
            if reference is None:
                reference = checks
            pd.testing.assert_frame_equal(reference, checks, check_exact=True)
            predictions.append(q[field])
        data[name] = abs(sum(predictions) / len(predictions) - q.bp)
        if len(seeds) > 1:
            data[name + "_single"] = sum(abs(p - q.bp) for p in predictions) / len(
                seeds
            )
    daily = pd.DataFrame(data).groupby(reference.date).sum()
    daily.insert(0, "targets", reference.groupby("date").size())
    assert (len(daily), daily.targets.sum()) == (
        (244, 22573) if expected == 8 else (184, 16353)
    )
    daily.to_csv(dest / (stage + "_daily.csv"))


seeds = [17, 29, 43]
cols = []
for n in (7, 14, 30, 60, 90, 180):
    for key, ss in [("tree", [0]), ("seed17_", [17]), ("mean", seeds)]:
        if n <= 30 or key != "mean":
            cols.append(
                (key + str(n), "202[3-6][AB]-{}-" + str(n) + ".csv.gz", "pred", ss)
            )
collect("lookback", cols)
collect(
    "history",
    [
        (k + str(m), "fold-??-?-" + str(m) + "-{}.csv.gz", k, seeds)
        for m in (4, 12, 24, 36)
        for k in ("pred", "early")
    ],
)
collect(
    "width",
    [
        (
            f"w{w}m{m}",
            (f"w{w}-" if w else "") + "fold-??-?-" + str(m) + "-{}.csv.gz",
            "pred",
            seeds if w else [0],
        )
        for w in (0, 32, 80, 176, 248)
        for m in (4, 12, 24, 36)
    ],
)
collect(
    "tokens",
    [
        (f"{k}{n}h{h}", f"out-{n}-{h}-" + "{}-*.csv.gz", "pred", ss)
        for n in (14, 30, 90)
        for h in (1, 8, 24)
        for k, ss in [("tree", [0]), ("mean", seeds)]
        if h != 24 or k == "mean"
    ],
)
