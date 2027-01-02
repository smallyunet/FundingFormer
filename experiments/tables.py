"""Rebuild Tables 12–15 and selected paired contrasts from daily totals."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent


def read(stage):
    a = pd.read_csv(root / "results" / f"{stage}_daily.csv")
    screen = stage == "lookback"
    expected = pd.date_range("2026-07-01", "2026-12-31")
    if screen:
        expected = (
            pd.date_range("2023-11-01", "2026-12-31")
            .to_series()
            .loc[lambda x: x.dt.month >= 11]
        )
    assert list(a.date) == list(pd.DatetimeIndex(expected).strftime("%Y-%m-%d"))
    assert a.targets.sum() == (22573 if screen else 16353) and (a.targets > 0).all()
    a = a.set_index("date")
    assert np.isfinite(a.values).all() and (a.values >= 0).all()
    return a


l, h, w, t = [read(x) for x in ("lookback", "history", "width", "tokens")]
assert h.targets.equals(w.targets) and w.targets.equals(t.targets)


def mae(a, k):
    return a[k].sum() / a.targets.sum()


def compare(a, i, j):
    rng = np.random.default_rng(17)
    sims = np.zeros((10000, 2))
    for _, group in a.groupby(a.index.str[:4]):
        values = np.column_stack((group[i] - group[j], group.targets))
        n = len(group)
        starts = rng.integers(n, size=(len(sims), (n + 13) // 14))
        for k in range(0, n, 14):
            sims += values[
                (starts[:, k // 14, None] + np.arange(min(14, n - k))) % n
            ].sum(1)
    delta = mae(a, i) - mae(a, j)
    print(
        i,
        j,
        round(delta, 6),
        np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975]).round(6),
    )


def fmt(x):
    return "--" if x is None else f"{x:.5f}"


def macro(name, rows):
    return (
        "\\newcommand{\\"
        + name
        + "}{%\n"
        + "\n".join(
            " & ".join([label] + [fmt(x) for x in vals]) + r"\\" for label, vals in rows
        )
        + "\n}\n"
    )


months = (4, 12, 24, 36)
s = macro(
    "ContextRows",
    [
        (
            str(n),
            [
                mae(l, f"seed17_{n}"),
                mae(l, f"tree{n}"),
                mae(l, f"mean{n}_single") if n <= 30 else None,
                mae(l, f"mean{n}") if n <= 30 else None,
            ],
        )
        for n in (7, 14, 30, 60, 90, 180)
    ],
)
s += macro(
    "HistoryRows",
    [
        (str(m), [mae(h, f"pred{m}_single"), mae(h, f"pred{m}"), mae(h, f"early{m}")])
        for m in months
    ],
)
rows = [("Joint LightGBM", [mae(w, f"w0m{m}") for m in months])]
for suffix, tag in [("_single", "individual"), ("", "ensemble")]:
    for dim, label in zip([32, 80, 176, 248], ["18K", "100K", "500K", "1M"]):
        rows.append(
            (label + " " + tag, [mae(w, f"w{dim}m{m}{suffix}") for m in months])
        )
s += macro("CapacityRows", rows)
s += macro(
    "ResolutionRows",
    [
        (
            f"{n} days & {k} h & {n * 24 // k}",
            [
                mae(t, f"mean{n}h{k}_single"),
                mae(t, f"mean{n}h{k}"),
                mae(t, f"tree{n}h{min(8, k)}"),
            ],
        )
        for n in (14, 30, 90)
        for k in (24, 8, 1)
    ],
)
for a, i, j in [
    (l, "mean14", "mean7"),
    (l, "mean14_single", "mean7_single"),
    (h, "pred24", "pred4"),
    (h, "pred36", "pred24"),
    (w, "w32m36", "w0m36"),
    (w, "w248m36", "w32m36"),
]:
    compare(a, i, j)
for n in (14, 30, 90):
    compare(t, f"mean{n}h1", f"mean{n}h8")
    for k in (1, 8):
        compare(t, f"mean{n}h{k}", f"mean{n}h24")
path = root / "supplement.tex"
if "--write" in sys.argv:
    path.write_text(s)
assert path.read_text() == s
print("Verified all four supplementary tables.")
