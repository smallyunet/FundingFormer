"""P12: reconstruct covered 2026 contract-days from the local P1 snapshot."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from study import VENUES, FIELDS, digest, panel

START = pd.Timestamp("2025-12-25")
DAY = 86400000
RAW = "0dda64fe09cdf55da5a8cdf5ae195afe2f65a7d7d8c1e2d3443eed35639d5194"


def audit(root, out):
    files = [root / "P1" / name for name in ("raw.gz", "catalog.csv", "days.npz")]
    files.append(root / "P4/families.json")
    hashes = {p.name: digest(p) for p in files}
    if hashes["raw.gz"] != RAW:
        raise ValueError("Unexpected P1 snapshot")
    out.mkdir(parents=True)
    (out / "sources.json").write_text(json.dumps(hashes, indent=2))
    m = pd.read_csv(files[1], keep_default_na=False)
    fresh = json.loads(files[3].read_text())["fresh"].split()
    broad = m[m.broad & m.venue.isin(VENUES)]
    a = broad[broad.core | broad.fam.isin(fresh)].copy()
    z = np.load(files[2])
    ix = a.index
    c, n, r, f = (z[k][ix] for k in ("c", "n", "r", "f"))
    valid = c & ~f & (n > 0)
    a["days"] = valid.sum(1)
    a["conflict_days"] = f.sum(1)
    a["uncovered"] = (~c).sum(1)
    a["covered_empty"] = (c & (n == 0)).sum(1)
    a["windows"] = (
        np.lib.stride_tricks.sliding_window_view(valid, 8, axis=1).all(2).sum(1)
    )
    a.to_csv(out / "contracts.csv", index=False)
    lookup = dict(zip(a.id, range(len(a))))
    sums = np.zeros((*valid.shape, 3))
    counts = np.zeros_like(sums, dtype=int)
    with gzip.open(files[0], "rt") as stream:
        for line in stream:
            if not line.startswith("E\t"):
                continue
            _, key, time, rate = line.split()
            if key in lookup:
                j, h = divmod(int(time) - START.value // 10**6 - 1, DAY)
                if 0 <= j < valid.shape[1]:
                    loc = lookup[key], j, h // (DAY // 3)
                    sums[loc] += float(rate) * 10000
                    counts[loc] += 1
    np.testing.assert_array_equal(counts.sum(2), n)
    np.testing.assert_allclose(sums.sum(2), r, atol=1e-6)
    i, j = np.where(valid)
    frame = a.iloc[i][["venue", "id", "fam"]].reset_index(drop=True)
    frame["date"] = START + pd.to_timedelta(j, unit="D")
    frame[FIELDS] = np.column_stack((sums[i, j].sum(1), sums[i, j], counts[i, j]))
    path = out / "daily.csv.gz"
    frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    b, _ = panel(path)
    g = a.groupby("venue")
    summary = g[
        ["days", "conflict_days", "uncovered", "covered_empty", "windows"]
    ].sum()
    summary["broad"] = broad.groupby("venue").size()
    summary["contracts"] = g.size()
    summary["families"] = g.fam.nunique()
    summary["usable"] = b.groupby("venue").fam.nunique()
    summary["dedup"] = b.groupby("venue").size()
    summary.to_csv(out / "coverage.csv")
    b.groupby(["date", "venue"]).size().unstack(fill_value=0).to_csv(
        out / "calendar.csv"
    )
    print(summary.to_string(), b.fam.nunique(), digest(path))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
