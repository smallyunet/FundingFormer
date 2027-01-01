"""Construct and fit the time-and-family holdouts in HISTORICAL.md."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from historical_fetch import SPEC, parse, LO, HI
from random_panels import predict
from rolling import label
from study import panel, arrays, digest

HOUR = 3600000
GROUPS = {k: v.split() for k, v in SPEC.items()}
TRAIN = GROUPS["train"]
NEW = GROUPS["new"]
TEST = NEW + GROUPS["control"]
KEY = ["fam", "date"]
SOURCES = ["binance", "bybit"]
END = pd.Timestamp("2022-12-24")
DATES = pd.date_range("2020-05-01", "2022-11-01", freq="2MS")
if len(set(TRAIN + TEST)) != 80:
    raise ValueError("Duplicate tickers")


def events(root, v, c):
    api = root / v / c
    archive = root / "monthly" / c
    a = []
    if (api / "done").exists():
        for f in sorted(api.glob("*.json.gz")):
            with gzip.open(f) as z:
                a += parse(v, c, json.load(z)["data"])
        if len(a) != int((api / "done").read_text()):
            raise ValueError("Bad row count")
    if v == "binance" and (archive / "done").exists():
        files = sorted(archive.glob("*.zip"))
        if len(files) != int((archive / "done").read_text()):
            raise ValueError("Missing ZIP")
        b = []
        for f in files:
            with zipfile.ZipFile(f) as z:
                for line in csv.DictReader(
                    io.StringIO(z.read(f.stem + ".csv").decode())
                ):
                    t = int(line["calc_time"])
                    if LO <= t <= HI:
                        b.append((t, float(line["last_funding_rate"])))
        if a:

            def canon(rows):
                return sorted((round(t / HOUR), r) for t, r in rows)

            if canon(a) != canon(b):
                raise ValueError("Monthly and API mismatch " + c)
            return a, "cross-checked"
        return b, "monthly" if b else "no archive"
    if (api / "done").exists():
        return a, "api" if a else "empty"
    files = sorted(api.glob("*.json.gz"))
    if files:
        with gzip.open(files[-1]) as z:
            obj = json.load(z)["data"]
            reason = obj.get("retMsg", obj.get("msg", ""))
            if "Symbol Invalid" in reason or "contract does not exist" in reason:
                return [], reason
    raise ValueError(f"Unresolved retrieval {v} {c}")


def reduce_events(rows, v, c):
    # Preserve off-grid observations so the whole affected day fails.
    shifted = 4 if v == "kucoin" else 0
    byday = {}
    seen = set()
    for t, r in sorted(rows):
        if not np.isfinite(r) or not LO <= t <= HI:
            raise ValueError("Invalid settlement")
        h = round(t / HOUR)
        tick = (h if abs(t - h * HOUR) <= 60000 else t / HOUR) - shifted
        if tick in seen:
            raise ValueError(f"Duplicate {v} {c} {tick}")
        seen.add(tick)
        day = int(np.ceil(tick / 24) - 1)
        byday.setdefault(day, []).append((tick - 24 * day, r))
    out = []
    for day, ev in sorted(byday.items()):
        n = len(ev)
        if n not in (3, 4, 6, 8, 12, 24) or day * 24 not in seen:
            continue
        if [h for h, r in ev] != list(range(24 // n, 25, 24 // n)):
            continue
        if v == "deribit" and n != 24:
            continue
        k = [(int(h) - 1) // 8 for h, r in ev]
        val = np.array([r * 1e4 for h, r in ev])
        out.append(
            [
                v,
                v + "-" + c,
                c,
                pd.Timestamp(day, unit="D"),
                val.sum(),
                *np.bincount(k, val, minlength=3),
                *np.bincount(k, minlength=3),
            ]
        )
    return out


def prepare(root, out):
    audit = []
    rows = []
    for v in SOURCES + ["kucoin", "deribit"]:
        names = (
            GROUPS["deribit"]
            if v == "deribit"
            else (TRAIN + TEST if v in SOURCES else TEST)
        )
        for c in names:
            e, status = events(root, v, c)
            r = reduce_events(e, v, c)
            rows += r
            audit.append(
                dict(
                    venue=v,
                    fam=c,
                    group="train" if c in TRAIN else "new" if c in NEW else "control",
                    status=status,
                    events=len(e),
                    days=len(r),
                    first=r[0][3] if r else None,
                    last=r[-1][3] if r else None,
                )
            )
    a = pd.DataFrame(
        rows,
        columns=[
            "venue",
            "id",
            "fam",
            "date",
            "bp",
            "r0",
            "r1",
            "r2",
            "n0",
            "n1",
            "n2",
        ],
    )
    if not a.date.between("2020-01-01", "2022-12-31").all():
        raise ValueError("Date range")
    out.mkdir(exist_ok=False)
    a.to_csv(
        out / "daily.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    coverage = pd.DataFrame(audit)
    coverage.to_csv(out / "inventory.csv", index=False)
    print(coverage.groupby(["venue", "group"])[["events", "days"]].sum())
    print(coverage[coverage.days > 0].groupby(["venue", "group"]).size())
    print("data", digest(out / "daily.csv.gz"))


def folds(b):
    for date in DATES:
        start = date - pd.DateOffset(months=4)
        end = min(END, date + pd.DateOffset(months=2))
        tr = b[b.fam.isin(TRAIN) & b.date.between(start, date, inclusive="left")]
        te = b[b.fam.isin(TEST) & b.date.between(date, end, inclusive="left")]
        frames = [tr[tr.venue == v].sort_values(KEY) for v in SOURCES]
        keys = frames[0][KEY].merge(frames[1][KEY], on=KEY, validate="one_to_one")
        for group, sets in [
            (
                "matched",
                [keys.merge(frame, on=KEY, validate="one_to_one") for frame in frames],
            ),
            ("long", [frames[0]]),
        ]:
            if not all(
                frame[KEY]
                .reset_index(drop=True)
                .equals(sets[0][KEY].reset_index(drop=True))
                for frame in sets
            ):
                raise ValueError("Pairing")
            yield group, date, sets, te


def fit(data, out, worker, workers):
    torch.set_num_threads(1)
    b, x = panel(data)
    if not 0 <= worker < workers:
        raise ValueError("worker index")
    out.mkdir(exist_ok=True, parents=True)
    for i, (group, date, sets, te) in enumerate(folds(b)):
        if (i // 2) % workers != worker:
            continue
        name = group + "-" + date.strftime("%Y-%m")
        meta = out / (name + ".json")
        dest = out / (name + ".csv.gz")
        n = len(sets[0])
        nf = sets[0].fam.nunique()
        spec = dict(
            group=group,
            month=str(date.date()),
            rows=n,
            families=nf,
            targets=len(te),
            data=digest(data),
            code=digest(__file__),
            keys=hashlib.sha256(sets[0][KEY].to_csv(index=False).encode()).hexdigest(),
        )
        if meta.exists():
            prior = json.loads(meta.read_text())
            if any(prior[k] != v for k, v in spec.items()) or (
                "sha" in prior and digest(dest) != prior["sha"]
            ):
                raise ValueError("Mismatch")
            continue
        if n >= 300 and nf >= 4:
            u, _ = arrays(te, x)
            q = label(te[["venue", "id", "fam", "date", "bp"]], u)
            predictions = []
            for v, train in zip(SOURCES, sets):
                if (
                    not train.venue.eq(v).all()
                    or train.date.max() >= te.date.min()
                    or set(train.fam) & set(te.fam)
                ):
                    raise ValueError("Leakage")
                pred, _, _ = predict(arrays(train, x), u)
                predictions.append(q.assign(source=v, group=group, **pred))
            pd.concat(predictions).to_csv(dest, index=False)
            spec["sha"] = digest(dest)
        meta.write_text(json.dumps(spec, indent=2))
        print(
            name, n, nf, len(te), "scored" if "sha" in spec else "skipped", flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "fit"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data, args.out)
    else:
        fit(args.data, args.out, args.worker, args.workers)
