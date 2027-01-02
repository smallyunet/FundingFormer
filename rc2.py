"""FundingFormer 0.1.0-rc2. Run the Lite trees alone or include the RC1 ensemble."""

import argparse
import csv
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
VERSION = "0.1.0-rc2"
VENUES = ("binance", "bybit")
FIELDS = ("bp", "r0", "r1", "r2", "n0", "n1", "n2")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not {
            "venue",
            "fam",
            "id",
            "date",
            *FIELDS,
        }.issubset(names):
            raise ValueError("Invalid history header")
        rows = list(reader)
    if len(rows) != 7 or any(None in row or None in row.values() for row in rows):
        raise ValueError("Expected seven complete daily rows")
    venue, fam, contract = identity = tuple(
        rows[0][key] for key in ("venue", "fam", "id")
    )
    dates = [date.fromisoformat(r["date"]) for r in rows]
    if venue not in VENUES or not contract.strip() or not fam:
        raise ValueError("Invalid venue or contract")
    for i, r in enumerate(rows):
        if (r["venue"], r["fam"], r["id"]) != identity or r["date"] != (
            dates[0] + timedelta(days=i)
        ).isoformat():
            raise ValueError("Expected consecutive UTC dates on one contract")
    x = np.array([[float(r[k]) for k in FIELDS] for r in rows])
    counts = x[:, 4:]
    if (
        not np.isfinite(x).all()
        or (counts < 0).any()
        or (counts % 1 != 0).any()
        or (counts.sum(1) == 0).any()
        or ((counts == 0) & (x[:, 1:4] != 0)).any()
        or not np.allclose(x[:, 0], x[:, 1:4].sum(1), rtol=0, atol=1e-7)
    ):
        raise ValueError("Invalid funding totals or counts")
    return str(dates[-1] + timedelta(days=1)), venue, fam, x[None]


def stages(x, info, file):
    """NumPy implementation of the P10 and P11 inputs, independent of PyTorch."""
    d = x[:, :, 0]
    sd = d.std(1)
    last = 3 * x[:, -1, 3]
    a = np.column_stack([d[:, -1], np.median(d, 1), d.mean(1), last, np.zeros(len(d))])
    features = np.column_stack(
        [
            x.reshape(len(x), -1),
            a[:, 1:3],
            sd,
            np.diff(d, axis=1),
            np.diff(x[:, :, 1:4].reshape(len(x), -1), axis=1),
        ]
    )
    if hashlib.sha256(file.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"Checksum mismatch for {file.name}")
    tree = lgb.Booster(model_file=str(file))
    if tree.current_iteration() != 160 or tree.num_feature() != 78:
        raise ValueError("Unexpected booster shape")
    base = a @ np.array(info["static"])
    parts = [
        base + tree.predict(features, num_iteration=n, raw_score=True, num_threads=1)
        for n in (20, 80, 160)
    ]
    p = np.column_stack([base, *parts])
    state = 2 * np.searchsorted([1.0, 5.0], sd, side="right") + (
        abs(d[:, -1] - last) > np.maximum(1.0, sd)
    )
    w = np.array([s["weights"] for s in info["states"]])[state]
    return p, state, (p * w).sum(1)


def forecast(csv_path, root=HERE, *, lite=False):
    """Run a local bundle. S uses the target venue, X uses the other source."""
    root = Path(root)
    raw = (root / "rc2.json").read_bytes()
    expected = (HERE / "rc2.sha256").read_text().split()[0]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected RC2 manifest")
    meta = json.loads(raw)
    day, venue, fam, x = read_csv(csv_path)
    sources = [tag for tag, coins in meta["groups"].items() if fam not in coins]
    if len(sources) != 1 or meta["version"] != VERSION:
        raise ValueError("Unsupported ticker or release")
    predictions = {"S": {}, "X": {}}
    if not lite:
        from example import forecast as rc1

        original = rc1(csv_path, root / "weights")
        if original["day"] != day:
            raise ValueError("Inconsistent input dates")
        predictions = original["predictions"]
    for v in VENUES:
        key = f"{sources[0]}-{v}"
        result = predictions["S" if v == venue else "X"]
        p, state, adaptive = stages(x, meta["fits"][key], root / f"rc2-{key}.txt")
        result.update(zip(meta["stages"], p[0].tolist()))
        result.update(state=int(state[0]), adaptive=float(adaptive[0]))
        if not lite:
            result["net3"] = sum(result[f"net{s}"] for s in (17, 29, 43)) / 3
            result["blend3"] = (result["net3"] + result["joint"]) / 2
        if not np.isfinite(list(result.values())).all():
            raise ValueError("Nonfinite prediction")
    return dict(version=VERSION, day=day, unit="bp", predictions=predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", type=Path, default=HERE / "examples/example.csv"
    )
    parser.add_argument("--root", type=Path, default=HERE, help="Extracted RC2 bundle")
    parser.add_argument(
        "--lite", action="store_true", help="Only run static and residual models"
    )
    args = parser.parse_args()
    if not args.lite:
        import torch

        torch.set_num_threads(1)
    print(
        json.dumps(
            forecast(args.csv, args.root, lite=args.lite), indent=2, allow_nan=False
        )
    )
