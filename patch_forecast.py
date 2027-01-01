"""Run a rolling adaptive model on seven completed days for a single contract."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
from ablation import restore, fit
from model import save
from study import FIELDS, panel, arrays
from study_data import demo


def forecast(path, weights, mixer="attention"):
    _, x = history(path)
    model = restore(weights, mixer, "adaptive")
    with torch.no_grad():
        result = model(torch.tensor(x, dtype=torch.float32)).item()
    if not np.isfinite(result):
        raise ValueError("Nonfinite forecast")
    return result


def history(path):
    h = pd.read_csv(
        path, keep_default_na=False, dtype={"venue": str, "fam": str, "id": str}
    )
    dates = pd.to_datetime(h.date, format="%Y-%m-%d")
    if (
        len(h) != 7
        or h.id.nunique() != 1
        or not dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    ):
        raise ValueError("Expected one contract, seven consecutive rows oldest first")
    if (
        h[["id", "venue", "fam"]].eq("").any().any()
        or h[["venue", "fam"]].nunique().gt(1).any()
    ):
        raise ValueError("Invalid identity columns")
    x = h[FIELDS].to_numpy(float)
    counts = x[:, 4:]
    if (
        not np.isfinite(x).all()
        or not np.allclose(x[:, 0], x[:, 1:4].sum(1), atol=1e-7, rtol=0)
        or (counts < 0).any()
        or (counts % 1 != 0).any()
        or (counts.sum(1) == 0).any()
        or ((counts == 0) & (x[:, 1:4] != 0)).any()
    ):
        raise ValueError("Invalid funding sums or settlement counts")
    return dates.iloc[-1] + pd.Timedelta(days=1), x[None]


def example(out):
    out.mkdir(parents=True, exist_ok=False)
    data = demo()
    with TemporaryDirectory() as temp:
        path = Path(temp) / "train.csv"
        data[data.date < "2026-10-01"].to_csv(path, index=False)
        b, x = panel(path)
        net = fit(arrays(b, x), "attention", "adaptive", 17, epochs=2)
    save(net, out / "toy.npz")
    data[(data.id == data.id.iloc[0])].tail(7).to_csv(out / "history.csv", index=False)
    return forecast(out / "history.csv", out / "toy.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo").add_argument("out", type=Path)
    cmd = sub.add_parser("predict")
    cmd.add_argument("weights", type=Path)
    cmd.add_argument("history", type=Path)
    cmd.add_argument(
        "--mixer", choices=["attention", "uniform", "flat"], default="attention"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    value = (
        example(args.out)
        if args.command == "demo"
        else forecast(args.history, args.weights, args.mixer)
    )
    print(f"{value:.6f} bp")
