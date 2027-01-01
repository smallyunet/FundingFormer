"""Forecast a single 24-hour funding total in bp."""

import argparse
import numpy as np
from model import load, predict, SIZES

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["mlp", *SIZES])
    p.add_argument("weights")
    p.add_argument("history", type=float, nargs=7, help="Daily bp, oldest first")
    a = p.parse_args()
    if not np.isfinite(a.history).all():
        p.error("Require seven finite values")
    print(f"{predict(load(a.model, a.weights), np.array([a.history]))[0]:.6f} bp")
