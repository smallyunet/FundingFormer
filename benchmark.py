"""Train on matched source panels and score the next calendar holdout."""

import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from lightgbm import LGBMRegressor
from panel import FEATURES, split, windows, match, synthetic
from model import fit, predict, save, load, SIZES


def dar(x, y):
    # Gaussian conditional likelihood of a pooled double AR(1).
    scale = max(np.std(y), 1e-6)
    u = x / scale

    def nll(par):
        a, b, w, h = par
        var = w + h * u * u
        return np.mean(np.log(var) + (y / scale - a - b * u) ** 2 / var)

    result = minimize(
        nll,
        [0, 0.5, 0.1, 0.2],
        bounds=[(None, None), (None, None), (1e-7, None), (0, None)],
        method="L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[0] * scale, result.x[1]


def baselines(x, y, t, seed):
    mu = x.mean(0)
    sd = x.std(0).clip(1e-6)
    u = (x - mu) / sd
    beta = np.linalg.solve(u.T @ u + np.eye(7) * len(y) * 0.01, u.T @ (y - y.mean()))
    a, b = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x[:, -1]]), y, rcond=None)[
        0
    ]
    intercept, phi = dar(x[:, -1], y)
    tree = LGBMRegressor(
        objective="regression_l1",
        n_estimators=80,
        num_leaves=15,
        learning_rate=0.05,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )
    tree.fit(x, y)
    return dict(
        zero=np.zeros(len(t)),
        last=t[:, -1],
        median=np.median(t, axis=1),
        mean=t.mean(1),
        ema=t @ (0.7 ** np.arange(6, -1, -1)) / (0.7 ** np.arange(7)).sum(),
        capped=t[:, -1].clip(*np.quantile(y, [0.05, 0.95])),
        ar1=a + b * t[:, -1],
        dar1=intercept + phi * t[:, -1],
        ridge=y.mean() + (t - mu) / sd @ beta,
        lightgbm=tree.predict(t),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--venues", nargs="+")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--models", nargs="*", default=["nano"], choices=["mlp", *SIZES])
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--train-end", default="2026-10-01")
    p.add_argument("--valid-end", default="2026-11-01")
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    torch.set_num_threads(3)
    data = (
        pd.read_csv(
            args.data,
            keep_default_na=False,
            dtype={"venue": str, "id": str, "fam": str},
        )
        if args.data
        else synthetic()
    )
    train, val = split(windows(data), args.train_end, args.valid_end)
    args.out.mkdir(parents=True, exist_ok=False)
    log = vars(args).copy()
    log.update(
        torch=torch.__version__,
        data_hash=hashlib.sha256(args.data.read_bytes()).hexdigest()
        if args.data
        else "synthetic",
    )
    (args.out / "config.json").write_text(json.dumps(log, default=str, indent=2))
    scores = []
    for venue in args.venues or sorted(val.venue.unique()):
        if not venue.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid venue")
        test = val[val.venue == venue]
        if test.empty:
            raise ValueError("No validation data for " + venue)
        t = test[FEATURES].to_numpy(float)
        for source, frame in zip(["S", "X"], match(train, venue, args.seed)):
            run = args.out / f"{venue}-{source}"
            run.mkdir()
            frame[["venue", "id", "fam", "date"]].to_csv(
                run / "training.csv.gz", index=False
            )
            x = frame[FEATURES].to_numpy(float)
            y = frame.bp.to_numpy(float)
            outputs = baselines(x, y, t, args.seed)
            pred = test[["date", "fam", "id", "bp"]].copy()
            print(venue, source, len(x), len(t), flush=True)
            for name in [*outputs, *args.models]:
                count = 0
                start = time.monotonic()
                if name in args.models:
                    model = fit(name, x, y, args.device, args.seed, args.epochs)
                    count = sum(p.numel() for p in model.parameters())
                    file = run / f"{name}.npz"
                    save(model, file)
                    outputs[name] = predict(model, t)
                    np.testing.assert_allclose(
                        predict(load(name, file), t), outputs[name], atol=1e-5
                    )
                pred[name] = outputs[name]
                if not np.isfinite(outputs[name]).all():
                    raise ValueError("Invalid prediction")
                err = (pred.bp - pred[name]).abs()
                mae = err.groupby(pred.date).mean().mean()
                scores.append(
                    dict(
                        venue=venue,
                        source=source,
                        model=name,
                        parameters=count,
                        train=len(frame),
                        families=frame.fam.nunique(),
                        validation=len(test),
                        mae_bp=mae,
                        neural_seconds=time.monotonic() - start if count else None,
                    )
                )
                if count:
                    print(name, count, round(mae, 4), flush=True)
            pred.to_csv(run / "predictions.csv.gz", index=False)
            pd.DataFrame(scores).to_csv(args.out / "scores.csv", index=False)
    print(
        pd.DataFrame(scores).pivot_table(
            index="model", columns="source", values="mae_bp"
        )
    )


if __name__ == "__main__":
    main()
