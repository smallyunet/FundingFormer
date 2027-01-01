"""Refit selected models before opening the separate test panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import Booster

from architectures import build, forward
from model import save
from study import (
    CONFIGS,
    TREES,
    VENUES,
    arrays,
    digest,
    match,
    neural,
    panel,
    training,
    tree,
    tree_features,
)


def verify_lock(dev, lock):
    spec = json.loads(lock.read_text())
    if digest(dev) != spec["dev"]:
        raise ValueError("Development file changed")
    for filename, expected in spec["checksums"].items():
        if digest(Path(__file__).with_name(filename)) != expected:
            raise ValueError(f"Code changed: {filename}")
    return spec


def refit(dev, lock, out):
    spec = verify_lock(dev, lock)
    train, val, x = training(dev)
    out.mkdir(parents=True, exist_ok=False)
    t, n = spec["tree"], spec["net"]
    for venue in VENUES:
        test = val[val.venue == venue]
        u, y = arrays(test, x)
        for seed in spec["seeds"]:
            for source, frame in zip("SX", match(train, venue, seed)):
                # S and its trees have identical data for every seed, but NN initializations differ.
                data = arrays(frame, x)
                path = out / f"{venue}-{source}-{seed}"
                path.mkdir()
                frame[["id", "fam", "venue", "date"]].to_csv(
                    path / "training.csv.gz", index=False
                )
                _, tp, booster = next(tree(data, u, t["cfg"], [t["step"]]))
                booster.booster_.save_model(str(path / "tree.txt"))
                _, npred, net = next(
                    neural(data, u, n["cfg"], [n["step"]], seed, spec["device"])
                )
                save(net.cpu(), path / "net.npz")
                probe = forecast(spec, path, u)
                np.testing.assert_allclose(probe[0], tp, atol=1e-6)
                np.testing.assert_allclose(probe[1], npred, atol=2e-4, rtol=2e-5)
                print(path.name, len(frame), flush=True)
    (out / "ready.json").write_text(
        json.dumps(
            {
                "spec": spec,
                "models": {
                    str(p.relative_to(out)): digest(p) for p in sorted(out.glob("*/*"))
                },
                "evaluation": digest(__file__),
            },
            indent=2,
        )
    )


@torch.no_grad()
def forecast(spec, path, x):
    form = TREES[spec["tree"]["cfg"]][0]
    kind = CONFIGS[spec["net"]["cfg"]][0]
    booster = Booster(model_file=str(path / "tree.txt"))
    net = build(kind)
    with np.load(path / "net.npz", allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    net.eval()
    y = forward(net, kind, torch.tensor(x, dtype=torch.float32)).numpy()
    return booster.predict(tree_features(x, form), num_threads=2), y


def losses(pred):
    # Average scalar losses over families, then sources, seeds and venues per date.
    cols = ["tree", "net", "last"]
    if not np.isfinite(pred[cols + ["bp"]]).all().all():
        raise ValueError("Invalid forecast")
    if pred.duplicated(["venue", "date", "fam", "source", "seed"]).any():
        raise ValueError("Duplicate forecast")
    if pred.groupby(["venue", "date", "fam"]).size().nunique() != 1:
        raise ValueError("Unpaired forecasts")
    errors = pred[cols].sub(pred.bp, axis=0).abs()
    keys = ["date", "venue", "source", "seed"]
    daily = pd.concat([pred[keys], errors], axis=1).groupby(keys).mean()
    daily["gap"] = daily.net - daily.tree
    return daily


def intervals(daily):
    avg = daily.groupby(level="date").mean()
    if not (np.diff(avg.index) == pd.Timedelta(days=1)).all():
        raise ValueError("Non-contiguous dates")
    if daily.groupby(level="date").size().nunique() != 1:
        raise ValueError("Unbalanced dates")
    gap = avg.gap.to_numpy()
    n = len(avg)
    rows = []
    for block in (3, 7, 14):
        if n < block:
            raise ValueError("Too few dates")
        # Circular blocks give every date the same inclusion probability.
        starts = np.random.default_rng(17).integers(
            n, size=(10000, (n + block - 1) // block)
        )
        indices = (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[
            :, :n
        ] % n
        draws = gap[indices].mean(1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(
            dict(
                block=block,
                net=avg.net.mean(),
                tree=avg.tree.mean(),
                last=avg["last"].mean(),
                delta=gap.mean(),
                low=lo,
                high=hi,
            )
        )
    return pd.DataFrame(rows)


def score(held, models, out):
    ready = json.loads((models / "ready.json").read_text())
    if digest(__file__) != ready["evaluation"]:
        raise ValueError("Evaluation changed")
    for file, expected in ready["models"].items():
        if digest(models / file) != expected:
            raise ValueError("Model files changed")
    spec = ready["spec"]
    data, x = panel(held)
    if (
        not data.fold.isin([8, 9]).all()
        or data.date.min() != pd.Timestamp("2026-11-01")
        or data.date.max() != pd.Timestamp("2026-12-31")
    ):
        raise ValueError("Require reserved test period and families")
    rows = []
    for venue in VENUES:
        b = data[data.venue == venue]
        if b.date.nunique() != 61:
            raise ValueError("Missing target dates")
        u, y = arrays(b, x)
        for src in "SX":
            for seed in spec["seeds"]:
                path = models / f"{venue}-{src}-{seed}"
                tp, npred = forecast(spec, path, u)
                rows.append(
                    b[["venue", "date", "id", "fam", "bp"]].assign(
                        source=src, seed=seed, net=npred, tree=tp, last=u[:, -1, 0]
                    )
                )
    pred = pd.concat(rows, ignore_index=True)
    daily = losses(pred)
    result = intervals(daily)
    out.mkdir(parents=True, exist_ok=False)
    pred.to_csv(out / "predictions.csv.gz", index=False)
    daily.to_csv(out / "daily.csv")
    result.to_csv(out / "result.csv", index=False)
    (out / "inputs.json").write_text(
        json.dumps({"held": digest(held), "ready": digest(models / "ready.json")})
    )
    print(result.to_string(index=False))
    print(daily.groupby(["venue", "source"]).mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for mode, fields in [
        ("fit", ["dev", "lock", "out"]),
        ("score", ["held", "models", "out"]),
    ]:
        cmd = sub.add_parser(mode)
        for field in fields:
            cmd.add_argument(field, type=Path)
    args = vars(parser.parse_args())
    torch.set_num_threads(3)
    stage = args.pop("stage")
    (refit if stage == "fit" else score)(**args)
