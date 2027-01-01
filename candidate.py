"""Build and verify a fixed P9 cross-family candidate bundle."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from ablation import fit, restore, SEEDS
from combination import anchors, combine, boost
from model import save
from study import panel, match, arrays, digest, tree_features, tree, VENUES
from patch_forecast import history

DATA = "a663d791a6c60cf4b0bf638e41a842a6874b89477842030c7c21985f6d4f129a"
MARKETS = VENUES[:2]


def groups():
    spec = json.loads(Path(__file__).with_name("original.json").read_text())
    a, b = spec["external_train"].split(), spec["external_test"].split()
    if len(set(a) | set(b)) != 48 or len(a) != 24 or len(b) != 24:
        raise ValueError("Family split")
    return {"A": a, "B": b}


def build(data, out):
    if digest(data) != DATA:
        raise ValueError("Unexpected P6 snapshot")
    b, x = panel(data)
    out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for tag, coins in groups().items():
        tr = b[b.fam.isin(coins) & b.date.between("2026-09-01", "2026-12-31")]
        for venue, frame in zip(MARKETS, match(tr, MARKETS[0], 17)):
            if (
                set(frame.fam) != set(coins)
                or not frame.venue.eq(venue).all()
                or frame.date.nunique() != 122
            ):
                raise ValueError("Training coverage")
            folder = out / (tag + "-" + venue)
            folder.mkdir()
            data_xy = arrays(frame, x)
            u, y = data_xy
            joint = boost(tree_features(u, "intraday"), anchors(u), y, 6)
            joint.save_model(str(folder / "joint.txt"))
            _, _, direct = next(tree(data_xy, u[:8], 6, [160]))
            direct.booster_.save_model(str(folder / "direct.txt"))
            for seed in SEEDS:
                net = fit(data_xy, "attention", "adaptive", seed)
                path = folder / f"net{seed}.npz"
                save(net, path)
                with torch.no_grad():
                    t = torch.tensor(u[:32], dtype=torch.float32)
                    torch.testing.assert_close(
                        net(t), restore(path, "attention", "adaptive")(t)
                    )
            rows[folder.name] = len(frame)
            print(folder.name, len(frame), flush=True)
    manifest = dict(
        version="0.1.0-rc1",
        families=groups(),
        rows=rows,
        data=DATA,
        files={str(f.relative_to(out)): digest(f) for f in sorted(out.glob("*/*"))},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify(out):
    meta = json.loads((out / "manifest.json").read_text())
    files = {
        f"{tag}-{v}/{name}"
        for tag in groups()
        for v in MARKETS
        for name in ["joint.txt", "direct.txt", *[f"net{s}.npz" for s in SEEDS]]
    }
    if (
        meta["families"] != groups()
        or meta["data"] != DATA
        or set(meta["files"]) != files
        or any(digest(out / f) != h for f, h in meta["files"].items())
    ):
        raise ValueError("Unexpected candidate contents")


@torch.no_grad()
def predict(out, venue, fam, x, cache=None):
    if cache is None:
        verify(out)
        cache = {}
    if venue not in MARKETS or x.shape != (1, 7, 7) or not np.isfinite(x).all():
        raise ValueError("Contract or history")
    eligible = [k for k, v in groups().items() if fam not in v]
    if len(eligible) != 1:
        raise ValueError("Outside frozen universe")
    result = {}
    t = torch.as_tensor(x, dtype=torch.float32)
    f = tree_features(x, "intraday")
    for v in MARKETS:
        folder = out / (eligible[0] + "-" + v)
        if folder not in cache:
            cache[folder] = (
                [
                    restore(folder / f"net{s}.npz", "attention", "adaptive")
                    for s in SEEDS
                ],
                *[
                    lgb.Booster(model_file=str(folder / (m + ".txt")))
                    for m in ["joint", "direct"]
                ],
            )
        nets, joint, direct = cache[folder]
        raw = joint.predict(f, raw_score=True, num_threads=1)
        pred = dict(
            joint=float(combine(anchors(x), raw)[0][0]),
            direct=float(direct.predict(f, num_threads=1)[0]),
            last=float(x[0, -1, 0]),
        )
        pred.update({f"net{s}": model(t).item() for s, model in zip(SEEDS, nets)})
        if not np.isfinite(list(pred.values())).all():
            raise ValueError("Nonfinite output")
        pred["blend17"] = (pred["joint"] + pred["net17"]) / 2
        result["S" if v == venue else "X"] = pred
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p = sub.add_parser("predict")
    p.add_argument("out", type=Path)
    p.add_argument("csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "build":
        build(args.data, args.out)
    else:
        date, x = history(args.csv)
        h = pd.read_csv(args.csv, keep_default_na=False).iloc[0]
        print(
            json.dumps(
                dict(
                    day=str(date.date()),
                    unit="bp",
                    predictions=predict(args.out, h.venue, h.fam, x),
                ),
                indent=2,
            )
        )
