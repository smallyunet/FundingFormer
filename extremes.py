"""Retrain matched attention controls against saved rolling forecasts."""

import argparse
import json
from pathlib import Path
import pandas as pd
import torch

from ablation import SEEDS, fit, restore
from model import save
from rolling import windows
from study import arrays, panel, digest, VENUES

KEY = ["date", "venue", "fam", "id"]
MIXERS = ["uniform", "flat"]


def batches(data, folder):
    if digest(data) != json.loads((folder / "inputs.json").read_text())["data"]:
        raise ValueError("Changed rolling panel")
    b, x = panel(data)
    for start, date, end in windows():
        tag = date.strftime("%Y-%m")
        p = pd.read_csv(
            folder / (tag + ".csv.gz"), keep_default_na=False, parse_dates=["date"]
        )
        if (
            not p.date.between(date, end, inclusive="left").all()
            or p.duplicated(KEY + ["source"]).any()
        ):
            raise ValueError("Bad test fold")
        for v in VENUES[:2]:
            old = folder / (tag + "-" + v)
            keys = pd.read_csv(
                old / "keys.csv.gz", keep_default_na=False, parse_dates=["date"]
            )
            if (
                not keys.venue.eq(v).all()
                or not keys.date.between(start, date, inclusive="left").all()
            ):
                raise ValueError("Wrong training source or dates")
            tr = keys.merge(b, on=KEY, how="left", validate="one_to_one")
            te = p[(p.source == "S") == p.venue.eq(v)].merge(
                b[KEY + ["row", "bp"]],
                on=KEY,
                how="left",
                validate="one_to_one",
                suffixes=("", "_check"),
            )
            if (
                set(tr.fam) & set(te.fam)
                or not te.bp.eq(te.bp_check).all()
                or tr.row.isna().any()
            ):
                raise ValueError("Unmatched keys or family overlap")
            yield old, arrays(tr, x), te, arrays(te, x)[0]


def train(data, folder, out):
    out.mkdir(exist_ok=False, parents=True)
    for old, training, te, u in batches(data, folder):
        run = out / old.name
        run.mkdir()
        t = torch.tensor(u, dtype=torch.float32)
        for mixer in MIXERS:
            for seed in SEEDS:
                net = fit(training, mixer, "adaptive", seed)
                file = run / f"{mixer}{seed}.npz"
                save(net, file)
                with torch.no_grad():
                    torch.testing.assert_close(
                        net(t), restore(file, mixer, "adaptive")(t)
                    )
        print(old.name, len(training[1]), len(te), flush=True)
    paths = sorted(out.glob("*/*.npz"))
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                data=digest(data),
                code=digest(__file__),
                models={str(p.relative_to(out)): digest(p) for p in paths},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "folder", "out"]:
        parser.add_argument(key, type=Path)
    torch.set_num_threads(3)
    train(**vars(parser.parse_args()))
