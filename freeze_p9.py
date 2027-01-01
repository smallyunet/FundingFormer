"""Snapshot the P9 runtime next to a verified weights directory."""

import json
import shutil
from pathlib import Path

from candidate import verify
from prospective import LOCK, WEIGHTS, digest

MODULES = """candidate ablation combination model study patch_forecast study_data
regimes architectures panel settlements prospective score_p9""".split()


def freeze():
    verify(WEIGHTS)
    source = Path(__file__).resolve().parent
    snapshot = Path("runtime")
    snapshot.mkdir()
    for name in [
        "P9.md",
        "original.json",
        "p9-requirements.txt",
        *[m + ".py" for m in MODULES],
    ]:
        shutil.copyfile(source / name, snapshot / name)
    with LOCK.open("x") as f:
        files = sorted([*snapshot.iterdir(), *WEIGHTS.rglob("*")])
        json.dump({str(p): digest(p) for p in files if p.is_file()}, f, indent=2)
        f.write("\n")
    print(digest(LOCK))


if __name__ == "__main__":
    freeze()
