"""Run the four supplements in order in an external working directory."""

import argparse, os, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("stage", choices=["prepare", "fit", "score"])
p.add_argument("directory", type=Path)
p.add_argument("panel", type=Path)
args = p.parse_args()
env = dict(
    os.environ,
    FF_PANEL=str(args.panel.resolve()),
    PYTHONPATH=os.pathsep.join([str(root), str(root.parent)]),
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def run(folder, cmd):
    script, *argv = cmd.split()
    wd = args.directory.resolve() / folder
    wd.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(root / folder / (script + ".py")), *argv],
        cwd=wd,
        env=env,
        check=True,
    )


if args.stage == "prepare":
    run("tokens", "recover")
elif args.stage == "fit":
    for cmd in [
        "run 4 17 7,14,30,60,90,180",
        "run 2 29,43 7,14,30",
        "run 1 0 7,14,30,60,90,180",
        "check",
    ]:
        run("lookback", cmd)
    run("history", "study_history")
    for cmd in ["trees", "engine", "run"]:
        run("width", cmd)
    for cmd in ["data", "run", "daily"]:
        run("tokens", cmd)
else:
    for folder, commands in [
        ("lookback", ["score", "ensemble"]),
        ("history", ["paired"]),
        ("width", ["audit", "assets", "chart"]),
        ("tokens", ["score", "chart"]),
    ]:
        for cmd in commands:
            run(folder, cmd)
