"""P10 offline refits and row-level replay checks. See RESIDUALS.md."""

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from combination import anchors, static
from historical import KEY, SOURCES, folds
from random_panels import splits, windows
from study import VENUES, arrays, digest, match, panel, training, tree_features

ID = ["venue", "fam", "id", "date"]
REF = ["joint", "net17", "net29", "net43"]
SPEC = Path(__file__).with_name("original.json")


def reduced(a, y):
    # Eliminate the latest 8-hour anchor, keeping the simplex constraint.
    def objective(w):
        e = a @ w - y
        s = np.sqrt(e**2 + 0.01)
        return s.mean(), a.T @ (e / s) / len(y)

    fit = minimize(
        objective,
        np.full(4, 0.25),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * 4,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        tol=1e-9,
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def predict(data, u):
    x, y = data
    f, t = [tree_features(v, "intraday") for v in (x, u)]
    a, b = anchors(x), anchors(u)
    w = static(a, y)
    base, off = a @ w, b @ w
    r = y - base
    cols = [0, 1, 2, 4]
    h = reduced(a[:, cols], y)
    result = {
        "convex": off,
        "last": b[:, 0],
        "latest": b[:, 3],
        "equal": b.mean(1),
        "omit": b[:, cols] @ h,
    }

    def tree(key, target, offset=0, train=f, test=t):
        model = lgb.train(
            dict(
                num_leaves=15,
                learning_rate=0.05,
                num_threads=1,
                verbosity=-1,
                seed=17,
                force_col_wise=True,
                metric="None",
                objective="regression_l1",
            ),
            lgb.Dataset(train, label=target),
            num_boost_round=160,
        )
        for n in [20, 80, 160] if key in ("direct", "fixed") else [160]:
            result[key if n == 160 else f"{key}{n}"] = offset + model.predict(
                test, num_iteration=n, raw_score=True, num_threads=1
            )

    tree("direct", y)
    tree("fixed", r, off)
    tree("feature", y, 0, np.column_stack((f, base)), np.column_stack((t, off)))
    for key, train in [
        ("last", a[:, 0]),
        ("latest", a[:, 3]),
        ("equal", a.mean(1)),
        ("omit", a[:, cols] @ h),
    ]:
        tree(key + "_tree", y - train, result[key])
    tree("daily_tree", r, off, x[:, :, 0], u[:, :, 0])
    tree("shuffle", np.random.default_rng(17).permutation(r), off)
    center, scale = f.mean(0), f.std(0).clip(1e-6)
    z = (f - center) / scale
    beta = np.linalg.solve(
        z.T @ z + np.eye(z.shape[1]) * len(y) * 0.01, z.T @ (r - r.mean())
    )
    result["linear"] = off + r.mean() + (t - center) / scale @ beta
    result["cap"] = result["fixed"].clip(y.min(), y.max())
    if not np.isfinite(np.column_stack(list(result.values()))).all():
        raise ValueError("Nonfinite")
    meta = dict(
        n=len(y),
        lo=y.min(),
        hi=y.max(),
        raw_mae=np.mean(abs(y - np.median(y))),
        resid_mae=np.mean(abs(r)),
        weights=w.tolist(),
        omit=h.tolist(),
    )
    return result, meta


def keys(frame):
    return hashlib.sha256(frame[KEY].to_csv(index=False).encode()).hexdigest()


def refit(sets, x, te, u, source, ref=None, archive=None):
    parts = []
    audit = []
    for i, frame in enumerate(sets):
        if (
            frame.date.max() >= te.date.min()
            or set(frame.fam) & set(te.fam)
            or keys(sets[0]) != keys(frame)
            or frame.duplicated(KEY).any()
            or te.duplicated(["venue"] + KEY).any()
        ):
            raise ValueError("Leakage, duplicates or bad match")
        tag = source[i]
        pred, meta = predict(arrays(frame, x), u)
        q = (
            te[ID + ["bp"]]
            .reset_index(drop=True)
            .assign(
                source=tag,
                sd=u[:, :, 0].std(1),
                outside=(pred["convex"] < meta["lo"]) | (pred["convex"] > meta["hi"]),
                **pred,
            )
        )
        meta.update(keys=keys(frame), source=tag)
        if ref is not None:
            p = ref.iloc[i * len(te) : (i + 1) * len(te)].reset_index(drop=True)
            old = archive[tag] if "predictions" in archive else archive
            expected = (
                np.where(q.venue == tag, "S", "X") if "predictions" in archive else tag
            )
            if (
                not frame.venue.eq(tag).all()
                or old["keys"] != keys(frame)
                or not p.source.eq(expected).all()
                or not p[ID].equals(q[ID])
            ):
                raise ValueError("Reference mismatch")
            check = ["bp", "convex", "direct", "fixed"]
            np.testing.assert_allclose(p[check], q[check], atol=1e-6, rtol=0)
            meta["replay_error"] = float((p[check] - q[check]).abs().max().max())
            q[REF] = p[REF]
        audit.append(meta)
        parts.append(q)
    return pd.concat(parts, ignore_index=True), audit


def jobs(root, worker, workers):
    data = root / "P6/daily.csv.gz"
    b, x = panel(data)
    sha = digest(data)
    for j, (tag, train, test) in enumerate(splits(json.loads(SPEC.read_text()))):
        dest = root / "P8/runs" / tag
        lock = json.loads((dest / "split.json").read_text())
        if (lock["train"], lock["test"], lock["data"]) != (train, test, sha):
            raise ValueError("Split mismatch")
        for k, (start, date, end) in enumerate(windows()):
            if (10 * k + j) % workers != worker:
                continue
            tr = b[b.fam.isin(train) & b.date.between(start, date, inclusive="left")]
            te = b[b.fam.isin(test) & b.date.between(date, end, inclusive="left")]
            month = date.strftime("%Y-%m")
            yield (
                tag + "-" + month,
                sha,
                match(tr, "binance", 17),
                x,
                te,
                arrays(te, x)[0],
                SOURCES,
                dest / month,
            )
    data = root / "P9-A/data/daily.csv.gz"
    b, x = panel(data)
    sha = digest(data)
    for k, (group, date, sets, te) in enumerate(folds(b)):
        if k % workers != worker or len(sets[0]) < 300 or sets[0].fam.nunique() < 4:
            continue
        name = group + "-" + date.strftime("%Y-%m")
        yield (
            name,
            sha,
            sets,
            x,
            te,
            arrays(te, x)[0],
            SOURCES[: len(sets)],
            root / "P9-A/fits" / name,
        )


def transfer(root, worker, workers):
    for panel_id, train, test, venues in [
        ("held", "P3/dev", "P3/held", VENUES),
        ("fresh", "P3/dev", "P4/fresh", VENUES),
        ("late", "P4/early", "P4/late", SOURCES),
    ]:
        p, q = [root / (name + ".csv.gz") for name in (train, test)]
        if panel_id == "late":
            tr, x = panel(p)
        else:
            tr, _, x = training(p)
        b, z = panel(q)
        for i, v in enumerate(venues):
            if i % workers != worker:
                continue
            te = b[b.venue == v]
            yield (
                panel_id + "-" + v,
                [digest(p), digest(q)],
                match(tr, v, 17),
                x,
                te,
                arrays(te, z)[0],
                ["S", "X"],
                None,
            )


def run(root, out, worker, workers, extra):
    if not 0 <= worker < workers:
        raise ValueError("Worker")
    out.mkdir(parents=True, exist_ok=True)
    code = {
        name: digest(Path(__file__).with_name(name))
        for name in [
            "residuals.py",
            "combination.py",
            "random_panels.py",
            "historical.py",
            "rolling.py",
            "study.py",
            "panel.py",
            "original.json",
            "archive_a.json",
        ]
    }
    for name, sha, sets, x, te, u, sources, path in (transfer if extra else jobs)(
        root, worker, workers
    ):
        file = out / (name + ".csv.gz")
        log = out / (name + ".json")
        info = dict(data=sha, code=code, targets=len(te))
        ref = archive = None
        if path:
            archive = json.loads(path.with_suffix(".json").read_text())
            csv = path.with_suffix(".csv.gz")
            info["prior"] = digest(csv)
            if (
                info["prior"] != archive.get("sha", archive.get("predictions"))
                or archive.get("data", sha) != sha
            ):
                raise ValueError("Bad archive")
            ref = pd.read_csv(csv, parse_dates=["date"], keep_default_na=False)
            if len(ref) != len(te) * len(sets):
                raise ValueError("Reference size")
        if log.exists():
            prior = json.loads(log.read_text())
            if (
                any(prior[k] != v for k, v in info.items())
                or digest(file) != prior["sha"]
            ):
                raise ValueError("Changed fit")
            continue
        q, audit = refit(sets, x, te, u, sources, ref, archive)
        q.to_csv(
            file,
            index=False,
            compression={"method": "gzip", "compresslevel": 1, "mtime": 1},
        )
        log.write_text(json.dumps(dict(**info, sha=digest(file), fits=audit), indent=2))
        print(name, len(q), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--extra", action="store_true")
    args = p.parse_args()
    run(**vars(args))
