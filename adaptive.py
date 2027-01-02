"""P11 nested calibration of residual strength. See ADAPTIVE.md."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from ablation import SEEDS, fit
from combination import anchors, combine, derivatives, static
from residuals import ID, REF, jobs, keys, transfer
from study import arrays, digest, tree_features

STAGES = ["convex", "fixed20", "fixed80", "fixed"]
WEIGHTS = ["w0", "w20", "w80", "w160"]
DEFAULT = np.array([0.0, 1.0, 0.0, 0.0])


def state(x):
    sd = x[:, :, 0].std(1)
    gap = abs(x[:, -1, 0] - 3 * x[:, -1, 3])
    return 2 * np.searchsorted([1.0, 5.0], sd, side="right") + (
        gap > np.maximum(1.0, sd)
    )


def model(data, u, joint=False):
    x, y = data
    a, b = anchors(x), anchors(u)
    f, t = [tree_features(v, "intraday") for v in (x, u)]
    params = dict(
        num_leaves=15,
        learning_rate=0.05,
        num_threads=1,
        verbosity=-1,
        seed=17,
        force_col_wise=True,
        metric="None",
        objective="regression_l1",
    )
    if joint:
        params.update(
            objective=lambda scores, d: derivatives(a, scores, y), num_class=6
        )
        target = y
    else:
        w = static(a, y)
        target = y - a @ w
    tree = lgb.train(params, lgb.Dataset(f, label=target), num_boost_round=160)

    def pred(n):
        return tree.predict(t, raw_score=True, num_threads=1, num_iteration=n)

    if joint:
        return combine(b, pred(160))[0]
    base = b @ w
    return np.column_stack([base] + [base + pred(n) for n in (20, 80, 160)])


def references(data, u):
    out = {"joint": model(data, u, True)}
    with torch.no_grad():
        query = torch.as_tensor(u, dtype=torch.float32)
    for seed in SEEDS:
        net = fit(data, "attention", "adaptive", seed)
        with torch.no_grad():
            out[f"net{seed}"] = net(query).numpy()
    return pd.DataFrame(out)


def inner_splits(tr):
    ordered = tr.groupby("fam").date.min().reset_index().sort_values(["date", "fam"])
    side = tr.fam.isin(ordered.fam.iloc[::2])
    end = tr.date.max() + pd.Timedelta(days=1)
    for lag in (56, 28):
        cutoff = end - pd.Timedelta(days=lag)
        valid = tr.date.between(
            cutoff, cutoff + pd.Timedelta(days=28), inclusive="left"
        )
        for left in (side, ~side):
            train = tr[left & (tr.date < cutoff)]
            test = tr[~left & valid]
            if len(train) < 60 or test.empty:
                continue
            if train.date.max() >= test.date.min() or set(train.fam) & set(test.fam):
                raise ValueError("Inner leakage")
            yield train, test


def inner(tr, x):
    records = []
    audit = []
    for a, b in inner_splits(tr):
        u, y = arrays(b, x)
        forecasts = model(arrays(a, x), u)
        records.append(
            pd.DataFrame(forecasts, columns=STAGES).assign(
                date=b.date.to_numpy(), fam=b.fam.to_numpy(), state=state(u), y=y
            )
        )
        audit.append(
            dict(
                train=keys(a),
                valid=keys(b),
                fit_end=str(a.date.max().date()),
                begin=str(b.date.min().date()),
                end=str(b.date.max().date()),
                n=len(a),
                m=len(b),
            )
        )
    if not records:
        return pd.DataFrame(columns=STAGES + ["date", "fam", "state", "y"]), audit
    oof = pd.concat(records, ignore_index=True)
    if oof.duplicated(["date", "fam"]).any():
        raise ValueError("Repeated validation label")
    return oof, audit


def calibrate(oof, prior=None):
    global_fit = prior is None
    prior, amp = (DEFAULT, 1.0) if global_fit else prior
    days = oof.date.nunique()
    if len(oof) < (40 if global_fit else 20) or days < (10 if global_fit else 5):
        return prior, amp
    p = oof[STAGES].to_numpy()
    y = oof.y.to_numpy()
    mass = 1 / (days * oof.groupby("date").y.transform("size").to_numpy())
    decay = 0.01 if global_fit else 0.02
    # Center at the static forecast for conditioning on large funding moves.
    delta = p - p[:, :1]
    residual = y - p[:, 0]

    def objective(w):
        err = delta @ w - residual
        scale = np.sqrt(err**2 + 0.01)
        d = w - prior
        return mass @ scale + decay * (d @ d), delta.T @ (
            mass * err / scale
        ) + 2 * decay * d

    opt = minimize(
        objective,
        prior,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * 4,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(4),
        },
        tol=1e-9,
    )
    if not opt.success or abs(opt.x.sum() - 1) > 1e-6:
        raise RuntimeError(opt.message)
    grid = np.arange(16) / 10.0
    errors = delta[:, 1:2] * grid - residual[:, None]
    losses = mass @ np.sqrt(errors**2 + 0.01) + decay * (grid - amp) ** 2
    alpha = 1.0 if global_fit else days / (days + 14.0)
    return prior + (opt.x - prior) * alpha, float(
        amp + (grid[losses.argmin()] - amp) * alpha
    )


def policy(oof):
    pooled = calibrate(oof)
    labels = oof.state.to_numpy(dtype=int)
    shuffled = np.random.default_rng(17).permutation(labels)
    table = []
    for s in range(6):
        q = oof[labels == s]
        w, amp = calibrate(q, pooled)
        vol, _ = calibrate(oof[labels // 2 == s // 2], pooled)
        fake, _ = calibrate(oof[shuffled == s], pooled)
        table.append(
            dict(
                n=len(q),
                days=q.date.nunique(),
                weights=w.tolist(),
                amp=amp,
                pooled=pooled[0].tolist(),
                volatility=vol.tolist(),
                placebo=fake.tolist(),
            )
        )
    return table


def apply_policy(p, states, table):
    w = np.array([r["weights"] for r in table])[states]
    result = pd.DataFrame(w, columns=WEIGHTS)
    result["state"] = states
    result["adaptive"] = (p * w).sum(1)
    for k in ["pooled", "volatility", "placebo"]:
        other = np.array([r[k] for r in table])[states]
        result[k] = (p * other).sum(1)
    amp = np.array([r["amp"] for r in table])[states]
    result["multiplier"] = amp
    result["scaled"] = p[:, 0] + amp * (p[:, 1] - p[:, 0])
    result["half"] = (p[:, 1] + p[:, 3]) / 2
    if (
        not np.isfinite(result).all().all()
        or not np.allclose(w.sum(1), 1)
        or w.min() < -1e-7
    ):
        raise ValueError("Invalid calibration")
    return result


def run(root, out, worker, workers, extra):
    torch.set_num_threads(1)
    if not 0 <= worker < workers:
        raise ValueError("Bad worker")
    out.mkdir(exist_ok=True, parents=True)
    code = {
        f: digest(Path(__file__).with_name(f))
        for f in [
            "adaptive.py",
            "ADAPTIVE.md",
            "ablation.py",
            "architectures.py",
            "study.py",
            "residuals.py",
            "panel.py",
            "combination.py",
            "random_panels.py",
            "rolling.py",
            "historical.py",
            "original.json",
            "archive_a.json",
        ]
    }
    for name, sha, sets, x, te, u, sources, _ in (transfer if extra else jobs)(
        root, worker, workers
    ):
        old = root / "P10/fits" / (name + ".json")
        lock = json.loads(old.read_text())
        path = old.with_suffix(".csv.gz")
        if (
            lock["data"] != sha
            or lock["sha"] != digest(path)
            or len(te) != lock["targets"]
            or len(sets) != len(lock["fits"])
        ):
            raise ValueError("Changed P10 panel")
        log = out / old.name
        csv = out / path.name
        info = dict(data=sha, code=code, prior=digest(old), targets=len(te))
        if log.exists():
            prev = json.loads(log.read_text())
            if any(prev[k] != v for k, v in info.items()) or digest(csv) != prev["sha"]:
                raise ValueError("Changed output")
            continue
        oldrows = pd.read_csv(path, parse_dates=["date"], keep_default_na=False)
        rows = []
        audits = []
        for i, (tag, tr) in enumerate(zip(sources, sets)):
            prev = oldrows.iloc[i * len(te) : (i + 1) * len(te)].reset_index(drop=True)
            if (
                tr.date.max() >= te.date.min()
                or set(tr.fam) & set(te.fam)
                or keys(tr) != lock["fits"][i]["keys"]
                or not prev.source.eq(tag).all()
                or not prev[ID].equals(te[ID].reset_index(drop=True))
            ):
                raise ValueError("Outer split mismatch")
            train = arrays(tr, x)
            oof, folds = inner(tr, x)
            table = policy(oof)
            p = model(train, u)
            preds = apply_policy(p, state(u), table)
            np.testing.assert_allclose(prev[STAGES], p, atol=1e-6, rtol=0)
            np.testing.assert_allclose(prev.bp, te.bp, atol=1e-9, rtol=0)
            ref = references(train, u) if extra else prev[REF]
            if name in ("801A-2023-05", "matched-2021-07") and i == 0:
                np.testing.assert_allclose(
                    ref, references(train, u), rtol=1e-6, atol=1e-5
                )
            rows.append(
                pd.concat(
                    [
                        prev[ID + ["source", "bp"]],
                        pd.DataFrame(p, columns=STAGES),
                        preds,
                        ref,
                    ],
                    axis=1,
                )
            )
            audits.append(
                dict(
                    source=tag,
                    train=keys(tr),
                    end=str(tr.date.max().date()),
                    start=str(te.date.min().date()),
                    n=len(tr),
                    oof=len(oof),
                    days=oof.date.nunique(),
                    folds=folds,
                    table=table,
                    replay=float(abs(prev[STAGES].to_numpy() - p).max()),
                )
            )
        q = pd.concat(rows, ignore_index=True)
        q.to_csv(
            csv,
            index=False,
            compression={"method": "gzip", "compresslevel": 1, "mtime": 1},
        )
        log.write_text(json.dumps(dict(**info, sha=digest(csv), fits=audits), indent=2))
        print(name, len(q), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extra", action="store_true")
    run(**vars(parser.parse_args()))
