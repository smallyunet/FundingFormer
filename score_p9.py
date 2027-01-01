"""Validate P9 records and evaluate only after every label deadline."""

import json

import numpy as np
import torch
from candidate import MARKETS, SEEDS, groups, predict, verify
import prospective as p
from regimes import resample


# Only the engineering pilot can reference the pre-replay-fix runtime.
PILOT_LOCK = "1bc52f9a6f32b9b5d8da06dae1995ef577426777099d75944dca66b564725496"


def read(lock, o, kind, v, f):
    path = p.target(o, kind, v, f)
    if not path.exists() or path.with_suffix(".late").exists():
        return None
    r = json.loads(path.read_text())
    src = p.Path(r["source"])
    raw = json.loads(src.read_text())
    if (
        r["lock"]
        not in ((lock, PILOT_LOCK) if o == p.PILOT and kind == "pred" else (lock,))
        or (r["origin"], r["kind"], r["venue"], r["fam"]) != (o, kind, v, f)
        or r["sha"] != p.digest(src)
        or not p.window(r["saved"], o, kind)
        or not p.window(raw["received"], o, kind)
        or r["saved"] < raw["received"]
    ):
        raise ValueError(f"Invalid provenance {path}")
    rows, first = p.blocks(raw, o, kind, v, f)
    if kind == "pred":
        if not np.array_equal(rows, r["x"]):
            raise ValueError("History changed")
        # Replay the original array layout. A nested JSON list alone loses strides.
        r["x"] = rows
    elif rows[0, 0] != r["bp"] or first != r["first"]:
        raise ValueError("Label changed")
    return r


def losses(pred, y):
    rows = []
    for source in ("S", "X"):
        F = pred[source]
        j = F["joint"]
        n = np.array([F[f"net{s}"] for s in SEEDS])
        rows.append(
            [
                np.abs(n - y).mean(),
                abs(j - y),
                np.abs((n + j) / 2 - y).mean(),
                abs(F["last"] - y),
                abs(F["direct"] - y),
                abs(n.mean() - y),
                abs((n.mean() + j) / 2 - y),
            ]
        )
    return np.mean(rows, axis=0)


def evaluate(calendar, paired):
    if calendar.shape != (90, 7):
        raise ValueError("Expected 90 calendar positions")
    d = calendar[:, :2] - calendar[:, 2:3]
    valid = int(np.isfinite(calendar).all(1).sum())
    enough = valid >= 75 and paired >= 0.85 * 8640
    out = dict(
        days=valid, paired=paired, coverage_pass=bool(enough), decision="inconclusive"
    )
    if not valid:
        return out
    out["mae"] = dict(
        zip(
            ["net", "joint", "blend", "last", "direct", "net_mean", "mean_blend"],
            np.nanmean(calendar, axis=0).tolist(),
        )
    )
    out["gains_net_joint"] = np.nanmean(d, axis=0).tolist()
    for block in (7, 14, 28):
        draws = resample(d, block)
        ci = (
            np.quantile(draws, [0.0125, 0.9875], axis=0).T
            if np.isfinite(draws).all()
            else None
        )
        out[f"ci{block}"] = None if ci is None else ci.tolist()
        if block == 14 and enough and ci is not None:
            out["decision"] = "pass" if (ci[:, 0] > 0).all() else "not established"
    return out


def report(lock, final=False):
    t = p.now()
    if final and t < p.END:
        raise ValueError("Scoring embargo")
    torch.set_num_threads(1)
    verify(p.WEIGHTS)
    out = dict(lock=lock, at=t, dates={})
    cal = np.full((90, 7), np.nan)
    cache = {}
    paired = 0
    for i, o in enumerate((p.PILOT, *p.ORIGINS), start=-1):
        if o > t:
            break
        daily = {}
        counts = {}
        for v in MARKETS:
            rows = []
            c = dict(issued=0, labels=0, eligible=0, missing=[], unpaired=[])
            for f in sum(groups().values(), []):
                a = read(lock, o, "pred", v, f)
                if a is None:
                    c["missing"].append(f)
                    continue
                c["issued"] += 1
                b = read(lock, o, "labels", v, f)
                if b is None:
                    c["unpaired"].append(f)
                    continue
                c["labels"] += 1
                if b["pred_sha"] != p.digest(p.target(o, "pred", v, f)) or b[
                    "eligible"
                ] != (b["first"] > a["saved"]):
                    raise ValueError("Pair changed")
                if not b["eligible"]:
                    c["unpaired"].append(f)
                    continue
                c["eligible"] += 1
                if final and i >= 0:
                    check = predict(p.WEIGHTS, v, f, np.asarray(a["x"])[None], cache)
                    for s in ("S", "X"):
                        for k, x in check[s].items():
                            if not np.isclose(
                                a["forecasts"][s][k], x, atol=1e-6, rtol=0
                            ):
                                raise ValueError("Forecast changed")
                    rows.append(losses(a["forecasts"], b["bp"]))
            counts[v] = c
            if len(rows) >= 36:
                daily[v] = np.mean(rows, axis=0)
        out["dates"][p.stamp(o)] = dict(pilot=i < 0, coverage=counts)
        if i >= 0 and len(daily) == 2:
            cal[i] = np.mean(list(daily.values()), axis=0)
            paired += sum(c["eligible"] for c in counts.values())
    if final:
        out["primary"] = evaluate(cal, paired)
    return out
