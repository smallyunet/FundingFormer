"""P9 public settlement recorder. Run from the locked study directory."""

import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HOUR = 3600000
DAY = 24 * HOUR
PILOT = int(datetime(2027, 1, 1, 16, tzinfo=timezone.utc).timestamp() * 1000)
ORIGINS = tuple(PILOT + 8 * HOUR + i * DAY for i in range(90))
END = ORIGINS[-1] + 4 * DAY
ROOT = Path("archive")
LOCK = Path("P9.lock.json")
WEIGHTS = Path("weights")


def now():
    return time.time_ns() // 1000000


def stamp(t):
    return datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y%m%dT%H")


def window(t, o, kind):
    start = o if kind == "pred" else o + DAY
    return start + 180000 <= t < (o + 2700000 if kind == "pred" else o + 4 * DAY)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    from importlib import import_module

    for spec in Path("runtime/p9-requirements.txt").read_text().splitlines():
        name, pinned = spec.split("==")
        if import_module(name).__version__.split("+")[0] != pinned:
            raise ValueError("Dependency drift " + name)
    for name, h in json.loads(LOCK.read_text()).items():
        if digest(Path(name)) != h:
            raise ValueError("Changed study file " + name)
    return digest(LOCK)


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(
        data, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    return hashlib.sha256(raw).hexdigest()


def fetch(task):
    import requests

    o, kind, v, fam = task
    symbol = fam + "USDT"
    a, b = (o - 7 * DAY, o) if kind == "pred" else (o, o + DAY)
    params = dict(symbol=symbol, startTime=a - 60000, endTime=b + 60000, limit=1000)
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    if v == "bybit":
        url = "https://api.bybit.com/v5/market/funding/history"
        params.update(category="linear", limit=200)
    time.sleep(0.25)
    if not window(now(), o, kind):
        return task, None
    raw = dict(url=url, params=params)
    try:
        r = requests.get(url, params=params, timeout=10)
        raw.update(body=r.text, status=r.status_code)
    except requests.RequestException as e:
        raw["error"] = str(e)
    raw["received"] = now()
    return task, raw


def blocks(raw, o, kind, v, fam):
    import pandas as pd
    from settlements import daily
    from study import FIELDS

    if raw.get("status") != 200:
        raise ValueError("HTTP or transport failure")
    a = json.loads(raw["body"])
    key = "fundingTime"
    if v == "bybit":
        if a["retCode"] != 0:
            raise ValueError("Bybit response")
        a = a["result"]["list"]
        key = "fundingRateTimestamp"
    if not isinstance(a, list) or not a or len(a) >= raw["params"]["limit"]:
        raise ValueError("Empty or truncated response")
    start, n = (o - 7 * DAY, 7) if kind == "pred" else (o, 1)
    first = []
    events = []
    for e in a:
        ts = int(str(e[key]))
        tick = round(ts / HOUR) * HOUR
        if (
            e["symbol"] != fam + "USDT"
            or abs(ts - tick) > 60000
            or not start <= tick <= start + n * DAY
            or ts > raw["received"]
        ):
            raise ValueError("Symbol or timestamp")
        if tick > o:
            first.append(min(tick, ts))
        events.append([v, v + "-" + fam, fam, ts - start, float(e["fundingRate"])])
    d = daily(
        pd.DataFrame(events, columns=["venue", "id", "fam", "time_ms", "rate"]), True
    )
    if len(d) != n:
        raise ValueError("Incomplete or irregular grid")
    return d.sort_values("date")[FIELDS].to_numpy(float), min(first, default=None)


def target(o, kind, v, f):
    return ROOT / stamp(o) / kind / (v + "-" + f + ".json")


def collect(tasks, lock):
    import candidate
    import torch

    torch.set_num_threads(1)
    candidate.verify(WEIGHTS)
    cache = {}
    count = 0
    with ThreadPoolExecutor(3) as pool:
        for task, raw in pool.map(fetch, tasks):
            if raw is None:
                continue
            o, kind, v, fam = task
            path = target(*task)
            attempt = path.parent.parent / "attempts" / kind / path.stem
            source = attempt / (str(raw["received"]) + ".json")
            sha = write_once(source, raw)
            record = dict(
                origin=o,
                kind=kind,
                venue=v,
                fam=fam,
                lock=lock,
                source=str(source),
                sha=sha,
            )
            try:
                rows, first = blocks(raw, *task)
                if kind == "pred":
                    record.update(
                        x=rows.tolist(),
                        forecasts=candidate.predict(WEIGHTS, v, fam, rows[None], cache),
                    )
                else:
                    p = target(o, "pred", v, fam)
                    record.update(
                        pred_sha=digest(p),
                        bp=rows[0, 0],
                        first=first,
                        eligible=first > json.loads(p.read_text())["saved"],
                    )
                record["saved"] = now()
                if not window(record["saved"], o, kind):
                    raise ValueError("Late capture")
                write_once(path, record)
                if not window(now(), o, kind):
                    write_once(path.with_suffix(".late"), dict(late=True))
                else:
                    count += 1
            except (ValueError, KeyError, TypeError, IndexError, OverflowError) as e:
                write_once(source.with_suffix(".error"), str(e))
                print("skip", task, str(e), flush=True)
    print("recorded", count, "of", len(tasks), flush=True)


def tasks(t):
    from candidate import groups, MARKETS

    for kind in ("pred", "labels"):
        for o in (PILOT, *ORIGINS):
            if not window(t, o, kind):
                continue
            for v in MARKETS:
                for f in sum(groups().values(), []):
                    p = target(o, "pred", v, f)
                    if kind == "labels" and (
                        not p.exists() or p.with_suffix(".late").exists()
                    ):
                        continue
                    if not target(o, kind, v, f).exists():
                        yield o, kind, v, f


def tick():
    t = now()
    if t >= END:
        if not (ROOT / "final.json").exists():
            from score_p9 import report

            write_once(ROOT / "final.json", report(verify(), final=True))
        return
    # Check labels hourly and after wake. Every trigger in the issue window can retry.
    if not any(
        window(t, o, "pred")
        or (window(t, o, "labels") and ((t - o) % HOUR < 900000 or t - o < DAY + HOUR))
        for o in (PILOT, *ORIGINS)
    ):
        return
    lock = verify()
    todo = list(tasks(t))
    if todo:
        print(datetime.now(timezone.utc), len(todo), lock, flush=True)
        collect(todo, lock)


if __name__ == "__main__":
    if sys.argv[1:] == ["status"]:
        from score_p9 import report

        print(json.dumps(report(verify()), indent=2))
    elif sys.argv[1:] == ["tick"]:
        tick()
    else:
        sys.exit("Use tick or status from the frozen study root")
