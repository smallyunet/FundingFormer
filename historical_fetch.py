"""One-shot public historical requests for the 2020-22 holdout. No scheduler."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import json
import time
from pathlib import Path
import requests

SPEC = json.loads(Path(__file__).with_name("archive_a.json").read_text())
LO = 1577836800000 - 60000
HI = 1672531200000 + 60000
DAY = 86400000
API = {
    "binance": "https://fapi.binance.com/fapi/v1/fundingRate",
    "bybit": "https://api.bybit.com/v5/market/funding/history",
    "kucoin": "https://api-futures.kucoin.com/api/v1/contract/funding-rates",
    "deribit": "https://www.deribit.com/api/v2/public/get_funding_rate_history",
}


def instrument(v, c):
    if v == "deribit":
        return c + "-PERPETUAL"
    if v == "kucoin":
        return ("XBT" if c == "BTC" else c) + "USDTM"
    return c + "USDT"


def parse(v, c, data):
    sym = instrument(v, c)
    if v == "binance":
        a, key = data, "fundingTime"
    elif v == "bybit":
        if data["retCode"] != 0:
            raise ValueError(data.get("retMsg"))
        a, key = data["result"]["list"], "fundingRateTimestamp"
    elif v == "kucoin":
        if data["code"] != "200000":
            raise ValueError(data.get("msg"))
        a, key = ([] if data["data"] is None else data["data"]), "timepoint"
    else:
        a, key = data["result"], "timestamp"
    if not isinstance(a, list) or any(v != "deribit" and e["symbol"] != sym for e in a):
        raise ValueError("identity")
    return [
        (int(e[key]), float(e["interest_1h" if v == "deribit" else "fundingRate"]))
        for e in a
    ]


def fetch(root, v, c):
    folder = root / v / c
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done").exists():
        return
    sym = instrument(v, c)
    lo, hi = LO, HI
    n = 0
    with requests.Session() as s:
        for i in range(150):
            if hi < lo:
                break
            if v == "binance":
                args = dict(symbol=sym, startTime=lo, endTime=hi, limit=1000)
            elif v == "bybit":
                args = dict(
                    symbol=sym, category="linear", startTime=lo, endTime=hi, limit=200
                )
            elif v == "kucoin":
                args = {"symbol": sym, "from": lo, "to": hi}
            else:
                args = dict(
                    instrument_name=sym,
                    start_timestamp=max(lo, hi - 28 * DAY),
                    end_timestamp=hi,
                )
            path = folder / f"{i:03d}.json.gz"
            if path.exists():
                with gzip.open(path) as f:
                    page = json.load(f)
                if page["query"] != args:
                    raise ValueError("Changed paging")
            else:
                for j in range(3):
                    time.sleep(
                        dict(binance=0.51, bybit=0.19, kucoin=0.24, deribit=0.21)[v]
                    )
                    try:
                        r = s.get(API[v], params=args, timeout=18)
                        if r.status_code in (403, 418, 429):
                            raise PermissionError(r.status_code)
                        if r.status_code >= 500:
                            r.raise_for_status()
                        page = dict(
                            query=args,
                            at=time.time(),
                            url=r.url,
                            status=r.status_code,
                            data=r.json(),
                        )
                        break
                    except requests.RequestException:
                        if j == 2:
                            raise
                        time.sleep(2**j)
                with gzip.open(path, "xt") as f:
                    json.dump(page, f)
            if page["status"] != 200:
                raise ValueError(str(page["data"])[:125])
            rows = parse(v, c, page["data"])
            times = [t for t, r in rows]
            if times and (min(times) < lo or max(times) > hi):
                raise ValueError("Out of range")
            n += len(rows)
            if v == "deribit":
                hi = args["start_timestamp"] - 1
            elif not rows:
                break
            elif v == "binance":
                lo = max(times) + 1
            else:
                hi = min(times) - 1
        else:
            raise ValueError("Incomplete paging")
    (folder / "done").write_text(str(n))
    print(v, c, n, flush=True)


def run(root, v, nworker):
    names = (
        SPEC["deribit"]
        if v == "deribit"
        else SPEC["control"]
        + " "
        + SPEC["new"]
        + (" " + SPEC["train"] if v in ("binance", "bybit") else "")
    ).split()

    def job(c):
        try:
            fetch(root, v, c)
        except PermissionError:
            raise
        except Exception as e:
            print("ERROR", v, c, str(e)[:145], flush=True)

    with ThreadPoolExecutor(nworker) as pool:
        list(pool.map(job, names))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("venue", choices=API)
    p.add_argument("workers", type=int)
    a = p.parse_args()
    run(a.root, a.venue, a.workers)
