"""Supplement Binance histories from the venue's public monthly files."""

import io
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import requests
from historical_fetch import SPEC


def download(root, c):
    dest = root / "monthly" / c
    dest.mkdir(exist_ok=True, parents=True)
    sym = c + "USDT"
    prefix = f"data/futures/um/monthly/fundingRate/{sym}/"
    with requests.Session() as s:

        def read(url, params=None):
            for attempt in range(3):
                time.sleep(0.32)
                try:
                    r = s.get(url, params=params, timeout=15)
                    if r.status_code in (403, 418, 429):
                        raise PermissionError(r.status_code)
                    r.raise_for_status()
                    return r.content
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)

        index = dest / "list.xml"
        if not index.exists():
            index.write_bytes(
                read(
                    "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision",
                    {"prefix": prefix},
                )
            )
        items = ET.fromstring(index.read_bytes())
        if items.findtext("{*}IsTruncated") != "false":
            raise ValueError("Truncated index")
        n = 0
        for node in items.findall(".//{*}Key"):
            k = node.text
            name = k.removeprefix(prefix)
            if (
                not name.startswith(sym + "-fundingRate-")
                or not name.endswith(".zip")
                or not "2020-01" <= name[-11:-4] <= "2023-01"
            ):
                continue
            if Path(name).name != name:
                raise ValueError("Archive key")
            path = dest / name
            if not path.exists():
                raw = read("https://data.binance.vision/" + k)
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    if z.namelist() != [path.stem + ".csv"] or z.testzip():
                        raise ValueError("Corrupt archive")
                path.write_bytes(raw)
            n += 1
        (dest / "done").write_text(str(n))
        print(c, n, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    names = [
        c
        for g in ("train", "new", "control")
        for c in SPEC[g].split()
        if not (root / "binance" / c / "done").exists()
        or (root / "binance" / c / "done").read_text() == "0"
        or c == "BTC"
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda c: download(root, c), names))
