"""Forecast one contract from a seven-day CSV with the public RC1 weights."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
import requests
import torch

from candidate import predict, verify
from patch_forecast import history

HERE = Path(__file__).resolve().parent
MODEL_ID = "smallyuhf/FundingFormer"
BUNDLE = "FundingFormer-0.1.0-rc1.zip"
URL = f"https://huggingface.co/{MODEL_ID}/resolve/2bb40cd2fc8656b3db151a7c8b0d766ffdd674c6/{BUNDLE}"


def unpack(archive, out):
    """Only materialize original weight bytes that match the pinned study lock."""
    hashes = json.loads((HERE / "P9.lock.json").read_text())
    expected = {k: v for k, v in hashes.items() if k.startswith("weights/")}
    if len(expected) != 21:
        raise ValueError("Expected twenty models and their manifest")
    with ZipFile(archive) as z:
        for name, sha in expected.items():
            member = z.getinfo(name)
            if member.file_size > 4_000_000:
                raise ValueError(f"Unexpected size for {name}")
            data = z.read(member)
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Checksum mismatch for {name}")
            dest = out / Path(name).relative_to("weights")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    verify(out)


def download(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(
            f"Choose a new directory or use existing weights at {out}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        file = Path(tmp) / BUNDLE
        with requests.get(URL, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            with file.open("wb") as f:
                for part in response.iter_content(65536):
                    f.write(part)
                    if f.tell() > 10_000_000:
                        raise ValueError("Unexpected download size")
        folder = Path(tmp) / "weights"
        unpack(file, folder)
        folder.rename(out)


def forecast(csv_path, weights):
    """Run locally. The Python API never downloads data or weights."""
    day, x = history(Path(csv_path))
    header = pd.read_csv(csv_path, keep_default_na=False, dtype=str).iloc[0]
    weights = Path(weights)
    manifest = json.loads((HERE / "P9.lock.json").read_text())["weights/manifest.json"]
    if hashlib.sha256((weights / "manifest.json").read_bytes()).hexdigest() != manifest:
        raise ValueError("Unexpected RC1 manifest")
    return dict(
        day=str(day.date()),
        unit="bp",
        predictions=predict(weights, header.venue, header.fam, x),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="?", type=Path, default=HERE / "examples/example.csv")
    p.add_argument("--weights", type=Path, default=HERE / "weights")
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch and verify RC1 from Hugging Face once",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.download and not args.weights.exists():
        download(args.weights)
    print(json.dumps(forecast(args.csv, args.weights), indent=2))
