"""Create reproducible, allowlisted public Full and Lite archives."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
NAME = "FundingFormer-0.1.0-rc2"
COMMON = [
    "rc2.py",
    "rc2.sha256",
    "lite-requirements.txt",
    "examples/example.csv",
    "examples/rc2-lite.json",
]
FULL = [
    "example.py",
    "examples/expected.json",
    "examples/rc2.json",
    "release-requirements.txt",
    "P9.lock.json",
    "original.json",
    "candidate.py",
    "ablation.py",
    "combination.py",
    "model.py",
    "study.py",
    "patch_forecast.py",
    "study_data.py",
    "architectures.py",
    "panel.py",
]


def checked(file, expected):
    b = file.read_bytes()
    if sha256(b).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {file.name}")
    return b


def checksums(files):
    return "".join(
        f"{sha256(b).hexdigest()}  {f}\n" for f, b in sorted(files.items())
    ).encode()


def bundle(path, files):
    with ZipFile(path, "x") as z:
        for name, b in sorted({**files, "SHA256SUMS": checksums(files)}.items()):
            info = ZipInfo(name, (2027, 1, 2, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, b, compress_type=ZIP_DEFLATED, compresslevel=9)


def package(new, original, out):
    manifest = checked(new / "rc2.json", (HERE / "rc2.sha256").read_text().split()[0])
    upload = {"rc2.json": manifest}
    for fit, info in json.loads(manifest)["fits"].items():
        filename = f"rc2-{fit}.txt"
        upload[filename] = checked(new / filename, info["sha256"])
    files = {
        **upload,
        **{f: (HERE / f).read_bytes() for f in COMMON},
        "LICENSE-CODE": (HERE / "LICENSE").read_bytes(),
        "README.md": (HERE / "RC2.md").read_bytes(),
    }
    lock = json.loads((HERE / "P9.lock.json").read_text())
    weights = {
        k: checked(original / k[8:], v)
        for k, v in lock.items()
        if k.startswith("weights/")
    }
    if len(weights) != 21:
        raise ValueError("Incomplete RC1 lock")
    extras = {
        f: checked(HERE / f, lock["runtime/" + f])
        if "runtime/" + f in lock
        else (HERE / f).read_bytes()
        for f in FULL
    }
    out.mkdir(parents=True, exist_ok=False)
    for f, b in upload.items():
        (out / f).write_bytes(b)
    bundle(out / (NAME + "-lite.zip"), files)
    bundle(out / (NAME + ".zip"), {**files, **extras, **weights})
    (out / "rc2-expected.json").write_bytes(extras["examples/rc2.json"])
    (out / "rc2-lite-expected.json").write_bytes(files["examples/rc2-lite.json"])
    (out / "SHA256SUMS-rc2").write_bytes(
        checksums({p.name: p.read_bytes() for p in out.iterdir()})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("residuals", type=Path)
    parser.add_argument("original", type=Path, help="RC1 weights directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.residuals, args.original, args.output)
