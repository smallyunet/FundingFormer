# FundingFormer 0.1.0-rc2

Forecast the next 24 hours of cumulative funding in basis points from the
seven completed UTC days of one contract. The two downloads use the same
48 tickers, Binance and Bybit source models and CSV schema.

[Hugging Face](https://huggingface.co/smallyuhf/FundingFormer) · [Code](https://github.com/smallyunet/FundingFormer) · [Paper](https://research.smallyu.net/pdf/fundingformer.pdf)

## Run the extracted files

Use Python 3.10 or 3.11 in a fresh environment. On macOS you may need
`brew install libomp`. Check the downloaded archive against SHA256SUMS-rc2
on the Hub. Inside either archive, `shasum -a 256 -c SHA256SUMS` verifies
every extracted file. The CLI uses only local files.

**Full** includes the original RC1 weights and the RC2 additions.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r release-requirements.txt
python rc2.py
```

**Lite** requires NumPy, SciPy and LightGBM. Use this path for tree-only
inference with either download.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lite-requirements.txt
python rc2.py --lite
```

Pass a CSV filename after `rc2.py` to use your own contract. Use the same
columns as `examples/example.csv` and the [input contract](https://huggingface.co/smallyuhf/FundingFormer#input-contract).
The API also accepts an extracted bundle via `root=` when called from the source repository.

```python
from rc2 import forecast

result = forecast("examples/example.csv", lite=True)
print(result["day"], result["unit"])
for source, output in result["predictions"].items():
    print(source, round(output["fixed20"], 5))
# 2027-01-01 bp
# S 2.04377
# X 2.10201
```

For Full, omit `lite=True` and read `result["predictions"]["S"]["blend3"]`
(1.71014 bp). Compare to `examples/rc2.json` or `examples/rc2-lite.json`
within 0.00001 bp. S and X use the same input and training data from the
same or the other venue, respectively. These synthetic examples have no
observed outcomes.

## What the outputs mean

- `blend3` averages the three Transformer forecasts, then gives that mean
  and the joint tree equal weight. Full also returns `net3`, every RC1
  prediction and the single-seed example `blend17`.
- `static` combines the last daily total, seven-day median, seven-day
  mean, three times the last eight-hour sum and zero. The five coefficients
  are fixed within each fit.
- `fixed20`, `fixed80` and `fixed160` add successive prefixes of one
  160-round LightGBM model trained on residuals. Start with `fixed20` for
  a simple baseline.
- `adaptive` is experimental. It mixes all four preceding forecasts using
  six rows of weights. `state` is a category from 0 to 5, the only
  dimensionless prediction field. It is twice the seven-day population SD
  bin (below 1, 1 to below 5, at least 5 bp) plus one when the gap between
  the last day and three times its final eight-hour sum exceeds both 1 bp
  and the SD in absolute value.

## Build and verification

The original 20 RC1 model files and manifest are checked against P9.lock.json.
The four new booster files, `rc2-{group}-{venue}.txt`, serve all three
round counts. `rc2.json` contains the static and calibration weights, roster,
input digest, calibration sample sizes and booster hashes. `rc2.sha256` pins
the released manifest. For standalone Lite downloads the manifest still
identifies the four groups. Release files contain no raw exchange histories.

From the [source repository](https://github.com/smallyunet/FundingFormer),
with the research requirements installed, a matching frozen P6 snapshot
and the unpacked RC1 weights directory, the release commands are

```sh
python build_rc2.py /path/to/P6/daily.csv.gz runs/refit
python package_rc2.py runs/refit /path/to/rc1/weights runs/packages
```

The builder refits on September through December 2026, calibrates inside
each training fold and compares saved forecasts to the research implementation.
The packager requires the published hashes. Different solver or library
versions may produce different bytes. Reference training used Apple Silicon,
Python 3.10.4, NumPy 1.26.4, SciPy 1.10.1, pandas 2.3.3 and LightGBM 4.6.0.
The training snapshot is excluded.

Historical rolling MAEs do not estimate prospective accuracy for these fixed
weights. The P9 protocol and RC1 are unchanged. Forecasts exclude execution,
fees and other trading risks. The MIT license covers code only. No separate
reuse license has been specified for the weights.
