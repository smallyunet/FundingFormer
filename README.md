# FundingFormer

[**RC2 Full**](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2.zip) · [**RC2 Lite**](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2-lite.zip) · [SHA-256](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/SHA256SUMS-rc2) · [RC1 archive](https://huggingface.co/smallyuhf/FundingFormer/resolve/2bb40cd2fc8656b3db151a7c8b0d766ffdd674c6/FundingFormer-0.1.0-rc1.zip)

[Hugging Face](https://huggingface.co/smallyuhf/FundingFormer) · [Model card](MODEL_CARD.md) · [Release guide](RC2.md)

[**Working paper (PDF)**](https://research.smallyu.net/pdf/fundingformer.pdf) · [Replication package](https://research.smallyu.net/source/fundingformer.zip) · [BibTeX](https://research.smallyu.net/cite/fundingformer.bib)

## FundingFormer 0.1.0-rc2

Forecast the next 24 hours of cumulative funding for 48 base tickers on
Binance and Bybit USDT perpetuals. Each forecast uses the contract's last
seven completed UTC days. Outputs are signed basis points (bp).

| Bundle | Start with | Contents |
| --- | --- | --- |
| **Full** · 3.89 MB | `blend3` | Mean of three Transformer predictions, averaged 50/50 with joint LightGBM. Also includes all Lite and RC1 outputs. |
| **Lite** · 316 kB | `fixed20` | A static forecast plus 20 rounds of residual boosting. Runs with NumPy, SciPy and LightGBM, without PyTorch. |

Both packages include `fixed80`, `fixed160` and the experimental six-state
`adaptive` forecast. The adaptive model did not consistently improve on
`fixed20` across historical samples.

**Research finding.** The Transformer's error advantage over LightGBM fell
from **9.33% to 0.48%** when both models could combine the same five
reference forecasts and add a correction. [See the comparison](#research-results).

[Four additional studies](experiments/) examine input length, training history, network width and token resolution. The 18K network led the wider networks at every training length. These historical refits leave the seven-day RC2 interface unchanged.

## Run a pretrained forecast

Use Python 3.10 or 3.11. On macOS install OpenMP with `brew install libomp`
if needed. Choose one bundle and start in a fresh directory.

**Full** runs the ensemble and the residual models.

```sh
curl -fL -o full.zip https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2.zip
unzip -q full.zip -d full
cd full
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r release-requirements.txt
python rc2.py
```

**Lite** runs the static and residual forecasts.

```sh
curl -fL -o lite.zip https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2-lite.zip
unzip -q lite.zip -d lite
cd lite
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lite-requirements.txt
python rc2.py --lite
```

### Python example

Run this inside either extracted folder. For Full, set `lite=False` to
include the network, joint tree and ensemble predictions.

```python
from rc2 import forecast

result = forecast("examples/example.csv", lite=True)
print(result["day"], result["unit"])  # 2027-01-01 bp
for source, output in result["predictions"].items():
    print(source, round(output["fixed20"], 5))
# S 2.04377
# X 2.10201
```

The synthetic BTC example has no realized target. S and X use the same
Binance history with same-venue and other-venue training, respectively.

| Source | Full `blend3` | `fixed20` | Experimental `adaptive` |
| --- | ---: | ---: | ---: |
| S · Binance | 1.71014 | 2.04377 | 1.97062 |
| X · Bybit | 1.99769 | 2.10201 | 2.10485 |

Supply seven rows in the [example CSV format](https://huggingface.co/smallyuhf/FundingFormer/resolve/main/example.csv).
Run `python rc2.py my_history.csv` in Full or `python rc2.py my_history.csv --lite`
in Lite. Compare the bundled example with [Full output](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/rc2-expected.json)
or [Lite output](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/rc2-lite-expected.json) within 0.00001 bp. Inference
uses local files and requires no exchange credentials.

### Using the GitHub checkout

Point the loader at the extracted bundle, for example
`python rc2.py --root /path/to/full` or `python rc2.py --root /path/to/lite --lite`.
The [release guide](RC2.md) describes the [training](build_rc2.py) and
[packaging](package_rc2.py) scripts. The [input contract](MODEL_CARD.md#input-contract)
lists supported tickers and settlement boundaries.

### Reproduce the RC1 example

The original `example.py` and [RC1 example output](examples/expected.json)
are unchanged. With the Full dependencies installed, run
`python example.py --download` from the repository to fetch only the locked
RC1 weights, or `python example.py` inside the extracted Full bundle.

## Research results

[Follow-up four-venue scaling experiment](SCALING.md) · 16–256 training families, with a fixed-row control.

Yu Wang (2027). [*Forecasting Perpetual Funding Rates: Prediction Heads, Residual Learning, and the Limits of Model Complexity*](https://research.smallyu.net/pdf/fundingformer.pdf). Working paper, revised January 2, 2027.

These are **historical rolling refits**. The study measures mean absolute
error (MAE) in basis points of next-day funding. Lower is better. The first
sample covers 1,341 dates and 127,343 distinct contract-days. The earlier
sample covers 541 dates and 24,009 contract-days on different tickers.

| Forecast | May 2023–Dec 2026 | Jul 2021–Dec 2022, new tickers |
| --- | ---: | ---: |
| Direct LightGBM | 2.01260 | 5.79435 |
| Joint LightGBM | 1.83362 | 5.27249 |
| Transformer | 1.82475 | 5.21793 |
| One network + joint tree, losses averaged over seeds | 1.80788 | 5.16869 |
| Three-network mean + joint tree (`blend3`) | **1.80345** | 5.15849 |
| Static combination | 1.87510 | 5.16710 |
| Static + 80 residual rounds | 1.83057 | 5.12802 |
| Static + 160 residual rounds | 1.83555 | 5.14819 |
| Static + 20 residual rounds (`fixed20`) | 1.83343 | **5.10514** |
| Six-state residual calibration | 1.83352 | 5.10816 |

The single-network comparison averages losses after blending each seed
with the tree. `blend3` averages network predictions first. The table
reports averages across historical refits. The released `blend17`
example uses a single seed and one fixed training period.

- **Prediction head.** The network and joint tree weight the last day,
  seven-day median, seven-day mean, three times the last eight-hour sum and
  zero, then add a correction. On the rolling sample the remaining 0.48%
  network lead was 0.00887 bp (paired 95% interval −0.00832 to 0.02931).
  [Reversing the asset split](EXTREMES.md) also weakened the evidence that
  attention explained the network's performance in volatile markets.
- **Blending.** The single-network blend beat both components in
  [all ten split directions](FUSION.md) on the rolling sample. Opposite
  errors partly cancelled. On [earlier tickers](HISTORICAL_RESULTS.md)
  the gain over the network was uncertain (0.04924 bp, paired 97.5%
  interval −0.04521 to 0.16087). Each single-network blend combines one seed's forecast
  with the tree before losses are averaged across seeds.
- **Residual learning.** The [static combination](RESIDUAL_RESULTS.md)
  alone accounted for 77.7% and 97.1% of the improvement from direct
  regression to the 160-round residual model in the two samples.
  [Adapting the correction](ADAPTIVE_RESULTS.md) to recent volatility
  and intraday shifts did not consistently improve on either the fixed
  20-round model or the blend.

**Release scope.** RC2 adds four residual boosters and calibration weights
trained on the same September–December 2026 targets as RC1. The Transformer,
joint tree and direct tree files are unchanged. Neither release has a
completed prospective accuracy estimate.
The [MIT license](LICENSE) covers the code. No separate reuse license
has been specified for the weights.

## Reproduce the research

To check the paper without training models, download the
[LaTeX source and score aggregates](https://research.smallyu.net/source/fundingformer.zip)
and follow the [replication guide](https://github.com/smallyunet/papers/tree/318f3e1ace53c1d04231e37e811f25f3f2467416/papers/fundingformer/replication).
It covers 11 tables, three figures and 242 intervals. Retraining requires
the original market panels. Raw exchange histories are excluded.

For training and the full test suite, install the research dependencies
in the same environment. These include scikit-learn for the LightGBM
regression wrapper. The daily and intraday demos use different CSV schemas.

```sh
python -m pip install -r requirements.txt
```

### Adaptive intraday demo

For the rolling experiments, each of seven days includes the daily sum,
three eight-hour sums and three payment counts. The adaptive model combines
five reference forecasts and adds a correction. Train a small example using
generated data after installing the dependencies below.

```sh
python patch_forecast.py demo runs/toy
python patch_forecast.py predict runs/toy/toy.npz runs/toy/history.csv
python -m unittest discover -v
```

The two forecasts should match. Use a new directory for the demo.
See the [replication guide](REPLICATION.md) for rolling checkpoints,
two family splits and statistical controls.

### Daily transfer benchmark

Given seven daily funding totals for a previously unseen asset, forecast its next
24-hour funding total in basis points (bp). How much does it matter **where the
training examples came from**?

For each target venue, fit a pair of models on the same asset families and dates.

| Run | Training source | Validation |
| --- | --- | --- |
| S | Other assets on the target venue | Future dates, held-out families on that venue |
| X | Those same asset-days, sampled from other venues | Exactly the same validation observations |

The daily benchmark uses only the target contract's seven values at prediction time.
A positive X − S error gap means that changing training venues hurt accuracy.
Compare each with a simple benchmark too. Two equally poor models can have a gap near zero.

### Run the daily benchmark offline

Python 3.10 or 3.11. On macOS, install OpenMP with `brew install libomp` if needed. On Apple
Silicon the release requirements pin PyTorch 2.0.1 and LightGBM 4.6.0 to
avoid loading two OpenMP runtimes in the same process.
Use a new output directory for every run. The default demo uses generated
autoregressive series and requires no account or network after installation.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_benchmark
python benchmark.py --out runs/demo --models nano --epochs 2
python compare.py runs/demo nano ridge
python predict.py nano runs/demo/east-S/nano.npz 1 2 3 4 5 1 2
```

Use the seven **oldest-to-newest daily totals in bp**, including negative values.
A decimal rate of 0.0001 is 1 bp. Weights use NumPy archives loaded without pickle.
Training can use CPU, Apple Metal (`--device mps`) or CUDA. Reload and evaluation run on CPU.

## Bring your own data

Daily CSV columns, one row per contract per UTC day. IDs must be globally unique
across venues. Supply stable family identifiers across aliases, venues and migrations.

```csv
venue,id,fam,date,bp
east,east-ABC,ABC,2026-08-01,2.25
west,west-ABC,ABC,2026-08-01,1.15
```

Date d labels the interval (d 00:00, d+1 00:00] UTC. Sum signed payments per unit
of unchanged notional. Omit unverified days. A gap invalidates every eight-day
window crossing it. When multiple contracts share a venue, family and date, the
first complete contract by ID supplies the window. Never merge incompatible payoffs.

For an exploratory panel from raw decimal payments, use
`python settlements.py events.csv daily.csv` with columns
`venue,id,fam,time_ms,rate`. This optional conversion snaps ticks within 10
seconds of the hour and requires a starting tick plus an evenly spaced day
ending at midnight. It excludes irregular days and can miss a systematic omission.
Use independent schedule and lifecycle evidence for confirmed coverage.

```sh
python benchmark.py --data daily.csv --out runs/market --venues binance bybit mexc okx \
  --train-end 2026-10-01 --valid-end 2026-11-01 --device mps \
  --models mlp nano tiny small --epochs 5 --seed 17
python compare.py runs/market nano lightgbm --block 7
```

Both end dates are exclusive. Validation families may use their own prior seven days.
The first eight hex digits of SHA-256 of the UTF-8 family ID modulo 10 give the fold.
Folds 0–5 are for training, 6–7 for validation and 8–9 are reserved and never scored.
Pass `--models` with no values to run only baselines. For a strict unseen-venue claim,
also freeze all selection choices before examining results from the target venue.

### Daily benchmark models and evidence

- References include zero, persistence, mean, median, exponential weighting, and
  persistence clipped at training-target quantiles 0.05 and 0.95.
- Pooled AR(1), Gaussian conditional double AR(1), standardized ridge and LightGBM
  fit on the matched panels. DAR uses a linear conditional mean and variance
  ω + α y² at the previous daily observation. These are daily models.
- The MLP and three Transformer encoders predict a correction to the rolling
  median. Inputs use asinh(bp / 3). Each of the seven historical days gets a
  learned position. The final token reads all seven observed days. The loss is
  mean absolute error and the optimizer is AdamW.

| Name | Parameters | Width | Encoder layers |
| --- | ---: | ---: | ---: |
| mlp | 100,465 | 312 | — |
| nano | 100,609 | 64 | 2 |
| tiny | 992,641 | 128 | 5 |
| small | 10,650,625 | 384 | 6 |

Each run records input fingerprint, arguments, sampled training keys,
predictions, model weights and scores. MAE averages assets within each day,
then dates within each venue, then venues equally. The comparison script
resamples contiguous date blocks jointly across venues. Its percentile intervals
are exploratory, especially for a short validation period. It expects a balanced
calendar. Vary the seed to check sensitivity to both training and source sampling.

This repository includes MIT-licensed code and an offline demo. Exchange histories
and market-trained checkpoints are separate. Retrospective histories may contain
late revisions. This experiment does not estimate executable trading returns.

## Longer training and intraday experiment

[Study protocol and commands](STUDY.md) cover patch encoders, longer optimization,
a matched LightGBM search, frozen development choices and a separate two-month
test. The study uses a distinct CSV schema with intraday sums and counts.

## Attention and forecast head ablations

[Controlled comparisons](ABLATION.md) separate learned attention, forecast anchors
and input-dependent weights, with a flat MLP and LightGBM as references.

## Can boosted trees use the same forecast head?

[Combination experiment](COMBINATION.md) fits LightGBM directly to five softmax
weights and a correction, with separate controls for staged optimization,
static weights and linear residuals.

## Rolling market regimes

[Walk-forward evaluation](ROLLING.md) compares forecast heads over successive
two-month test windows using only lagged funding to label market conditions.

## Extreme funding and extrapolation

[Mechanism diagnostics](EXTREMES.md) reuse rolling checkpoints to evaluate
uniform mixing, a flat MLP, forecast clipping and component swaps.

## Randomized asset splits and blending

[Repeated complementary holdouts](FUSION.md) compare a fixed equal-weight
tree and network forecast with single models, within-class pairs, raw-feature
trees and training-budget controls. The scoring code keeps common dates
together across all panels.

## Prospective test

The [fixed 90-day protocol](P9.md) and [runtime commitments](P9_RUN.md)
document the planned forward evaluation. Recording stopped after the
excluded pilot, before the main sample began.

## Earlier markets and unseen assets

[2020–2022 historical transfer](HISTORICAL_RESULTS.md) tests the blend on
held-out tickers and additional venues. Its mean gain over the network
was inconclusive under the [fixed historical protocol](HISTORICAL.md).

## What does a residual tree add?

[Static combinations and residual trees](RESIDUAL_RESULTS.md) compares
a direct tree with a linear combination of forecasts and a tree trained
on its residuals. The static forecast accounts for most of the average
improvement. The incremental gain from the tree varies across periods
and venues under the [P10 protocol](RESIDUALS.md).

## Can market conditions guide residual strength?

[Nested calibration across market states](ADAPTIVE_RESULTS.md) compares
a state-dependent combination of static and 20/80/160-round predictions
against fixed 20 rounds and the Transformer blend. The [P11 test](ADAPTIVE.md)
found no stable advantage over both. The blend retained its lead on
the 2023–26 rolling panel.
