# FundingFormer

[**Hugging Face**](https://huggingface.co/smallyuhf/FundingFormer) ·
[**Download RC1**](https://huggingface.co/smallyuhf/FundingFormer/resolve/2bb40cd2fc8656b3db151a7c8b0d766ffdd674c6/FundingFormer-0.1.0-rc1.zip) ·
[Model card](MODEL_CARD.md) · [Example input](examples/example.csv) · [Expected output](examples/expected.json)

Forecast the next 24 hours of cumulative funding from seven days of
perpetual futures settlements. The **0.1.0-rc1** release covers 48 base
tickers on Binance and Bybit. It includes 12 Transformer checkpoints
(17,766 parameters each), eight LightGBM models and a CPU example.

## Run a pretrained forecast

Use Python 3.10 or 3.11. On macOS, install OpenMP with `brew install libomp` if needed. On Apple
Silicon the release requirements pin PyTorch 2.0.1 and LightGBM 4.6.0 to
avoid loading two OpenMP runtimes in the same process.

```sh
git clone https://github.com/smallyunet/FundingFormer.git
cd FundingFormer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r release-requirements.txt
python example.py --download
```

The first run downloads the public bundle without credentials. The loader
checks each model and its manifest against [the frozen SHA-256 list](P9.lock.json)
and saves them in `weights/`. Run `python example.py` again offline.
To skip Git, use the [self-contained ZIP instructions](MODEL_CARD.md#try-the-model).

**Example** · The synthetic Binance BTC history ends at the opening of
January 1, 2027 UTC. Forecasts are signed basis points for that day.

| Training source | Transformer (seed 17) | Adaptive tree | 50/50 blend |
| --- | ---: | ---: | ---: |
| Binance (S) | 1.91256 | 1.47120 | **1.69188** |
| Bybit (X) | 2.14128 | 1.80285 | **1.97206** |

Both predictions use the same input contract. The loader selects weights
trained on the opposite half of the asset roster. These numbers illustrate
the API and do not measure accuracy or trading profit.

### Bring your own data

Use the [CSV template](examples/example.csv) with seven consecutive UTC
dates, oldest first. Each row contains a venue, contract ID, ticker, date,
daily total in bp, three eight-hour sums in bp and three payment counts.
Include each closing settlement exactly once. See the [schema and supported
tickers](MODEL_CARD.md#input-contract) for details. Run
`python example.py my_history.csv` or use the local Python API.

```python
from example import forecast

result = forecast("examples/example.csv", "weights")
print(result["day"], result["unit"])                # 2027-01-01 bp
print(round(result["predictions"]["S"]["blend17"], 5))  # 1.69188
```

## Research results

How much of the difference between a Transformer and a tree comes from the
prediction head? Both adaptive models combine the last day, seven-day
median, seven-day mean, three times the latest eight-hour total and zero,
then add a learned correction.

| Rolling evaluation · MAE in bp ↓ | Direct tree | Adaptive tree | Network | Equal blend |
| --- | ---: | ---: | ---: | ---: |
| [Repeated splits, 2023–2026](FUSION.md) | 2.01260 | 1.83362 | 1.82475 | 1.80788 |
| [Held-out tickers, 2021–2022 matched sample](HISTORICAL_RESULTS.md) | 5.79435 | 5.27249 | 5.21793 | 5.16869 |

These scores describe **separate rolling refits**. Each seed's forecast is
blended with the tree before averaging losses. The earlier holdout did
not confirm a reliable gain over the network. The published RC1 weights
were fitted on September–December 2026 targets and have no completed
prospective accuracy estimate. No raw exchange histories are distributed.
The [MIT license](LICENSE) covers the code. No separate reuse license
has been specified for the weights.

## Reproduce the research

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
