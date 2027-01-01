# FundingFormer

Research code for next-day perpetual funding forecasts. The repository
includes training, matched evaluation and offline examples. Exchange data
and market-trained weights are not bundled. The MIT license covers the code.

## Adaptive intraday model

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

## Daily transfer benchmark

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

## Run offline

Python 3.10 or 3.11. LightGBM may need the OpenMP runtime on macOS.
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

## Models and evidence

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

The [fixed 90-day protocol](P9.md), [runtime commitments](P9_RUN.md)
and [model card](MODEL_CARD.md) cover a separate 2027 forward evaluation.
The historical rolling scores do not establish forward performance.

## Earlier markets and unseen assets

[2020–2022 historical transfer](HISTORICAL_RESULTS.md) tests the blend on
held-out tickers and additional venues. Its mean gain over the network
was inconclusive under the [fixed historical protocol](HISTORICAL.md).
