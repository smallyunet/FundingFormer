# Rolling replication guide

This is a research implementation. It does not provide a downloadable
production forecast, a point-in-time market feed or an executable return
estimate. The offline demo in the README trains on generated series. Its
weights only exercise the interface.

## Prepare observations

Use your own authorized Binance and Bybit linear USDT perpetual settlements
from 2022-12-25 00:00 through 2027-01-01 00:00 UTC inclusive. Use one stable
ID per venue and asset, e.g. binance-BTC. The family strings in
[original.json](original.json) match base tickers. Verify contract identities,
lifecycle and payment units before combining sources. Provide decimal rates
and integer Unix milliseconds with the columns in the following header.

```csv
venue,id,fam,time_ms,rate
binance,binance-BTC,BTC,1671926400000,0.0001
```

The example row is illustrative. Each complete day needs a starting tick
and regularly spaced payments through the following midnight. Intraday mode
snaps ticks within 60 seconds of the hour. Daily-only mode uses 10 seconds.
The start tick is excluded from the sum. This historical grid check cannot
detect every systematic omission. Record download dates, source files and
revisions. The original research used exchange API histories, monthly archives
and a cached final boundary. Exact historical snapshots are not distributed.

```sh
python settlements.py events.csv runs/daily.csv.gz --intraday
python rolling.py runs/daily.csv.gz original.json runs/original
python regimes.py runs/original runs/regimes
python rolling_references.py runs/daily.csv.gz runs/original runs/references.csv
python extremes.py runs/daily.csv.gz runs/original runs/controls
python mechanisms.py runs/daily.csv.gz runs/original runs/controls runs/diagnostics
python extreme_score.py runs/diagnostics
```

Create the runs directory first if you skipped the demo. Repeat with
[reversed.json](reversed.json), changing **all** output directories and the
reference CSV path. This reverses training and target families on the same dates.
The two splits share observations in opposite roles. They are dependent.

The references file includes daily statistical baselines from benchmark.py.
lightgbm is the early daily-only tree, direct the later intraday baseline,
fixed the static mixture plus tree residual, convex the fitted static mixture
alone and equal its uniform counterpart. blend averages joint tree and network
predictions before computing each seed's loss. switch uses the network for
prior seven-day SD at least 5 bp and the joint tree elsewhere. Intervals
compare against the network and the joint tree, with 14-day date blocks.
The blend and reversed split are retrospective diagnostics. Architecture
settings were selected using October 2026 data. Earlier historical folds
cannot establish prospective selection performance. See [rolling](ROLLING.md)
and [extreme diagnostics](EXTREMES.md) for weighting and interpretation.

## Single forecast

For a fitted rolling checkpoint supply exactly seven consecutive complete rows
from the intraday CSV for one contract, oldest first, with the header. Output is
the predicted next UTC day's cumulative funding in bp. A positive value uses
the same sign convention as the input. Do not supply a target day.

```sh
python patch_forecast.py predict runs/original/2026-11-binance/net17.npz seven.csv
python patch_forecast.py predict runs/controls/2026-11-binance/uniform17.npz seven.csv --mixer uniform
```

Use --mixer flat for the flat MLP. Pick a training cutoff strictly preceding
the forecast day. A checkpoint stores parameters only. The CLI cannot verify
the vintage or the training universe from the weights.

The local review used macOS arm64, Python 3.10.4, NumPy 1.26.4, pandas 2.3.3,
SciPy 1.10.1, PyTorch 2.0.1 and LightGBM 4.6.0. The dependency ranges are
broader than the tested environment.
