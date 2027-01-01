# P9-A historical transfer protocol

Fixed on 2027-01-01 UTC after feasibility and partial coverage checks,
before fitting or scoring. This is an internal retrospective design. It
leaves the separate P9 forward protocol and its records untouched.

## Scope

Read public venue histories directly. Collect January 2020 through December
2022 including the boundary at 2023-01-01 00 UTC. Analysis stops before
2022-12-25, the first P5/P6 warm-up date. Exclude any evaluation day ending
at or after that boundary. Archive acquisition failures and missing periods.
No backfilling from other venues, clipping, imputation, or hyperparameter
selection. Names in archive_a.json are a fixed convenience sample, not the
population of listings. Restrict to the specified venue-native contracts.

- Training pool of 24 familiar families disjoint from all evaluation assets.
- Eight familiar evaluation families test transfer across time.
- 48 candidate tickers absent from the earlier model panels test joint time
  and asset transfer. The strict sensitivity removes ANT BEL CTK FIDA GTC
  HNT HOT MTL RIF VTHO, also seen in the P1 broad inventory. This is
  ticker-based separation without a guarantee about all economic aliases.
- Binance and Bybit linear USDT contracts are the reference venues.
  KuCoin USDT linear contracts test venue transfer from those two sources.
  KuCoin appeared as a possible training source in early development.
  Deribit BTC and ETH inverse perpetuals are an additional, separately
  reported stress test. Use hourly interest_1h sums, never overlapping
  eight-hour rates. They are rate proxies, not comparable cash flows.

Use the P8 regular grid, normalizing within 60 seconds. Require a starting
tick and a full uniform day of 3, 4, 6, 8, 12 or 24 observations. Use UTC
midnight blocks for Binance, Bybit and Deribit. Use 04 UTC for KuCoin's
04/12/20 grid, keeping its own target history. Exclude invalid grids and
all windows interrupted in the seven prior days. Use only previously
closed labels for fitting. Report coverage by venue and family.

## Fitting and estimands

Starting May 2020, roll every two months. Fit from scratch on the preceding
four calendar months, with the seven-day history preceding each label.
Run the fixed P8 implementation including three network seeds, engineered
joint LightGBM, direct and shorter tree controls. Use identical training
and evaluation rows across methods. No 2026 weights. For the matched study
intersect training family-date keys across Binance and Bybit, train one
model suite per venue and average their losses on every target. Require
at least four training families and 300 paired training rows per fold.
This can leave early folds unavailable. As a separate longer time control,
repeat using all available Binance training rows only with the same minima.
No KuCoin or Deribit training. Never compare unpaired model scores.

The primary test is matched-source performance on new tickers on Binance
and Bybit. Require both target venues to be represented each scored day.
The earliest date with eligible data is determined by the rule above.
Require at least 180 scored days, ten evaluated new tickers and 1,000
unique venue-family-days to draw a primary conclusion. Score equal-weight
network and joint-tree predictions separately for each seed, then average
absolute errors across seeds and training sources, assets per venue-day,
venues and dates in that order. Use each venue's own history. Compare to
one network (mean seed loss) and the joint tree. Both component-minus-blend
97.5% two-sided percentile interval lower bounds must exceed zero to call
replication. Resample paired dates over the calendar between first and last
eligible dates with 14-day circular blocks, 10,000 draws, seed 17. Missing
dates carry zero weight. Sensitivities use 7, 28 and 61 days.

Report familiar tickers, strict new tickers, individual venues, years,
seeds, leave-one-family-out scores, same-class ensembles and training
controls descriptively. No pooling of different venue clocks, contract
types or panels into the primary comparison. Check cross-venue overlap
by restricting to common family-date keys as a sensitivity. Do not claim
future replication, causal mechanisms or profitability from this study.
