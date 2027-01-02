# P11 • Can market conditions determine how strongly to correct funding forecasts?

Retrospective internal protocol, frozen before P11 fits. P10 results and the
strength of its 20-round checkpoint are known. No new forward data. Reuse
[P10](RESIDUALS.md) outer samples without changes. Never learn from outer
test errors, including earlier test dates or other splits.

## Candidate

For each training source and outer window, use one P10 static forecast
and the same L1 residual tree at 20, 80 and 160 rounds. Predict a convex
combination of these four forecasts. Equivalently, multiply the first 20
round correction by 1 minus the static weight, the next 60 by the sum of
the 80 and 160 weights, and the remaining 80 by the 160 weight. This bounds
each multiplier in [0,1] and prevents later increments being amplified.

Fit weights only on out-of-fold predictions inside the training period.

1. Use the last two consecutive 28-calendar-day blocks ending on the last
   training date. For each block train on strictly earlier labels. Split
   families in two by alternating ranks of first observed training date,
   breaking ties alphabetically. Fit on the opposite half from validation.
   Require 60 fitting rows and at least one validation row per inner fit.
2. Fit a single global simplex vector on inner predictions by averaging
   sqrt(error² + 0.01) equally across dates and adding 0.01 times squared
   Euclidean distance to the 20-round vector. With fewer than 40 predictions
   or 10 dates use the 20-round vector. Refit the base models on the full
   outer training set after calibration.
3. Use only the target contract's seven completed days to describe its
   current market. Cross daily total SD (<1, 1 to <5, ≥5 bp) with an
   intraday shift indicator (absolute difference of yesterday and three
   times its last eight-hour sum greater than max(1 bp, SD)).
   For each of these six states repeat the weight fit with penalty 0.02
   toward the global vector. Shrink the result toward global with local
   share d/(d+14), d being distinct validation days in that state.
   Fall back to global below 20 rows or five dates. This six-state forecast
   is the single primary candidate. No updates using held-out labels.

## Evaluation

Primary panels are the 10 overlapping P8 orientations (2023–26) and the
matched P9-A new tickers (2021–22). Use identical targets and training
keys for the candidate, fixed 20 and the P8 blend. The blend averages
one Transformer and the joint tree 50/50 before taking absolute error,
then averages losses over seeds 17, 29, 43. Replay logged benchmarks and
fit missing blends using the same training sets and configuration.

Average absolute errors across available tickers and sources within
venue, split and date, then equally over venues, splits and complete dates.
Use comparator minus candidate in bp. Circular calendar blocks of 14 days,
10,000 draws, seed 17, paired across all models and split directions.
Require positive lower endpoints of all four two-sided 98.75% intervals
for replicated superiority over both references (Bonferroni family 5%).
Show 7, 28 and 61 day sensitivity. Overlap and prior selection preclude
claims about independent prospective performance.

Secondary diagnostics use nominal 95% intervals. Compare static, 80, 160,
a fixed 50/50 average of 20 and 160, global weights, volatility only,
a grid multiplier on the 20-round correction alone (0 to 1.5 by 0.1,
same calibration hierarchy and scalar penalties around 1 then global),
and a placebo with permuted inner state labels (seed 17). Compare individual
network seeds and the three-seed prediction average blend. Report weights,
gains by state, calendar window, year, source, target venue, split,
leave-one-ticker-out sensitivity and a five-ticker minimum per venue.
Report P9-A controls, longer Binance-only training, KuCoin and Deribit
separately, plus P3/P4 two- and four-venue transfer panels. These checks
cannot replace a failed primary contrast. Do not pool overlapping panels.
