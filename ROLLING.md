# When does the adaptive encoder beat a combination tree?

Use the [study contract-day schema](STUDY.md) for Binance and Bybit, from
25 December 2022 through 31 December 2026 inclusive. Include the closing
settlement at 00:00 UTC on 1 January 2027 in the last day. Omit incomplete
days. Use one ID per venue and family. Supply a JSON object whose
external_train and external_test fields are space-separated disjoint
family lists.

    python rolling.py daily.csv.gz families.json runs/rolling
    python regimes.py runs/rolling runs/conditions

Use new directories. The first four months of 2023 train the first model.
Every two calendar months, train from scratch on the preceding four months.
The 22 test folds cover May 2023 to December 2026 without overlap. The
input to each prediction contains the seven previous complete contract-days,
including earlier observations in the current test fold when available.

## Models and matching

Use the [combination settings](COMBINATION.md) for joint, direct, static
combination with a tree correction (fixed), and the adaptive Transformer.
Match training rows by family and date across both venues. With two venues,
each training source can be fit once per fold and evaluated on both targets.
S denotes same venue, X the other venue. Average neural absolute losses
across seeds 17, 29 and 43. This evaluates a typical fit, not an ensemble.
Trees are deterministic. Save keys, model files and paired predictions.

## Observable conditions

All labels precede the forecast target. Local volatility is the population
standard deviation of the last seven daily funding sums, in bp. Low is
below 1, mid is 1 to below 5, high is at least 5. Market is active when
the cross-sectional median local volatility across eligible test contracts
is at least 1 bp. The cross section assumes current panel membership and
the full previous day's data are available at scoring time. Extreme
means at least one absolute daily sum of 10 bp or more in that week.
Sign uses the previous day. Fast means more than three settlements that day.
The switch uses the net only for high local volatility and joint elsewhere.

## Reading the outputs

In summary.csv each group averages available families and sources within
venue-day, available venues per day, then active dates equally. Each target
counts once across sources and seeds. The gap is joint MAE minus net MAE.
Positive favors the net. Special rows contain differences instead of model
levels. switch_gain compares joint with the switch over the full panel.
net_minus_switch compares the net with the switch. high_minus_low compares the two conditional gaps, which may use different
dates. vs_direct and vs_fixed replace joint with the indicated comparator.

Resample the complete calendar in circular 14-day blocks for paired
percentile intervals (10,000 draws, sensitivity at 7 and 28 days). Days
without a group contribute no weight to that conditional mean. Suppress
intervals when at least one percent of draws lack support. These intervals
are descriptive and unadjusted. Look for positive lower bounds overall
and in 2026, at least 60 active days in each, and positive gaps on both
venues. The later year is a subset of the overall period. This historical
screen does not establish prospective performance or trading profitability.
