# P11 • Adaptive residual strength across funding markets

[Design and decision rule](ADAPTIVE.md) · [P10 inputs](RESIDUAL_RESULTS.md)

**Adaptive corrections did not reliably beat either benchmark across
panels.** Weighting by state helped slightly relative to fitting one
weight vector per window. Fixed 20 rounds matched or slightly improved
the primary point estimates. The Transformer blend led on rolling data.

## Main evidence

MAE of next-day cumulative funding in bp. Positive gains favor adaptive.
Each gain has a two-sided 98.75% interval from 10,000 paired 14-day
circular block draws. Zero of four lower bounds exceeded zero.

| Sample | Days | Targets | Adaptive | Fixed 20 | 50/50 blend | Gain vs fixed 20 | Gain vs blend |
|---|---:|---:|---:|---:|---:|---|---|
| 2023–26 rolling | 1,341 | 127,343 | 1.83352 | 1.83343 | 1.80788 | −0.00010 [−0.00304, 0.00292] | −0.02565 [−0.05367, −0.00448] |
| 2021–22 new tickers | 541 | 24,009 | 5.10816 | 5.10514 | 5.16869 | −0.00302 [−0.02241, 0.01742] | 0.06053 [−0.08858, 0.27349] |

Results held qualitatively at 7, 28 and 61 days. Adaptive beat fixed 20
in five of ten overlapping rolling orientations and 11 of 22 windows.
The blend beat adaptive in every orientation and 16 of 22 rolling windows.
Removing any single rolling ticker left the blend ahead. On early data,
requiring at least five tickers per venue left 385 days and reversed
the estimated gain over the blend to −0.07122 bp. This restriction
also changes the evaluation period.

## What did calibration learn?

| Calibration or comparator | Rolling | New tickers |
|---|---:|---:|
| Static only | 1.87510 | 5.16710 |
| Single pooled weight vector per fit | 1.83526 | 5.11089 |
| Three volatility bins | 1.83400 | 5.11173 |
| Six states (primary) | 1.83352 | 5.10816 |
| Permuted validation states | 1.83615 | 5.11687 |
| State-specific scalar on 20 rounds | 1.83801 | 5.11130 |
| Mean of 20 and 160 round predictions | 1.82854 | 5.11296 |
| One Transformer, mean loss over seeds | 1.82475 | 5.21793 |
| Blend using the mean of three network predictions | 1.80345 | 5.15849 |

Evaluation-weighted shares on static, 20, 80 and 160 rounds were
20.4/61.1/5.4/13.1% in rolling data and 36.7/52.1/3.4/7.9% on early
tickers (rounded). Relative to pooled calibration the improvement was
0.00173 [0.00061, 0.00296] and 0.00273 [−0.00186, 0.00733] bp.
The six-state policy beat a single shuffled-label control on both
samples. The additional gain over three volatility bins was uncertain.

An exploratory breakdown pools the two intraday states in each SD bin.
In rolling data, SD below 1 bp accounted for 37.9% of the weight. Here
adaptive lost 0.00389 bp to fixed 20. At SD of at least 5 bp it gained
0.02352 bp on 6.18% of the weight. The net contributions almost cancel.
In that high-SD slice the blend beat adaptive by 0.39042 bp, accounting
for 0.02415 bp of the total 0.02565 bp gap. Early high-SD rows instead
favored adaptive over the blend by 0.21840 bp with substantial uncertainty.

The [supplementary market-wide analysis](BREADTH.md) used lagged volatility
of eligible training families on each source venue. Conditioning only on
the market flag scored 1.83558 and 5.11153. Crossing the flag with
contract volatility scored 1.83454 and 5.10801. Neither improved on
fixed 20 in either panel.

## Transfer checks

| Held-out targets | Days | Adaptive | Fixed 20 | 50/50 blend |
|---|---:|---:|---:|---:|
| Binance new, Binance-only fit, 2020–22 | 934 | 6.18928 | 6.16840 | 6.18305 |
| Matched familiar tickers, 2021–22 | 541 | 1.97612 | 1.97116 | 1.95380 |
| KuCoin new, 2021–22 | 541 | 4.89167 | 4.87980 | 4.79771 |
| Deribit inverse rate proxy, 2021–22 | 541 | 1.33368 | 1.36978 | 1.32830 |
| Two venues, May–Jun 2025 | 61 | 1.67912 | 1.67724 | 1.67964 |
| Four venues, Nov–Dec 2026, 54 families | 61 | 7.25582 | 7.31184 | 7.29616 |
| Same months, 127 additional families | 61 | 4.53322 | 4.60378 | 4.42942 |

Adaptive beat fixed 20 on both four-venue panels. Its blend contrast
was uncertain on 54 families (+0.04034 [−0.05706, 0.15404]) and negative
on the other 127 (−0.10381 [−0.21733, −0.01158]). These two groups share
dates and training data. Both also had lower MAE with fixed 160 than
with adaptive. KuCoin uses a 04 UTC boundary and Deribit uses hourly
proxies for two inverse contracts.

All secondary intervals are nominal 95%. These are historically selected
panels. Splits, seeds and sources share targets. Blocks quantify calendar
variation conditional on the fits. Results cannot establish equivalence,
prospective accuracy or trading performance. The P9 pilot remains stopped.

## Offline reproduction

Use the [reference environment](p9-requirements.txt), P10 input layout
and completed P10 fits and results. The local data root in this example
is `runs`. Use a new output directory when inputs or code change.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python adaptive.py runs runs/P11/fits --extra
    python adaptive.py runs runs/P11/fits
    python adaptive_score.py runs runs/P11/results

For a five-way run, append `--workers 5 --worker i` to each fit command
for each integer i from 0 to 4. Both commands must finish before scoring.
The transfer command trains the joint LightGBM and all three networks on
identical matched data for each source with seed 17 for data pairing.
Other comparisons reuse archived forecasts, with two spot refits of the
blend components. All four residual checkpoints, including the static
forecast at zero rounds, are independently refitted and checked against
the P10 archive.

- Each fit saves the predictions and a JSON manifest with inner and outer
  training keys, cutoffs, calibration sample counts, weights and hashes.
- The scorer checks the forecasts against the manifests and the daily
  P10 baseline losses. It writes daily losses per panel, mae.csv,
  intervals.csv, breakdown.csv, audit.csv and leave_one.csv.
- In intervals.csv a single model name means its MAE minus adaptive MAE.
  A_vs_B means MAE of A minus MAE of B. In breakdown.csv the contribution
  columns use the original weights, while model columns are conditional
  means. State codes 0–5 are ordered by increasing volatility, with the
  intraday shift active in odd states. The move column is the absolute
  distance from the static forecast. The change column measures the
  absolute difference from pooled calibration.

For the exploratory check after scoring the main run, use these commands.

    python breadth.py runs runs/P11/breadth
    python breadth.py runs runs/P11/breadth --score
