# P10 • Static combinations and residual trees

See the [frozen design](RESIDUALS.md) for the test family and scope.

## Findings

The static offset plus an L1 tree beat a direct L1 tree on average in
both main samples. **The incremental gain over the static forecast failed
the replication criterion.** These are retrospective tests on previously
studied panels. They leave the released model and forward protocol unchanged.

All figures are MAE in bp on the next 24 hours of signed funding.
The final columns subtract the residual model from each reference and give
paired 98.75% intervals for the four primary contrasts.

| Sample | Days | Unique targets | Direct | Static | Static + tree | Gain vs direct | Gain vs static |
|---|---:|---:|---:|---:|---:|---|---|
| Rolling, May 2023–Dec 2026 | 1,341 | 127,343 | 2.0126 | 1.8751 | 1.8355 | 0.1771 [0.0665, 0.3278] | 0.0396 [0.0271, 0.0516] |
| New tickers, Jul 2021–Dec 2022 | 541 | 24,009 | 5.7944 | 5.1671 | 5.1482 | 0.6462 [0.0387, 1.5210] | 0.0189 [−0.0530, 0.0780] |

The rolling result holds in all ten overlapping split orientations and
against static in all 22 calendar windows. On new tickers the full model
beats direct on only 267 of 541 days. The direct contrast interval widens to
[−0.0282, 1.5226] with 61-day blocks. Requiring five tickers per venue
leaves 385 days and reduces that contrast to 0.0789 [−0.0931, 0.2816]
(nominal 95%). Both the dates and ticker mix change.

### How the offset helps

1. **Preserving the funding level.** The static forecast alone accounts
   arithmetically for 77.7% and 97.1% of the full improvement over direct.
   Feeding the identical forecast to the tree as an extra feature gives
   2.0112 and 5.7986. An additive offset carries the level through to the
   output even when the tree puts very different magnitudes in one leaf.
2. **Large moves matter.** Static predictions outside the training label
   range have 2.75% and 1.91% of evaluation weight, contributing 65.9% and
   60.2% of the direct-model gap. Clipping final predictions to that range
   gives 1.8749 and 5.3100. The gap persists within range. This is a
   conditional breakdown. It cannot isolate a causal effect of extrapolation.
3. **The correction can backfire.** In rolling data, beneficial changes
   save 0.2265 bp, wrong-direction moves cost 0.1711 and excessive
   overshoots cost 0.0158. On new tickers the corresponding values are
   0.4326, 0.3805 and 0.0332. In 2021 the correction raises MAE by
   0.1049 bp. In 2022 it lowers MAE by 0.0827 bp. A shuffle of training
   residuals erases 0.0304 bp of performance in rolling data but only
   0.0033 bp on new tickers. A single permutation is a diagnostic.
4. **Precision of the weights.** A residual tree on equal weights performs
   competitively in both panels. The fitted weights alone outperform equal
   weights, but the tree can compensate. The nominal 95% intervals for
   equal plus tree minus fitted plus tree include zero on both panels.

| Controlled variant | Rolling | New tickers |
|---|---:|---:|
| Yesterday + tree | 1.8824 | 5.3882 |
| Three times last 8 h + tree | 1.9185 | 5.3672 |
| Equal weights + tree | 1.8294 | 5.2792 |
| Refit without last 8 h anchor + tree | 1.8485 | 5.2829 |
| Fitted static + daily-only tree | 1.8434 | 5.1357 |
| Fitted static + ridge | 2.0738 | 5.9692 |
| Fitted static + shuffled residual tree | 1.8659 | 5.1514 |
| Fitted static + 20 / 80 / 160 rounds | 1.8334 / 1.8306 / 1.8355 | 5.1051 / 5.1280 / 5.1482 |
| Archived Transformer | 1.8248 | 5.2179 |
| Archived joint tree | 1.8336 | 5.2725 |
| Archived 50/50 blend | 1.8079 | 5.1687 |

The blend leads the residual tree in rolling data by 0.0277 bp
[0.0119, 0.0480]. On new tickers the residual tree leads by 0.0205 bp
[−0.0934, 0.1569]. These intervals are nominal 95%. The archived
comparisons average losses over seeds. The blend is formed before scoring.

### Transfer checks

| Target panel | Days | Direct | Static | Static + tree |
|---|---:|---:|---:|---:|
| 2020–22 Binance new, Binance training only | 934 | 7.0982 | 6.3036 | 6.2401 |
| 2021–22 matched controls | 541 | 2.0465 | 2.0123 | 2.0141 |
| 2021–22 KuCoin new | 541 | 5.0386 | 4.9603 | 4.9273 |
| 2021–22 KuCoin controls | 541 | 3.4641 | 3.3124 | 3.3351 |
| 2021–22 Deribit inverse rate proxy | 541 | 1.6858 | 1.2841 | 1.4428 |
| May–Jun 2025, 24 families | 61 | 1.7280 | 1.7021 | 1.6880 |
| Nov–Dec 2026, 54 families | 61 | 8.0974 | 7.4277 | 7.2412 |
| Nov–Dec 2026, 127 fresh families | 61 | 5.1285 | 4.7342 | 4.5091 |

The two 2026 panels share dates and training data. The residual lowers
MAE on Binance, Bybit, MEXC and OKX in both, though 61 days give limited
time coverage. On Deribit the correction hurts by 0.1587 bp
[0.0978, 0.2190] on two inverse contracts with hourly rate proxies.
KuCoin uses a 04 UTC boundary. No interval accounts for selection across
these exploratory comparisons. Ticker identity, incomplete archives and
concentrated observations limit generalization. These forecasts do not
measure trading returns.

### Exploratory check on correction size

The 20 and 80 round checkpoints were planned. Comparing each one to
static after inspecting the full model is exploratory. At 20 rounds,
the gain over static is 0.0417 [0.0350, 0.0490] in rolling data and
0.0620 [0.0327, 0.0889] on new tickers (nominal 95%). Both remain
positive at the other block lengths. The shorter correction also improves
on static by 0.0805 on new KuCoin tickers and 0.0249 on the 2025 test,
but raises error by 0.0857 on Deribit. At 160 rounds both four-venue
2026 panels improve further. There is no universal best budget.

For new tickers the mean absolute correction grows from 0.4781 to
0.9173 bp between 20 and 160 rounds. The gross benefit increases by
0.1718 bp while the combined cost of errors rises by 0.2149 bp. In the
127-family test the corresponding changes are +0.2460 and +0.1514 bp.
This breakdown explains the reversal in net performance. It does not
identify a deployable rule for choosing the number of rounds.

## Offline replication

Use the [reference environment](p9-requirements.txt). Keep the following
inputs under a single root, here called `runs`. The paths refer to local
snapshots, not data distributed with the repository.

| Path under root | Contents |
|---|---|
| P6/daily.csv.gz | [Rolling panel](REPLICATION.md) |
| P8/runs, P8/results | [Split forecasts and scores](FUSION.md) |
| P9-A/data/daily.csv.gz, P9-A/fits, P9-A/results | [Historical panel, predictions and scores](HISTORICAL_RESULTS.md) |
| P3/dev.csv.gz, P3/held.csv.gz, P4/early.csv.gz, P4/late.csv.gz, P4/fresh.csv.gz | [Transfer panels](ABLATION.md) |

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python residuals.py runs runs/P10/fits
    python residuals.py runs runs/P10/fits --extra
    python residual_score.py runs runs/P10/results

To shard either training command, run it with `--workers 5 --worker i`
for each integer i from 0 to 4. Use an empty output folder for a new
experiment. The same run can resume after interruption. Outputs include
per-row predictions, split manifests, daily MAE, weights, paired intervals,
additive gain contributions and leave-one-ticker results. Positive contrasts
in intervals.csv favor fixed unless labeled A_vs_B, which gives loss A
minus loss B. Direct vs static, direct vs clipped, static vs shorter trees
and median daily gains are post hoc diagnostics. The gains.csv entries are **contributions**, so
divide by weight for a subgroup mean. The training residual is computed on
the same rows that fit the static weights. No held-out target enters fitting.
