# P10 • What does a residual tree add?

Retrospective design fixed before running the P10 ablations. P8 and P9-A
leaderboards were already known, including the favorable historical rank of
the fixed model. All tests reuse historical data. Leave P9 unchanged.

## Main questions

For the next 24 h signed funding sum in basis points, compare absolute errors
of three predictions on the very same rows.

- Direct fits an L1 LightGBM to the target.
- Convex fits nonnegative weights summing to one on yesterday, the 7-day
  median and mean, three times the latest 8-hour sum, and zero. Fit once per
  training cell with the existing smooth MAE solver in combination.py.
- Fixed adds an L1 LightGBM trained on the **in-sample** residual to convex.
  The two trees use the same 78 lag features, 15 leaves, 160 iterations,
  learning rate 0.05, seed 17. No test tuning or weight transfer.

Use the [P8](FUSION.md) rolling split grid and the [P9-A](HISTORICAL.md)
matched new-ticker sample as separate main panels. Refit all three.
Pair against archived keys, labels and predictions. Average losses within
venue and date across assets and training sources, equally across venues,
then P8 split directions and dates. Require both venues each day.
Use daily differences direct − fixed and convex − fixed. Claim replicated
improvement over **both** components only if all four two-sided 98.75%
intervals exclude zero in the positive direction (Bonferroni family 5%).
Circular 14-calendar-day blocks, 10,000 draws, seed 17, all splits and
methods kept together. Also report 7, 28 and 61 days. This quantifies
time variation conditional on these fits, without adjusting for prior
exploration or sampling a population of assets.

## Mechanisms and transfer (descriptive, nominal 95% intervals)

- Add the fitted anchor as a feature to direct. Compare output offsets
  based on yesterday alone, the latest 8 h times three, equal weights,
  or a refit excluding that latest anchor. Keep tree settings constant.
- Replace the correction with daily-only trees, standardized ridge on all
  features (penalty 0.01 times training size), or a tree trained after
  shuffling training residuals with seed 17. Compare 20/80/160 rounds.
- Cap the fixed prediction at training label bounds. Split by whether the
  convex prediction lies outside these bounds. Use past 7-day daily SD
  below 1, 1 to below 5, and at least 5 bp. Attribute contributions under
  original weights. Separate corrections moving away from the target,
  moving towards it but overshooting by more than twice the needed move,
  and beneficial moves. Report gross gains and costs.
- Compare with archived joint, Transformer and equal blend using the P8
  per-seed loss convention. Check years, venues, source, splits, leave-one
  ticker out, and at least five tickers per venue in P9-A.
- Separately test P9-A controls, KuCoin, Deribit proxy and the longer
  Binance-trained history. Also use P3 held and P4 fresh (four venues,
  same P3 development training), and P4 early to late (two venues).
  Match same/other training as in P4 with seed 17. These are overlapping
  stress checks. Do not pool them as independent replications.
