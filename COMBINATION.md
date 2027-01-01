# Forecast combination with boosted trees

Use LightGBM 4.x and the [study input schema](STUDY.md). For each of
2023–2025 provide Jan–Apr training targets and May–Jun test targets on
Binance and Bybit, with seven extra days of past inputs in each file.
Keep the training and test asset families disjoint. For 2026 use the
[ablation panels](ABLATION.md) in their original order.

    python combination.py 2023 runs/fit23 early23.csv.gz late23.csv.gz
    python combination.py 2024 runs/fit24 early24.csv.gz late24.csv.gz
    python combination.py 2025 runs/fit25 early25.csv.gz late25.csv.gz
    python combination.py 2026 runs/fit26 dev.csv.gz held.csv.gz fresh.csv.gz
    python combination_score.py runs

Use fresh output directories. Every period starts from scratch. The paired
runs use the study's matched training keys and seeds. Identical ordered
training rows reuse deterministic tree fits within a venue. The trees
column points to the corresponding model directory. Each model directory
also contains training keys and a neural checkpoint.

## Predictions

All combinations use the previous day, seven-day median, seven-day mean,
three times the last eight-hour sum, and zero. The main comparison is
**joint vs net**. Both predict softmax-weighted anchors plus three times
a scalar correction, minimizing sqrt(error² + 0.01) in bp.

- joint uses a custom LightGBM objective. Each round fits six trees, one
  per logit and one for the correction. For error e and output Jacobian J,
  use gradient J e / sqrt(e² + 0.01) and positive diagonal curvature proxy
  J² / sqrt(e² + 0.01) + |gradient| + 0.0001. The proxy stabilizes updates
  where the true second derivative can be negative.
- net is the study's adaptive patch encoder trained for ten epochs.
- gate fits five logits without correction. staged adds an L1 LightGBM
  regression on the gate's in-sample training residuals. No test labels
  enter either stage.
- combo learns constant nonnegative weights summing to one by smooth
  absolute loss. static_tree and ridge add respectively L1 LightGBM and
  standardized ridge (penalty 1, unpenalized intercept) residuals.
- tree is the direct L1 LightGBM baseline.

Trees receive the study intraday features, including derived differences
and summaries of the same seven days. Each boosting fit uses 160 rounds,
15 leaves and learning rate 0.05. Joint and staged have up to 960 trees
versus 160 for direct regression. Training costs and optimizers differ.
These are fixed settings, without separate tuning for each method.

## Reading results

Folders are named by year suffix and zero-based test file index. The
_common suffix restricts evaluation to families with complete targets on
both venues across all three May–June periods. Training stays unchanged.
MAE averages available families per day and venue, then venues, matched
sources, seeds and dates equally. In paired.csv gap = model MAE minus
reference MAE. Positive values favor the reference. Wins count days
favoring the reference. Use paired circular blocks of seven dates (10,000
draws, sensitivity at three and fourteen). Intervals are descriptive and
unadjusted. Require positive lower 95% bounds for joint minus net in both
2023 and 2024 to claim a clear Transformer advantage across the new periods.
