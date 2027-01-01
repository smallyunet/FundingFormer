# Where does the forecast improvement come from?

Use the [study CSV schema](STUDY.md) and the same seven completed days of
history. Each test file needs its own seven-day warmup before the first target.
Keep one contract per venue, family and date. Supply separate candidate lists
for training and testing, with consistent family aliases across venues.

    python ablation.py dev.csv.gz models26
    python ablation_score.py held.csv.gz models26 original
    python ablation_score.py fresh.csv.gz models26 fresh26
    python ablation.py early.csv.gz models25 --external
    python ablation_score.py late.csv.gz models25 external25

Use new output directories. The first fit follows the study development split.
Both tests cover November and December 2026 on Binance, Bybit, MEXC and OKX.
Use disjoint families for the original and fresh panels. The scorer checks
against training families only. For the second fit, supply January through
April 2025 targets on Binance and Bybit and test on May and June 2025.
Train from scratch. No checkpoints move backward through time.

## Controls

Cross two encoders with three heads. Uniform mixing replaces query/key
attention with equal weights over all days, preserving value and output
projections, positions, residual paths and feed-forward layers. It has fewer
parameters. A flat two-hidden-layer MLP also receives all 49 values and
uses the median and adaptive heads.

All heads add a learned correction. The median head starts from the seven-day
median. Static and adaptive heads mix the last day, median, mean, three times
the latest eight-hour sum and zero using softmax. Static logits are shared
within a fitted model. Adaptive logits depend on each input. The correction
remains input-dependent even for static weights.

Fix the study winner's budget for each neural control (10 epochs, AdamW,
0.002, batch 512) and the intraday LightGBM configuration (15 leaves,
160 rounds, 0.05). Compare these procedures at fixed settings. Individual
controls may do better under separate tuning.

## Reading the outputs

Average absolute errors in bp over available families per venue-day, then
equally over venues, matched same/other venue training sources, seeds
17/29/43 and dates. Predictions repeated across fits are paired observations.
In contrasts.csv positive values mean lower error with the named component.

| Contrast | MAE difference |
|---|---|
| tree_gain | LightGBM minus full |
| attention_gain | uniform minus learned attention with adaptive weights |
| head_gain | median minus adaptive with attention |
| anchor_gain | median minus static with attention |
| dynamic_gain | static minus adaptive with attention |
| flat_gap | adaptive MLP minus full |
| interaction | head_gain minus the analogous gain under uniform mixing |

Report paired circular date-block percentile intervals (10,000 draws,
seven days, sensitivity at three and fourteen). These are descriptive,
without multiplicity adjustment. Require positive lower 95% bounds on
tree_gain in both new panels for a clear replication. Avoid pooling the
two periods. Inspect leave_one_out.csv for family concentration.
