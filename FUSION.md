# Do forecast blends generalize to different asset splits?

Use the same two-venue intraday daily.csv.gz and the 48 family names from
the [replication guide](REPLICATION.md). Start with a new output root.
The commands below do not require the saved weights from other stages.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    for draw in 801 802 803 804 805; do
        python random_panels.py runs/daily.csv.gz original.json runs/p8 "$draw"
    done
    python fusion_score.py runs/p8 original.json runs/p8stats
    python fusion_audit.py runs/daily.csv.gz runs/p8 original.json runs/p8stats

The five draw commands can run concurrently with one process per draw.
Keep thread counts and library versions fixed. The training script resumes
completed folds under matching code and data hashes. Restart in a new
directory if the environment changes. Outputs include out-of-fold forecasts,
timings, membership and matched-key hashes. This study discards fitted weights.

## Pairing

Each NumPy generator permutes the sorted family list once. Split in half,
then swap halves. Each asset is tested five times. The ten orientations
share dates and reuse observations across models. Fit the same four past
months and test the next two months as in [rolling](ROLLING.md). Match
training keys across venues. Use the same test observations for every model.
All models use only seven prior contract-days for inference. The SD switch
uses prior volatility. These are fixed retrospective settings from earlier
studies, including October 2026 model selection. There is no test-fold tuning.

## Comparators

| Column | Procedure |
|---|---|
| net | Mean absolute loss over individual seeds 17, 29 and 43 |
| joint | Six-output boosted tree, five anchor logits plus correction |
| mix | Average one net and joint 50/50, then average losses over seeds |
| two_net | Average the two predictions for each of three seed pairs, then average losses |
| two_tree | Average joint and the raw-feature joint tree |
| bag_tree | Average joint and an alternative using 80% feature sampling per tree |
| raw_mix | Same as mix using the raw-feature tree |
| balanced_mix | Mean loss across all six one-net, one-tree pairs using joint and raw |
| net3 | Mean prediction over three seeds |
| mix3 | 50/50 mean of net3 and joint, four fits in total |
| switch | Net for prior seven-day SD at least 5 bp, joint elsewhere |

The raw variant has exactly 49 inputs, as does the network. The primary
tree adds lag differences and summaries. The other references are previous
day, median, last eight hours times three, equal or fitted static convex
weights, AR(1), ridge, direct L1 LightGBM, and static combination with an
L1 tree correction. The joint model uses 160 rounds of six trees. Its
short checkpoint uses 26 rounds (156 trees). Smooth direct models use
160 and 960 rounds, matching the joint loss and positive curvature
surrogate with unit output Jacobian. All trees have up to 15 leaves
and learning rate 0.05. Fixed settings eliminate new tuning differences.
Equal tree counts and equal ensemble sizes do not ensure equal compute.
Times cover all reference models together and the three neural fits
together, including inference. Do not read them as per-model costs.

## Scoring

Compute each forecast before taking absolute errors. For each split,
average available family and source losses within venue-day, then venues
within day. Average panels per date before resampling common dates. For
regimes with sparse data, only available venues and panels contribute
on each active day. Equal weights apply to dates. The paired bootstrap
uses 10,000 circular draws with seed 17 and blocks of 14 days, with 7,
28 and 61 day sensitivity on the complete period. The two primary contrasts
use 97.5% two-sided intervals each (Bonferroni for two tests). Other
intervals are descriptive 95% intervals. No claim of simultaneous coverage
over years, split orientations, subgroups or all model comparisons.

- intervals.csv lists left minus right MAE. Positive favors the right model.
  Scope all is the primary evaluation. 801A and 801B are orientations.
  Scope 801 averages those two, and four-digit numbers denote years.
- For a full-period replication, mix must beat both joint and net in at
  least eight common orientations and both aggregate lower bounds must
  be positive. Apply the same check in 2026 and require positive aggregate
  gains each year before calling it stable over time. The first year starts
  in May. The last year is a subset, not independent future data.
- splits.csv and panel_daily.csv.gz support orientation-level diagnostics.
  leave_one.csv recomputes means after excluding each test family from
  scoring, without changing the training sets. Keep other panels unchanged.
- fusion_audit.py reconstructs eligible rows and matched training keys
  from the panel. Its cancellation measure is the mean component absolute
  error minus the blend error. For equally weighted forecasts this equals
  the smaller absolute error when signed errors have opposite signs and
  zero otherwise. It measures offsetting errors, not superiority over the
  better model. contributions.csv uses full-panel denominators.
