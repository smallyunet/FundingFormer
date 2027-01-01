# Can a better-trained encoder outperform LightGBM?

This experiment selects **one configuration per model class** across all four
target venues, then evaluates that pair on new dates and new asset families.
It estimates the performance of two forecasting procedures. Several things
change with the architecture, so the result cannot isolate the value of attention.

### Input

Each row is a complete UTC contract-day. Use the same venue, id, fam, date and
bp columns as the [daily benchmark](README.md). Also supply r0, r1, r2 in bp
and n0, n1, n2 as integer payment counts. These are the three successive eight-hour
intervals (00,08], (08,16], (16,24] UTC. Require bp = r0 + r1 + r2. Missing
contract-days must be omitted. A bin without an event in an independently
accepted day has count and sum zero. The study excludes days with no events.
Audit contract identity, units, lifecycle and payment completeness upstream.

This particular protocol assumes 2026 data and targets binance, bybit, mexc
and okx. Source matches can include additional venues. Input data and artifacts
stay local. The generated example uses venue names only as labels.

### Commands

From a fresh environment with the [requirements](requirements.txt) installed:

```sh
python -m unittest -v test_benchmark test_study
python study_data.py --demo runs/panel
python study.py runs/panel/dev.csv.gz runs/search
python confirm.py fit runs/panel/dev.csv.gz runs/search/lock.json runs/models
python confirm.py score runs/panel/held.csv.gz runs/models runs/test
```

For real data replace the second command with
`python study_data.py --data intraday.csv.gz runs/panel`. Use new directories
on every run. CPU is the default. Keep the same software environment between stages.
Only run the final command after freezing the protocol. For a controlled study,
keep the held file separate until all decisions are final. File hashes detect
accidental changes, not deliberate tampering.

### Splits and selection

Hash by family as in the daily benchmark. Train through September 30 on folds
0–5. Validation uses October and folds 6–7. Test uses November and December and
folds 8–9. Seven days of context precede the first test label. A sample cannot
cross a missing day or contract boundary. Models never receive the current
target's rate or payment count. The evaluation is retrospective and assumes
the last payment at the forecast boundary was known.

Each forecast uses seven tokens. The daily encoder sees one sum per day.
Intraday encoders project a day of seven fields into a token, preserving the
order of the three intraday bins. Encoder-only attention spans the completed
history. The final token feeds the forecast head.

| Variant | Input | Forecast head |
| --- | --- | --- |
| nano | Daily | Original 100,609 parameter encoder and median correction |
| daily | Daily | Mixture and correction |
| plain | Intraday | Median correction |
| patch | Intraday | Mixture and correction |

The last three variants use two layers, width 32, four heads and feedforward
width 64. The mixture head blends persistence, median, mean, three times the
latest eight-hour payment total and zero with softmax weights, then adds a
learned correction. In daily mode the fourth anchor repeats persistence.
The intraday extrapolation is an input to the mixture, not a known payment.

- AdamW, learning rate 0.0005 or 0.002, batch size 512, gradient norm capped at
  one. Smooth absolute loss sqrt(error² + 0.01). Check every five epochs up
  to 40. This differs from the original five-epoch benchmark in loss, batch
  size and panel construction. Use within-study learning curves for comparisons.
- LightGBM L1, 7 or 15 leaves, learning rate 0.05 or 0.12, 20 to 160 rounds
  in steps of 20. Daily features or intraday features with first differences
  and daily summary statistics. Same raw information is available to both
  searches. Equal numbers of candidate checkpoints do not imply equal compute.

The search records 1,024 validation scores (two classes × eight variants ×
eight checkpoints × four venues × two sources). Seed 17 selects the lowest
average validation MAE. The lock records the development digest, code hashes,
chosen settings and seeds. Refit on training only. The seed affects source
sampling and neural training. S uses the same training set for all seeds.
Saved checkpoints are reloaded and checked on validation inputs before scoring.

### Reading the output

In result.csv, **delta = Transformer MAE − LightGBM MAE** in basis points.
Negative favors the Transformer. Average losses over available families within
a venue-day, then equally across venues, sources, seeds and dates. daily.csv
contains the underlying matched losses. Repeated seeds are not independent
market dates. The 95% intervals resample dates jointly with circular moving
blocks (10,000 replicates, primary length seven days, sensitivity three and
fourteen). They do not measure uncertainty about other markets, model
selection or future regimes. A short panel can be sensitive to individual dates.
