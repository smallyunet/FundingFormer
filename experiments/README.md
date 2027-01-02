# Funding history, network width and token resolution

[Working paper](https://research.smallyu.net/pdf/fundingformer.pdf) · [Standalone source and replication](https://research.smallyu.net/source/fundingformer.zip) · [Generated rows for Tables 12–15](supplement.tex)

Which changes help a forecaster that already combines five reference forecasts? Longer training histories helped on this retrospective panel. Increasing width under a common training schedule and splitting days into more tokens failed to improve the best network score. **RC2 still takes seven completed days.** These experiments refit models on historical samples. They do not evaluate the released weights.

| Experiment | Design and main finding | Outputs |
|---|---|---|
| [Lookback](lookback/) | November–December of 2023–26, 22,573 targets. Moving from 7 to 14 days lowered three-network MAE from 1.98594 to 1.95926 bp. Only seed 17 covered all six lengths. | [Scores](results/lookback/summary.csv) · [Ensembles](results/lookback/ensemble.csv) |
| [Training history](history/) | July–December 2026, 16,353 targets. With 14 input days, 4 to 24 training months lowered ensemble MAE from 1.53700 to 1.49970. At 36 months it was 1.49804. | [Scores](results/history/summary.csv) · [Paired contrasts](results/history/paired.csv) |
| [Width](width/) | Across the same four training lengths, 18K had the lowest network MAE. The tree beat every width on mean individual loss. At 36 months the 18K ensemble scored 1.49699 versus 1.50103 for the tree. Only 17 of 48 tickers improved. | [Scores](results/width/summary.csv) · [Contrasts](results/width/pairs.csv) · [Ticker sensitivity](results/width/assets.csv) |
| [Resolution](tokens/) | Fixed 24 training months. LightGBM beat the ensemble in all six hourly and eight-hour cells by point estimate. Packing three eight-hour bins into one vector per day gave the best network score at each lookback. | [Scores](results/tokens/summary.csv) · [Contrasts](results/tokens/pairs.csv) |

![Individual and ensemble error by width](results/width/comparison.png)
![Temporal resolution and lookback](results/tokens/comparison.png)

## Verify without a GPU

From the repository root, with Python 3.10, NumPy 1.26.4 and pandas 2.3.3, run

```sh
(cd experiments && shasum -a 256 -c SHA256SUMS)
python experiments/tables.py
```

The four daily CSVs in [results](results/) contain date, eligible contract count and total absolute error per forecast in bp. Sum losses and divide by total count. A suffix of `_single` means losses averaged over seeds 17, 29 and 43. Ensemble columns average predictions before taking the absolute error. Seed 0 in the fold scripts selects joint LightGBM, whose internal seed is 17. In the history study `early` holds the number of optimizer updates at the corresponding four-month budget. In the width results `CPU18K` is the earlier CPU run. All width comparisons use the common MLX rerun. The packed daily tree has exactly the same flattened features as the eight-hour tree.

The script checks all supplementary table entries against their TeX source and recomputes selected paired 95% intervals with 10,000 circular 14-day block draws. The lookback screen resamples each year separately. Differences are candidate minus reference, so negative values favor the candidate. Ticker gains in assets.csv use the opposite sign. Daily totals cannot recover subgroup membership, ticker exclusions or individual forecasts. The subdirectories include those reported aggregates. The intervals describe historical dates under a fixed split without multiplicity adjustment.

## Retrain on a matching local archive

Use the repository requirements, matplotlib 3.5.3 and, for GPU work, mlx and mlx-metal 0.32.5 on a compatible Apple Silicon Mac. The original run used Python 3.10.4 and PyTorch 2.0.1. Keep assertions enabled. Set PANEL to an absolute path to daily.csv.gz and WORK to a fresh external directory. Commands skip existing fold files, so use separate directories for different inputs or code.

```sh
python experiments/stages.py prepare "$WORK" "$PANEL"
python experiments/stages.py fit "$WORK" "$PANEL"
python experiments/stages.py score "$WORK" "$PANEL"
python experiments/aggregate.py "$WORK" "$WORK/daily"
```

The input is the rolling 48-family Binance and Bybit panel from [original.json](../original.json), SHA-256 `a663d791a6c60cf4b0bf638e41a842a6874b89477842030c7c21985f6d4f129a`. Required columns are venue, id, fam, date, bp, r0–r2 and n0–n2 as defined by [settlements.py](../settlements.py). The prepare stage also reads sibling `raw/<venue>-<ticker>/*.json.gz` pages with a rows array of symbol, fundingRate and fundingTime or fundingRateTimestamp (UTC milliseconds), plus a plain text done file containing the record count per contract. It checks the observed hourly grid and reconstructs the eight-hour sums and counts. Unavailable payments cannot be inferred from a daily total. Exchange histories and contract-level forecasts are excluded. A later download can differ from the frozen inputs.

Each study uses split 801 and its reverse. Train on 24 families and predict the other 24, matching training dates and families across venues. Fit and forecast each venue separately. Require 180 complete previous days for every eligible target, including training. Freeze the five anchors at seven days. The first study trains on July–October in each year. The other studies refit every two months starting July 2026. The sample was reused during development and excludes short or irregular histories. The results do not establish prospective accuracy or returns.

The width sweep keeps two layers, four heads and a common ten-epoch schedule. The resolution study uses two single-query cross-attention layers over all tokens. It changes the tree features to flattened sums and counts and changes the network architecture. Compare resolutions within that study. The fixed-weight RC2 bundles and their input validation remain separate.
