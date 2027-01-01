# Extreme funding and extrapolation

Start with the [rolling runs](ROLLING.md) and the unchanged input panel.
Run these commands with new control and diagnostics directories.

    python extremes.py daily.csv.gz runs/rolling runs/controls
    python mechanisms.py daily.csv.gz runs/rolling runs/controls runs/diagnostics
    python extreme_score.py runs/diagnostics

The first stage replays saved matched training keys. It fits uniform mixing
and flat MLP controls for the same three seeds, [heads and budgets](ABLATION.md).
The second checks predictions reconstructed from saved weights against the
rolling results and writes parts.csv.gz plus a stress test. The last stage
produces means.csv, intervals.csv, events.csv.gz and loo.csv. In events.csv.gz
model columns are absolute errors averaged across sources and neural seeds.
The parts file contains actual predictions by fit.

## Forecast-time versus retrospective groups

- high uses prior seven-day population SD of at least 5 bp. extreme requires
  a prior daily magnitude of at least 10 bp. lag_out requires any daily lag
  beyond the training range across all seven lag positions. anchor_out checks
  the five forecast anchors against the training target range.
- target_out uses a future realized target beyond the training target range.
  realized uses absolute targets of at least 10 bp. Use these for diagnosis
  only. Conditioning on realized exceedances can favor aggressive forecasts.
- Limits are per source model and fold. A target can fall inside one fit's
  range and outside another's. pairs counts source-target rows, targets counts
  unique venue-family-days within a group. Group target counts can overlap.

## Contrasts and interventions

Average absolute errors over neural seeds before averaging available family
and source rows within each venue-day, then available venues and dates.
The date bootstrap follows the rolling experiment, including calendar dates
without a given subgroup. Use block 14 for the main intervals and 7 and 28
for sensitivity. The later-year subset overlaps the full historical period.

| Metric | MAE difference or interpretation |
|---|---|
| tree_gain | Joint LightGBM minus adaptive Transformer |
| attention | Uniform mixing minus Transformer |
| mlp_gap | Flat MLP minus Transformer |
| mlp_gain | Joint LightGBM minus flat MLP |
| margin | Flat MLP minus 1.02 times Transformer |
| cap_gap | Joint minus Transformer after clipping final predictions to training target limits |
| cap_effect | tree_gain minus cap_gap |
| anchor_gap | Joint minus Transformer with only anchor values clipped, retaining logits and residuals |
| anchor_effect | tree_gain minus anchor_gap |
| gate, res | Symmetric loss decomposition for anchor mixture and correction |

For the two additive components, replace the tree mixture and correction with
the Transformer's in each possible order. Average the two loss reductions
attributed to each component. Their sum equals tree_gain. This is an
accounting identity on paired predictions, without retraining or a causal
interpretation. Clipping and swaps overlap and cannot be added together.

For stable superiority require a positive lower 95% bound on both the full
period and 2026. For practical MLP noninferiority require negative upper
bounds for margin on both periods. The 2% tolerance is a design choice.
Failure to reject a zero difference does not imply equivalence.

In stress.csv the seven lagged funding sums and their intraday components
are multiplied by 1, 2 or 4 while settlement counts stay fixed, only on high
inputs. Columns show mean absolute model output per fit, not forecast errors.
The _out columns in means.csv are rates of forecasts outside the training
target range. The _cap and _acap columns are MAEs after the two interventions.
