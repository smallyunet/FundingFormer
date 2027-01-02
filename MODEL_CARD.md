---
pipeline_tag: time-series-forecasting
tags:
  - pytorch
  - lightgbm
  - time-series
  - forecasting
  - finance
  - perpetual-futures
  - funding-rates
  - ensemble
---

# FundingFormer · 0.1.0-rc1

Forecast the **next 24 hours of cumulative funding** for 48 base tickers on
Binance and Bybit USDT perpetuals from seven days of settlements. This
release includes small PyTorch Transformers, matched LightGBM models and
a CPU inference example.

[Download the complete bundle](https://huggingface.co/smallyuhf/FundingFormer/resolve/main/FundingFormer-0.1.0-rc1.zip) ·
[Browse weights](https://huggingface.co/smallyuhf/FundingFormer/tree/main) ·
[Training and evaluation code](https://github.com/smallyunet/FundingFormer)

[**Working paper (PDF)**](https://research.smallyu.net/pdf/fundingformer.pdf) · [Replication package](https://research.smallyu.net/source/fundingformer.zip) · [BibTeX](https://research.smallyu.net/cite/fundingformer.bib)

[Historical results and limitations](#what-the-evidence-supports)

## Try the model

With Python 3.10 or 3.11, run the following from a new directory.
On macOS, install OpenMP with `brew install libomp` if needed. On Apple
Silicon the release requirements pin PyTorch 2.0.1 and LightGBM 4.6.0 to
avoid loading two OpenMP runtimes in the same process.

```sh
curl -fL -o rc1.zip https://huggingface.co/smallyuhf/FundingFormer/resolve/main/FundingFormer-0.1.0-rc1.zip
unzip -q rc1.zip -d fundingformer
cd fundingformer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r release-requirements.txt
python example.py
```

The synthetic BTC example forecasts January 1, 2027. On the reference CPU,
`S.net17` is 1.91256 bp and `S.joint` is 1.47120 bp. Their arithmetic mean,
**`S.blend17` = 1.69188 bp**, corresponds to about 0.01692% for the day.
The example shows the interface. It has no realized target or measured return.

### Python

From the extracted directory, use a local CSV and the included weights.

```python
from example import forecast

result = forecast("examples/example.csv", "weights")
print(result["day"], result["unit"])
for source, estimates in result["predictions"].items():
    print(source, round(estimates["blend17"], 5))
# 2027-01-01 bp
# S 1.69188
# X 1.97206
```

To score another input, run `python example.py my_history.csv`.
The local forecast call needs no account, network or exchange key.
Compare all outputs with `examples/expected.json` allowing for floating-point
variation. Use the provided loader for these custom arrays and tree models.

## Input contract

Start with [example.csv](https://huggingface.co/smallyuhf/FundingFormer/resolve/main/example.csv).
Provide seven consecutive completed UTC days for one contract, oldest first.

| Field | Meaning |
| --- | --- |
| `venue`, `id`, `fam` | Lowercase binance or bybit, a stable contract identifier and uppercase base ticker |
| `date` | UTC start date in YYYY-MM-DD format |
| `bp` | Sum of signed decimal funding rates multiplied by 10,000 |
| `r0`, `r1`, `r2` | Funding sums in bp for (00, 08], (08, 16], (16, 24] UTC |
| `n0`, `n1`, `n2` | Number of payments in the corresponding bins |

The three sums must add to `bp`. At the forecast origin, include the
settlement at midnight in the final input day. Predict the following
24 hours, excluding that opening tick and including the next midnight.
A positive number follows the venue's positive funding convention.
Never fill an unavailable payment with zero. Input validation cannot
detect an incorrect contract mapping or a payment published late.

### Which weights serve a ticker?

| Input group | Supported base tickers | Training group |
| --- | --- | --- |
| A | BTC ETH SOL XRP DOGE LTC BNB ADA LINK AVAX SUI OP ARB UNI AAVE FIL ETC ATOM NEAR INJ STX ALGO APT HBAR | B |
| B | DOT BCH TRX ICP CRV COMP AXS ENS SAND GALA LDO SNX IMX DYDX ZEC XLM RUNE KAVA IOTA ZIL AR JUP TIA SEI | A |

The loader routes each ticker to the opposite training group. For Binance
BTC, **S** uses B-binance and **X** uses B-bybit. Both consume Binance
BTC observations. For a Bybit input, S uses Bybit and X uses Binance.
Unknown tickers are rejected. Check current contract availability separately.

## Model and training

Each of the four group-by-venue fits contains five files. There are 12
numeric NPZ checkpoints and eight text boosters in total.

| Output | Definition |
| --- | --- |
| `net17`, `net29`, `net43` | Three seeds of a 17,766-parameter Transformer, two layers, four heads, width 32 |
| `joint` | Joint LightGBM with five weight logits and one residual output |
| `direct` | Direct L1 LightGBM regression control |
| `last` | Previous day's observed total |
| `blend17` | Equal mean of net17 and joint, a single reproducible example |

The network embeds each day as a token. Both adaptive heads combine the last
day, seven-day median, seven-day mean, three times the last eight-hour total
and zero, then add a learned correction. Training used September 1 through
December 31, 2026 targets and seven preceding days per example. Matching
training dates and families across venues gave 2,928 rows per venue for A
and 2,900 for B. The original panel and each file have SHA-256 digests in
[the manifest](https://huggingface.co/smallyuhf/FundingFormer/resolve/main/manifest.json).
The ZIP preserves the original `weights/<group>-<venue>/<file>` paths.
For individual downloads the Hub filenames replace the inner slash with
`--`, for example `B-binance--net17.npz`. The contents are identical.

## What the evidence supports

Yu Wang (2027). [*Forecasting Perpetual Funding Rates: Prediction Heads, Residual Learning, and the Limits of Model Complexity*](https://research.smallyu.net/pdf/fundingformer.pdf). Working paper, revised January 2, 2027.

**These scores come from historical refits.** The fixed RC1 checkpoints
have no completed prospective accuracy test. Recording stopped after an
excluded engineering pilot. The residual models below are research
comparisons and are outside the RC1 bundle.

The paper reports mean absolute error in basis points of next-day funding
(lower is better). The rolling sample covers 1,341 dates and 127,343
distinct contract-days. The earlier sample covers 541 dates and 24,009
contract-days on different tickers.

| Forecast | May 2023–Dec 2026 | Jul 2021–Dec 2022, new tickers |
| --- | ---: | ---: |
| Direct LightGBM | 2.01260 | 5.79435 |
| Joint LightGBM | 1.83362 | 5.27249 |
| Transformer | 1.82475 | 5.21793 |
| 50/50 Transformer and joint LightGBM | **1.80788** | 5.16869 |
| Static combination | 1.87510 | 5.16710 |
| Static + 160 residual rounds | 1.83555 | 5.14819 |
| Static + 20 residual rounds | 1.83343 | **5.10514** |
| Six-state residual calibration | 1.83352 | 5.10816 |

- **Matching the prediction head narrowed the gap.** The Transformer's
  rolling MAE was 9.33% below direct LightGBM and 0.48% below joint
  LightGBM. The latter difference was 0.00887 bp, with a paired 95%
  interval from −0.00832 to 0.02931 bp.
- **The blend helped on the rolling sample.** It beat both components
  in all ten split directions. On earlier tickers its advantage over the
  network was uncertain. Each seed's prediction was blended with the tree
  before averaging absolute errors across seeds.
- **A short residual tree was competitive.** The static combination alone
  explained most of the gain over direct regression. Adjusting residual
  strength to volatility and intraday shifts did not reliably outperform
  the fixed 20-round correction or the blend across both samples.

See the [replication guide](https://github.com/smallyunet/papers/tree/318f3e1ace53c1d04231e37e811f25f3f2467416/papers/fundingformer/replication)
for the paired intervals, score aggregates and figure scripts. Historical
model selection, missing settlements, market shifts, survivorship and
revisions can affect results. Evaluating RC1 on dates used to train it
cannot establish out-of-sample accuracy.

## Scope and licensing

Intended for reproducible forecasting research. The target excludes fees,
basis risk, liquidation, market impact and execution. A forecast alone does
not measure trading profit. No live order or automatic position sizing is
included. Only synthetic input data are provided.

The [MIT license](https://github.com/smallyunet/FundingFormer/blob/main/LICENSE)
covers the code. No separate reuse license is specified for the weights.
The distribution excludes the underlying exchange histories.
