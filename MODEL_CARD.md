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

# FundingFormer · 0.1.0-rc2

[**RC2 Full**](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2.zip) · [**RC2 Lite**](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2-lite.zip) · [SHA-256](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/SHA256SUMS-rc2) · [RC1 archive](https://huggingface.co/smallyuhf/FundingFormer/resolve/2bb40cd2fc8656b3db151a7c8b0d766ffdd674c6/FundingFormer-0.1.0-rc1.zip)

[**Working paper (PDF)**](https://research.smallyu.net/pdf/fundingformer.pdf) · [Replication package](https://research.smallyu.net/source/fundingformer.zip) · [BibTeX](https://research.smallyu.net/cite/fundingformer.bib)

[Source and release guide](https://github.com/smallyunet/FundingFormer/blob/main/RC2.md) · [Historical results and limitations](#what-the-evidence-supports)

Forecast the next 24 hours of cumulative funding for 48 base tickers on
Binance and Bybit USDT perpetuals. Each forecast uses the contract's last
seven completed UTC days. Outputs are signed basis points (bp).

| Bundle | Start with | Contents |
| --- | --- | --- |
| **Full** · 3.89 MB | `blend3` | Mean of three Transformer predictions, averaged 50/50 with joint LightGBM. Also includes all Lite and RC1 outputs. |
| **Lite** · 316 kB | `fixed20` | A static forecast plus 20 rounds of residual boosting. Runs with NumPy, SciPy and LightGBM, without PyTorch. |

Both packages include `fixed80`, `fixed160` and the experimental six-state
`adaptive` forecast. The adaptive model did not consistently improve on
`fixed20` across historical samples.

## Try the model

Use Python 3.10 or 3.11. On macOS install OpenMP with `brew install libomp`
if needed. Choose one bundle and start in a fresh directory.

**Full** runs the ensemble and the residual models.

```sh
curl -fL -o full.zip https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2.zip
unzip -q full.zip -d full
cd full
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r release-requirements.txt
python rc2.py
```

**Lite** runs the static and residual forecasts.

```sh
curl -fL -o lite.zip https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/FundingFormer-0.1.0-rc2-lite.zip
unzip -q lite.zip -d lite
cd lite
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lite-requirements.txt
python rc2.py --lite
```

### Python example

Run this inside either extracted folder. For Full, set `lite=False` to
include the network, joint tree and ensemble predictions.

```python
from rc2 import forecast

result = forecast("examples/example.csv", lite=True)
print(result["day"], result["unit"])  # 2027-01-01 bp
for source, output in result["predictions"].items():
    print(source, round(output["fixed20"], 5))
# S 2.04377
# X 2.10201
```

The synthetic BTC example has no realized target. S and X use the same
Binance history with same-venue and other-venue training, respectively.

| Source | Full `blend3` | `fixed20` | Experimental `adaptive` |
| --- | ---: | ---: | ---: |
| S · Binance | 1.71014 | 2.04377 | 1.97062 |
| X · Bybit | 1.99769 | 2.10201 | 2.10485 |

Supply seven rows in the [example CSV format](https://huggingface.co/smallyuhf/FundingFormer/resolve/main/example.csv).
Run `python rc2.py my_history.csv` in Full or `python rc2.py my_history.csv --lite`
in Lite. Compare the bundled example with [Full output](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/rc2-expected.json)
or [Lite output](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/rc2-lite-expected.json) within 0.00001 bp. Inference
uses local files and requires no exchange credentials.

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

RC2 adds four residual boosters, one per training group and venue,
and [a manifest](https://huggingface.co/smallyuhf/FundingFormer/resolve/8aa2a9987c53f4e48689c1fca71cb466d85d4db5/rc2.json) with static coefficients, six-state
weights, row counts and model digests. The same four boosters serve
20, 80 and 160 rounds. Full also includes the 12 Transformer and eight
LightGBM files from [RC1](https://huggingface.co/smallyuhf/FundingFormer/tree/2bb40cd2fc8656b3db151a7c8b0d766ffdd674c6)
unchanged. The original `example.py` still reproduces `S.blend17` = 1.69188 bp.

| Output | Definition |
| --- | --- |
| `static` | Fixed convex combination of five reference forecasts per fit |
| `fixed20`, `fixed80`, `fixed160` | Static plus the first 20, 80 or 160 rounds of a residual tree ensemble |
| `adaptive` | Experimental weighted mean of the four forecasts above |
| `state` | Category 0–5 used to select calibration weights, dimensionless |
| `net3`, `blend3` (Full) | Mean network prediction and its equal blend with `joint` |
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
and 2,900 for B. The original panel and the RC1 files have SHA-256 digests in
[the manifest](https://huggingface.co/smallyuhf/FundingFormer/resolve/main/manifest.json).

The four new boosters use the same matched training rows as the original
models. Calibration uses 16 inner fits with earlier dates and disjoint
families, producing 5,368 validation predictions. Daily volatility and
the gap between the last daily total and the latest eight-hour pace
define six states. Three of the 24 group, venue and state combinations
use pooled weights because they have fewer than 20 observations or five
dates. All weights are fixed at inference time.

## What the evidence supports

Yu Wang (2027). [*Forecasting Perpetual Funding Rates: Prediction Heads, Residual Learning, and the Limits of Model Complexity*](https://research.smallyu.net/pdf/fundingformer.pdf). Working paper, revised January 2, 2027.

**These scores come from historical refits.** Neither RC1 nor RC2 has
completed a prospective accuracy test. The P9 pilot was excluded. RC2
keeps the original protocol and checkpoints intact.

The paper and its replication files report mean absolute error in basis points of next-day funding
(lower is better). The rolling sample covers 1,341 dates and 127,343
distinct contract-days. The earlier sample covers 541 dates and 24,009
contract-days on different tickers.

| Forecast | May 2023–Dec 2026 | Jul 2021–Dec 2022, new tickers |
| --- | ---: | ---: |
| Direct LightGBM | 2.01260 | 5.79435 |
| Joint LightGBM | 1.83362 | 5.27249 |
| Transformer | 1.82475 | 5.21793 |
| One network + joint tree, losses averaged over seeds | 1.80788 | 5.16869 |
| Three-network mean + joint tree (`blend3`) | **1.80345** | 5.15849 |
| Static combination | 1.87510 | 5.16710 |
| Static + 80 residual rounds | 1.83057 | 5.12802 |
| Static + 160 residual rounds | 1.83555 | 5.14819 |
| Static + 20 residual rounds (`fixed20`) | 1.83343 | **5.10514** |
| Six-state residual calibration | 1.83352 | 5.10816 |

The single-network comparison averages losses after blending each seed
with the tree. `blend3` averages network predictions first. The table
reports averages across historical refits. The released `blend17`
example uses a single seed and one fixed training period.

- **Matching the prediction head narrowed the gap.** The Transformer's
  rolling MAE was 9.33% below direct LightGBM and 0.48% below joint
  LightGBM. The latter difference was 0.00887 bp, with a paired 95%
  interval from −0.00832 to 0.02931 bp.
- **The single-network blend helped on the rolling sample.** It beat both components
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
revisions can affect results. Evaluating either release on dates used to train it
cannot establish out-of-sample accuracy.

## Additional historical experiments

[Study code and results](https://github.com/smallyunet/FundingFormer/tree/main/experiments) cover lookback, training history, network width and token resolution. **RC2 still requires seven completed UTC days.** These results come from separate historical refits. The downloadable weights and input format are unchanged.

- Across four November–December samples, extending the input from 7 to 14 days reduced three-network MAE from 1.98594 to 1.95926 bp.
- On 16,353 contract-days in July–December 2026, extending training from 4 to 24 months reduced ensemble MAE from 1.53700 to 1.49970 bp. At 36 months it was 1.49804 bp.
- In a separate width sweep, the 18K network led the larger networks through 1M parameters. Joint LightGBM beat the mean individual network loss at every training length. At 36 months the 18K ensemble led the tree by 0.00403 bp, with a paired 95% interval spanning zero.
- In a single-query attention experiment, packing three eight-hour bins into one daily token beat finer tokenization at 14, 30 and 90 days. LightGBM had lower MAE than the network ensemble in all six hourly and eight-hour comparisons.

These exploratory comparisons reuse historical dates and one asset split in both directions. They do not establish prospective performance.

## Scope and licensing

Intended for reproducible forecasting research. The target excludes fees,
basis risk, liquidation, market impact and execution. A forecast alone does
not measure trading profit. No live order or automatic position sizing is
included. Only synthetic input data are provided.

The [MIT license](https://github.com/smallyunet/FundingFormer/blob/main/LICENSE)
covers the code. No separate reuse license is specified for the weights.
The distribution excludes the underlying exchange histories.
