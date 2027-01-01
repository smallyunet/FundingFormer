# Historical transfer of the 50/50 blend

The [frozen internal plan](HISTORICAL.md) specifies the primary comparison.
The average improvement over both components did **not** meet the joint
replication rule. The gain over the network is uncertain. This is a
retrospective test on different dates and tickers. The P9 prospective
experiment was stopped and these records must never be used as its forecasts.

## Estimates

Basis points of absolute error. Positive gain means lower blend MAE.
The last two columns give paired 97.5% date-block intervals. Only the
first row provides the primary contrasts.

| Held-out panel | Days | Targets | Network | Joint tree | Blend | Gain vs network | Gain vs tree |
|---|---:|---:|---:|---:|---:|---|---|
| New, Binance and Bybit | 541 | 24,009 | 5.2179 | 5.2725 | 5.1687 | 0.0492 [−0.0452, 0.1609] | 0.1038 [0.0070, 0.2439] |
| Common family-dates only | 541 | 15,200 | 5.1462 | 5.2683 | 5.1489 | −0.0027 [−0.2039, 0.1605] | 0.1194 [−0.0080, 0.3321] |
| New, KuCoin | 541 | 3,893 | 4.8757 | 4.8695 | 4.7977 | 0.0780 [−0.0072, 0.1743] | 0.0718 [−0.0279, 0.1900] |
| BTC and ETH, Deribit | 541 | 1,082 | 1.3517 | 1.3747 | 1.3283 | 0.0234 [−0.0059, 0.0503] | 0.0464 [0.0092, 0.0896] |

The primary sample has 32 new tickers, July 1, 2021 through December 23,
2022. All three seeds favor the blend on average. Only two of nine
two-month folds favor it against both components. The tree contrast
remains positive under 7, 28 and 61-day blocks. The network contrast
includes zero at each length. The static combination with tree residual
scores 5.1482 bp, slightly better than the blend, with uncertain difference.

On 110 days Bybit had just one eligible new ticker, XEM. Requiring at least
two tickers per venue in a post hoc check reduced the network contrast to
0.0099 bp. The same rule with 20 tickers leaves 247 dates and a gain of
0.0016 bp. These restrictions change dates as well as asset composition.

Bybit training coverage was insufficient before July 2021. In the separate
Binance-only training exercise, the 2020 Binance new-ticker test has 1,221
targets on 212 dates starting June 3. The network, joint tree and blend score
8.9896, 9.3727 and 9.0198 bp. Neither adjusted interval rules out zero.
The 2020 data are not part of the matched primary estimate.

## Data and replication

The fixed [roster](archive_a.json) was chosen for coverage and separation,
without random sampling. The 48 new candidates were checked against previous
development and model panels. They can have appeared in market catalogs.
Sixteen produced no usable evaluation targets. In total 145 of 218
venue-ticker pairs supplied regular days. The analysis used 325,334 public
event observations and 90,485 regular contract-days across training, warm-up
and evaluation, including the unused final week in the archive. Histories
can have revisions, missed observations, renamings or survivorship bias.
There is no independent first-availability record.

Use a new directory and the pinned P9 environment. The following commands
are one-shot requests and offline computation. Follow venue data terms
and rate limits. No credentials, production databases or scheduler are used.

    mkdir -p runs/a/raw
    python historical_fetch.py runs/a/raw bybit 3
    python historical_fetch.py runs/a/raw kucoin 2
    python historical_fetch.py runs/a/raw deribit 1
    python historical_fetch.py runs/a/raw binance 1
    python historical_archive.py runs/a/raw
    python historical.py prepare runs/a/raw runs/a/data
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python historical.py fit runs/a/data/daily.csv.gz runs/a/fits
    python historical_score.py runs/a/data/daily.csv.gz runs/a/fits runs/a/results

The [Binance monthly archive](https://data.binance.vision/?prefix=data/futures/um/monthly/fundingRate/)
can supply Binance history without the Binance REST step. In this run the
REST job encountered HTTP 403 after 35 completed symbols. Remaining
symbols and empty histories used published monthly files. A BTC overlap
check matched all 3,289 normalized times and rates. KuCoin returned null
for empty successful terminal pages. Those pages were reparsed from cache.
The [KuCoin public funding endpoint](https://www.kucoin.com/docs-new/rest/futures-trading/funding-fees/get-public-funding-history)
provides venue-specific observation times. The [Deribit inverse contracts](https://support.deribit.com/hc/en-us/articles/31424954847133-Inverse-Perpetual)
use a different mechanism. Do not pool their hourly rate proxies with USDT
settlement targets.

For parallel fitting, run workers 0 through 3 once each with
`--workers 4 --worker N`. Only score when all four finish. Inspect
inventory.csv for omissions, folds.csv for eligibility, summary.csv for
subgroups, variation.csv for seeds and windows, and decision.json for the
primary verdict. Original daily panel SHA-256
`75690fb25b8cd44f809d8d7d0d234f907f90eb76f8c9b1fa8c6f61001ad9344b`.
Future downloads may differ. Raw records and fitted forecasts stay local.
