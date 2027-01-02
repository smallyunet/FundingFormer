# P12 · Four-venue family scaling

In this retrospective test, increasing training coverage from 16 to 256
families reduced blend3 MAE by 5.59%. Three test families accounted for
80% of the net gain. At a fixed row budget the blend did not improve.
We found no consistent widening of the single Transformer's advantage
over joint LightGBM. RC2 remains unchanged.

## Coverage audit

We used the January 1, 2027 P1 snapshot with the P1 core and P4 fresh
family lists, restricted to broad USDT candidates on four venues. The
snapshot includes inactive contracts. Coverage means a conflict-free union
of complete intervals across a UTC day, with at least one observed payment.
We reconstructed three eight-hour bins from events and reconciled every
daily count and sum against P1, including excluded days. Midnight closes
the preceding day. Each 2026 target needs seven consecutive prior days
and the target day. Missing days contribute no rows.

| Venue | Broad contracts | Selected | Families with windows | Eligible windows | After family-day deduplication |
|---|---:|---:|---:|---:|---:|
| Binance | 676 | 409 | 395 | 40,510 | 40,510 |
| Bybit | 856 | 395 | 394 | 40,333 | 40,333 |
| MEXC | 1,080 | 400 | 400 | 32,393 | 32,393 |
| OKX | 552 | 241 | 240 | 22,298 | 22,214 |

414 distinct eligible families supplied 135,450 venue-family-days. We
retained the first eligible contract by ID within each venue-family-day.
Six covered OKX days had no events. No selected day had a flagged conflict.
Complete intervals cannot rule out missing settlements or revisions.
Family aliases, unknown category or payoff and historical availability
remain uncertain. Identity flags were retained without filtering.
These figures describe the frozen extract, not current listings.

## Design

The calendar showed broad simultaneous support in late September.
MEXC fell from 160 eligible families on October 19 to 65 on October 20.
We chose September 26 through October 19 for 24 training dates divisible
by four. We reserved the 48 RC2 tickers and 48 more families sampled
with seed 1212 from those with a complete single-contract training span.
Each draw (1201–1203) assigns distinct remaining families to one venue
each by minimum random cost under equal quotas. Nested prefixes supply
4 to 64 families per venue. All models pool the four venues.
The fixed-budget arms rotate families across dates, preserving 16 rows
per venue per day and equal counts per family.

The common November–December 2026 test contains 19,329 observations
across 96 held-out families and 61 days. Earlier studies examined these
dates. We refit the RC2 methods to avoid using released weights trained
through December. The design measures transfer to held-out families
on familiar venues. It does not isolate the effect of adding venues.

## MAE in bp

Average within venue-date, then equally across venues, dates and draws.
Single averages losses from seeds 17, 29 and 43. Net mean averages
predictions before scoring. Blend3 equally weights net mean and joint.

| Families | Rows | Direct | Joint | Fixed20 | Single | Net mean | Blend3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
|16|384|7.72311|5.50900|5.58569|5.50053|5.40728|5.40672|
|32|768|7.36763|5.64375|5.44825|5.37876|5.29724|5.38100|
|64|1,536|6.93367|5.42333|5.44506|5.28863|5.24286|5.21957|
|128|3,072|6.78169|5.32236|5.40022|5.23371|5.19937|5.17486|
|256|6,144|6.19271|5.14971|5.29217|5.22697|5.14253|5.10452|
|128|1,536|6.89833|5.32854|5.40929|5.40745|5.36517|5.25851|
|256|1,536|6.82586|5.50239|5.35722|5.41263|5.36384|5.32290|

The 16-to-256 blend improvement was 0.30219 bp [0.18427, 0.45086].
It was positive in all three draws and on all four venues. Of 96 families,
67 contributed positively. MEME, INIT and ACE contributed 0.10311,
0.07560 and 0.06320 bp. A post hoc exclusion with recomputed weights
left a 0.06238 bp gain [0.01582, 0.10821]. On the RC2 subset alone
MAE moved from 1.901 to 1.874, versus 10.421 to 9.734 on the extra set.

At 1,536 rows, going from 64 to 256 families increased blend error
by 0.10333 bp [−0.03677, 0.26214]. This also reduces dates per family.
Full runs use ten epochs, so larger panels get more optimizer updates.
Intervals use 10,000 paired circular seven-day block resamples of daily
differences conditional on these draws. They omit family selection,
post hoc selection and multiplicity uncertainty. Longer independent
windows and matched update budgets would help before changing RC2.
No trading returns were measured.

## Reproduction

Requires the private P1 and P4 inputs and the research environment.
Use a fresh output directory. The training script pins the compressed
panel hash, which may depend on the CSV and gzip versions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scale_audit.py "$ROOT" "$ROOT/P12"
for s in 1201 1202 1203; do
    python scaling.py "$ROOT/P12/daily.csv.gz" "$ROOT/P12/$s" "$s"
done
python scaling_score.py "$ROOT/P12"
```
