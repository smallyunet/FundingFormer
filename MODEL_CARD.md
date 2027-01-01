# FundingFormer 0.1.0-rc1

Local release candidate for prospective research. The code is MIT licensed.
No trained weights or exchange observations are distributed in this repository.
The candidate is frozen for evaluation. Public redistribution of the parameters
and the associated license still require review. Do not publish the archive
as a verified forecasting service.

## Task and scope

Forecast the signed sum of the next 24 hours of USDT perpetual funding in
basis points, given seven complete days of settled payments. A positive
prediction means positive funding in the venue's reported convention.
This quantity excludes notional, compounding, trading fees, spread, latency,
liquidation and execution risk. It is neither a return nor an order.

The supported Binance and Bybit tickers are in original.json. Each family
uses models trained only on the opposite 24 families. Each model uses one
venue. S uses the input venue for training and X uses the other. Both
consume the input contract's own history. Check instrument identity, units,
payment schedule and data availability before use. Unknown tickers fail.
The venue and family fields must describe the actual contract.

## Candidate contents

Four training cells cover two venues and two halves. Each contains three
17,766-parameter PyTorch encoders (seeds 17, 29 and 43, numeric NPZ),
a six-output LightGBM model and a direct L1 LightGBM control (text).
The adaptive models combine last day, seven-day median and mean, three
times the latest eight-hour sum, and zero, plus a learned correction.
All outputs are in bp. S.blend17 is one example, the equal mean of S.net17
and S.joint. The primary experiment averages **losses** over both sources
and all three single-network blends. It does not select that example.

The fixed training snapshot covers targets from September through December
2026, inclusive. After pairing, half A has 2,928 rows per venue and B has
2,900. See P9.md and weights/manifest.json for provenance and hashes.
No raw exchange histories are included. Tree builders request two threads.
Single-thread refits gave identical serialized tree structures and matching
raw training scores for all eight models. Networks train on one CPU thread.

## Offline use with the prepared archive

Use CPython 3.10 and the versions in runtime/p9-requirements.txt. The
reference environment was a Mac running Python 3.10.4. From the archive root
verify checksums against a trusted copy of the release digest, then run

    shasum -a 256 -c SHA256SUMS
    python runtime/candidate.py predict weights example.csv

Compare with expected.json allowing small floating-point differences on
other hardware. The example is generated. Supply seven time-ordered CSV
rows with UTC start dates. Each row has a stable id, venue, fam, date,
bp, r0, r1, r2, n0, n1 and n2. The r fields are consecutive eight-hour
sums in bp, n fields are settlement counts, and bp is the daily total.
Build valid grids from events as described in P9.md. The offline interface
checks row consistency but cannot verify the underlying publication times.
Use only trusted artifacts. The CLI requires the original snapshot digest
to rebuild the candidate with the build subcommand.

## Evidence and restrictions

The retrospective repeated-split study evaluated separately trained rolling
models. It did not measure the performance of these fixed weights. This
candidate has no completed prospective performance estimate. Model selection
used overlapping historical periods. Survivorship, schedule changes,
delistings, jumps and missing or revised payments can materially affect error.
The pilot is excluded. No live trading, automated position sizing or use as
a substitute for a settlement statement has been tested.
