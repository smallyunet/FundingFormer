# P9 study record

The [protocol](P9.md) fixes the two endpoints and analysis before the
90 new UTC origins. The [candidate card](MODEL_CARD.md) describes the
offline model. The repository contains code and public digests only.
There is no independent registry, timestamping service or external evaluator.

## Checksums and engineering log

SHA-256 commitments as of 2027-01-01 UTC

| Item | Digest |
|---|---|
| Fixed protocol | `cae0e00c41c4a87a858bab1b04ed373e91f01b967e89c4d42a766029e57095f1` |
| Candidate manifest | `2b0c902247e4ad93cea0554d93a349c47e270174ab2267f66058c4abf98e63e7` |
| Pilot runtime lock | `1bc52f9a6f32b9b5d8da06dae1995ef577426777099d75944dca66b564725496` |
| First 95 pilot record hashes as JSON | `3816baff275b6e27ceb607a8a1a8d34b8181b9c827b66a4ebbbbb74971640085` |
| [Main runtime lock](P9.lock.json) | `30eb2f06626c3f4095162d703c8b04e6420683f2a065537f4893d53f78303cc1` |

At 16:09 UTC the preflight stopped before collection due to stale pandas
distribution metadata. Its lock began with 1877a0ef. The version guard
now checks the imported libraries. The separate 16:00 UTC pilot recorded
48 Binance and 47 Bybit forecasts by 16:10:05. Bybit GALA had an irregular
input grid. Reconstructing arrays from JSON lists changed memory strides
and replay by up to 0.00000573 bp. At 16:12 UTC, before any labels and
before the first main origin, the verifier was fixed to replay the array
rebuilt from the source events on a single thread. All 1,330 output values
then matched exactly. Only pilot predictions may reference the older lock.
No forecasts, parameters, scoring rules or protocol dates changed.

## Reproduction

From a new working directory, using an absolute path to the repository
in REPO and to the original panel in PANEL, run the following with the
versions in p9-requirements.txt. A rebuilt panel may differ from the
original snapshot. That difference intentionally stops an exact rebuild.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python "$REPO/candidate.py" build "$PANEL" weights
    python "$REPO/freeze_p9.py"
    shasum -a 256 P9.lock.json
    python runtime/prospective.py status
    python runtime/prospective.py tick

The snapshot is independent of later code edits. Compare the lock with
the published file. Serialization and platform differences can change hashes.
Tick uses the real clock. Invoke every ten minutes while signed in, awake
and connected. Only public funding endpoints are used. Raw attempts and
first accepted records go under archive. No credentials or trading calls.
Inspect the exit code and standard error for interruptions. Missed forecasts
remain missing. The status command validates the records and reports coverage
only. The first successful tick from 2027-04-05 00:00 UTC writes
archive/final.json once. Later ticks do no collection. Retain the files
and logs to audit exclusions. A clone cannot recreate past issue times.
