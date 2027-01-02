"""Fit the four RC2 residual boosters and six-state policies on the RC1 panel."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

import adaptive
import candidate
from combination import anchors, static
from study import arrays, digest, match, panel, tree_features


def build(snapshot, out):
    if digest(snapshot) != candidate.DATA:
        raise ValueError("Expected the frozen P6 daily panel")
    out.mkdir(parents=True, exist_ok=False)
    rows, history = panel(snapshot)
    meta = dict(
        version="0.1.0-rc2",
        data=candidate.DATA,
        start="2026-09-01",
        end="2026-12-31",
        groups=candidate.groups(),
        stages=["static", "fixed20", "fixed80", "fixed160"],
        fits={},
    )
    for group, roster in candidate.groups().items():
        window = rows[rows.date.between(meta["start"], meta["end"])]
        tr = window[window.fam.isin(roster)]
        held = window[~window.fam.isin(roster)]
        for source, frame in zip(
            candidate.MARKETS, match(tr, candidate.MARKETS[0], 17)
        ):
            name = f"{group}-{source}"
            if (
                set(frame.fam) != set(roster)
                or frame.date.nunique() != 122
                or not frame.venue.eq(source).all()
                or len(frame) != {"A": 2928, "B": 2900}[group]
            ):
                raise ValueError(f"Training roster mismatch in {name}")
            oof, audit = adaptive.inner(frame, history)
            if len(audit) != 4 or oof.date.nunique() != 56:
                raise ValueError("Unexpected calibration coverage")
            policy = adaptive.policy(oof)
            x, y = arrays(frame, history)
            base = anchors(x)
            w = static(base, y)
            booster = lgb.train(
                dict(
                    objective="regression_l1",
                    metric="None",
                    learning_rate=0.05,
                    num_leaves=15,
                    num_threads=1,
                    seed=17,
                    force_col_wise=True,
                    verbosity=-1,
                ),
                lgb.Dataset(tree_features(x, "intraday"), label=y - base @ w),
                num_boost_round=160,
            )
            file = out / f"rc2-{name}.txt"
            booster.save_model(str(file))
            info = dict(
                rows=len(frame),
                folds=len(audit),
                validation_rows=len(oof),
                static=w.tolist(),
                states=[{k: t[k] for k in ("weights", "n", "days")} for t in policy],
                sha256=digest(file),
            )
            meta["fits"][name] = info
            # Compare saved weights with the research implementation on opposite-family
            # inputs. These exercise serialization only and are not forecast scores.
            q, _ = arrays(held, history)
            ref = adaptive.model((x, y), q)
            labels = adaptive.state(q)
            adapted = adaptive.apply_policy(ref, labels, policy)
            from rc2 import stages

            p, states, pred = stages(q, info, file)
            np.testing.assert_allclose(p, ref, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(states, labels)
            np.testing.assert_allclose(pred, adapted.adaptive, rtol=0, atol=1e-8)
            print(
                name,
                len(frame),
                "rows,",
                len(oof),
                "calibration rows,",
                len(q),
                "replays, max error",
                abs(pred - adapted.adaptive).max(),
                flush=True,
            )
    (out / "rc2.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.snapshot, args.out)
