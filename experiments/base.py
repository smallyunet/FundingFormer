import json, os
from pathlib import Path
import pandas as pd, torch
from study import FIELDS
from ablation import Control

torch.set_num_threads(1)
root = Path(__file__).resolve().parents[1]
file = Path(os.environ.get("FF_PANEL", "daily.csv.gz"))
spec = json.loads((root / "original.json").read_text())


class Long(Control):
    def __init__(self, n):
        super().__init__("attention", "adaptive")
        if n > 7:
            self.position = torch.nn.Parameter(
                torch.cat(
                    [torch.randn(1, n - 7, 32) * 0.025, self.position.detach()], 1
                )
            )

    def forward(self, x):
        y = self.out(self.blocks(self.patch(torch.asinh(x / 3)) + self.position)[:, -1])
        d = x[:, -7:, 0]
        a = torch.stack(
            [
                d[:, -1],
                d.median(1).values,
                d.mean(1),
                3 * x[:, -1, 3],
                torch.zeros_like(d[:, 0]),
            ],
            1,
        )
        return (y[:, :5].softmax(1) * a).sum(1) + 3 * y[:, 5]


def init():
    global a, raw
    a = (
        pd.read_csv(file, keep_default_na=False, parse_dates=["date"])
        .sort_values(["id", "date"])
        .reset_index(drop=True)
    )
    raw = a[FIELDS].values
    assert not a.duplicated(["venue", "fam", "date"]).any()
    a["row"] = a.index
    a["ok"] = (a.date - a.groupby("id").date.shift(180)).eq(pd.Timedelta(days=180))
    a = a.sort_values(["venue", "fam", "date"])
