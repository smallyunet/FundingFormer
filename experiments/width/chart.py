import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv("summary.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
fig.subplots_adjust(left=0.085, right=0.97, bottom=0.22, top=0.74, wspace=0.11)
fig.text(
    0.055,
    0.91,
    "FundingFormer   /   Model size and training history",
    fontsize=18,
    fontweight="bold",
    color="#172f46",
)
fig.text(
    0.055,
    0.847,
    "Next-day funding MAE in bp, lower is better    ·    Jul–Dec 2026    ·    16,353 contract-days    ·    14-day input",
    color="#455969",
    fontsize=11,
)
for ax, kind, title in zip(
    axes,
    ["single", "ensemble"],
    ["Mean MAE of three individual networks", "MAE of the mean prediction"],
):
    for model, color in [
        ("18K", "#1266b0"),
        ("100K", "#119474"),
        ("500K", "#c27614"),
        ("1M", "#b94460"),
        ("LGBM", "#283443"),
    ]:
        q = data[
            (data.model == model) & (data.kind == ("0" if model == "LGBM" else kind))
        ].sort_values("months")
        assert len(q) == 4
        ax.plot(
            q.months,
            q.mae,
            "s--" if model == "LGBM" else "o-",
            color=color,
            label="LightGBM" if model == "LGBM" else model,
            lw=2,
            ms=5,
        )
    ax.set_title(title, fontsize=12, loc="left", pad=12)
    ax.set_xticks([4, 12, 24, 36])
    ax.set_xlim(2, 38)
    ax.set_xlabel("Training months")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce3ea")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, 0.015),
)
fig.savefig("comparison.png", dpi=160)
