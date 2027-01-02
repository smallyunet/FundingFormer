import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("summary.csv")
assert len(df) == 51
fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.235, top=0.74, wspace=0.09)
fig.text(
    0.05,
    0.91,
    "FundingFormer   /   Token length and lookback",
    fontsize=18,
    fontweight="bold",
    color="#173248",
)
fig.text(
    0.05,
    0.845,
    "Next-day funding MAE in bp, lower is better    ·    24 training months    ·    16,353 contract-days    ·    Jul–Dec 2026",
    color="#465d71",
    fontsize=10,
)
for ax, kind, title in zip(
    axs,
    ["single", "ensemble"],
    ["Mean MAE of individual networks", "MAE of the three-network mean"],
):
    for k, h, color, marker, name in [
        (kind, 1, "#be4560", "o-", "1h Transformer"),
        (kind, 8, "#1763ae", "o-", "8h Transformer"),
        (kind, 24, "#158468", "o-", "Daily packed"),
        ("tree", 1, "#923c54", "s--", "1h LightGBM"),
        ("tree", 8, "#193d61", "s--", "8h LightGBM"),
    ]:
        q = df[(df.model == k) & (df.hours == h)].sort_values("days")
        ax.plot([0, 1, 2], q.mae, marker, color=color, lw=2, ms=5, label=name)
    ax.set_title(title, loc="left", pad=12, fontsize=12)
    ax.set_xticks([0, 1, 2], ["14 days", "30 days", "90 days"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#dfe5ea")
    ax.set_axisbelow(True)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="lower center",
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, 0.035),
    fontsize=9,
)
fig.savefig("comparison.png", dpi=160)
