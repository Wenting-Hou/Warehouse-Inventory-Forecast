import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. Load data
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", type=Path, required=True)
args = parser.parse_args()

results_dir = args.results_dir
output_dir = results_dir / "figures" / "conditional_feasibility"
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(results_dir / "series_winners.csv")

segments = ["smooth", "erratic", "intermittent", "lumpy"]
lead_times = [1, 2, 3, 4]

# Validate scenario uniqueness and status
assert not df.duplicated(
    ["store_nbr", "item_nbr", "lead_time"]
).any()

assert df["status"].isin([
    "feasible",
    "no_feasible_model",
    "undefined_service"
]).all()

df["feasible"] = df["status"].eq("feasible").astype(int)

# ============================================================
# 2. Calculate feasibility rates
# ============================================================

def summarize(group_cols):

    result = (
        df.groupby(group_cols)
        .agg(
            total_scenarios=("feasible", "size"),
            feasible_scenarios=("feasible", "sum")
        )
        .reset_index()
    )

    result["feasibility_pct"] = (
        result["feasible_scenarios"]
        / result["total_scenarios"] * 100
    )

    return result


# ============================================================
# 3. Figure 1: Feasibility by demand segment
# ============================================================

segment_summary = summarize(["segment"])

segment_summary = segment_summary.sort_values(
    "feasibility_pct", ascending=True
)

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    segment_summary["segment"].str.title(),
    segment_summary["feasibility_pct"],
    color="#398B79",
    height=0.55
)

for bar, (_, row) in zip(bars, segment_summary.iterrows()):

    ax.text(
        bar.get_width() + 1,
        bar.get_y() + bar.get_height() / 2,
        f'{row["feasibility_pct"]:.2f}%',
        va="center",
        fontsize=11
    )

overall_rate = df["feasible"].mean() * 100

ax.axvline(
    overall_rate,
    color="#555555",
    linestyle="--",
    label=f"Overall: {overall_rate:.2f}%"
)

ax.set_xlim(0, 105)
ax.set_xlabel("Feasible scenarios (%)")

ax.set_title(
    "Percentage of Scenarios with at Least One Feasible Model",
    fontsize=13,
    pad=15
)

ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
ax.legend(loc="lower right")

plt.tight_layout()

fig.savefig(
    output_dir / "segment_feasibility.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 4. Figure 2: Feasibility by segment and lead time
# ============================================================

segment_lead = summarize(["segment", "lead_time"])

heatmap_data = segment_lead.pivot(
    index="segment",
    columns="lead_time",
    values="feasibility_pct"
).reindex(index=segments, columns=lead_times)

sample_sizes = segment_lead.pivot(
    index="segment",
    columns="lead_time",
    values="total_scenarios"
).reindex(index=segments, columns=lead_times)

fig, ax = plt.subplots(figsize=(10, 5))

cmap = plt.get_cmap("YlGn").copy()
cmap.set_bad("#eeeeee")

im = ax.imshow(
    heatmap_data,
    cmap=cmap,
    vmin=0,
    vmax=100,
    aspect="auto"
)

# Annotate each cell
for i in range(len(segments)):
    for j in range(len(lead_times)):

        value = heatmap_data.iloc[i, j]
        n = sample_sizes.iloc[i, j]

        if pd.isna(value):
            label = "No data"
        else:
            label = f"{value:.2f}%\nn={int(n)}"

        ax.text(
            j, i, label,
            ha="center",
            va="center",
            fontsize=11,
            color="white" if value >= 70 else "black"
        )

ax.set_xticks(range(len(lead_times)))
ax.set_xticklabels(
    [f"{l} week(s)" for l in lead_times]
)

ax.set_yticks(range(len(segments)))
ax.set_yticklabels(
    [s.title() for s in segments]
)

ax.set_xlabel("Replenishment lead time")
ax.set_ylabel("Demand segment")

ax.set_title(
    "Feasibility by Demand Segment and Lead Time",
    fontsize=13,
    pad=15
)

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Feasible scenarios (%)")

plt.tight_layout()

fig.savefig(
    output_dir / "segment_lead_feasibility.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 5. Export summary tables
# ============================================================

segment_summary.to_csv(
    output_dir / "segment_feasibility.csv",
    index=False
)

segment_lead.to_csv(
    output_dir / "segment_lead_feasibility.csv",
    index=False
)

print("\nFeasibility by demand segment:")
print(segment_summary.to_string(index=False))

print("\nFeasibility by segment and lead time:")
print(heatmap_data.round(2))

print(f"\nOverall feasibility: {overall_rate:.2f}%")
print(f"Figures saved to: {output_dir}")