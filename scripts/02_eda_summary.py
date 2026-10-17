"""Reproduce the chunk 1 EDA numbers and figures from the processed panel.

Usage (after scripts/01_build_panel.py):
    python scripts/02_eda_summary.py

Writes outputs/eda_summary.json and two figures in outputs/figures.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append("src")
from load_data import load_panel  # noqa: E402

OUT = "outputs"
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
INK, INK2, GRID, BLUE, ORANGE, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#2a78d6", "#eb6834", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlesize": 11, "axes.titleweight": "bold"})

df = load_panel()
summary = {"rows": len(df), "series": int(df.groupby(["store_nbr", "item_nbr"]).ngroups),
           "items": int(df.item_nbr.nunique()), "stores": int(df.store_nbr.nunique()),
           "zero_week_share": round(float((df.units == 0).mean()), 4),
           "supply_gap_share_of_zero_weeks": round(float(df.supply_gap.sum() / (df.units == 0).sum()), 4),
           "excluded_week_share": round(float(df.exclude_week.mean()), 4),
           "promo_week_share_of_selling_weeks": round(float((df.loc[df.units > 0, "promo_days"] > 0).mean()), 4),
           "returns_units": round(float(df.returns.sum()), 1), "units": round(float(df.units.sum()), 1)}

# Extreme weeks and candidate explanations, compared with how common each label is overall
sold = df[df.units > 0].copy()
sold["ratio"] = sold.units / sold.typical_week
hol = (sold.national_holiday_days + sold.national_event_days + sold.local_holiday_days) > 0
labels = np.select([sold.earthquake_week, sold.december_week, hol, sold.promo_days > 0],
                   ["earthquake weeks", "December", "holiday or event week", "on promotion"], "none of these")
sold["label"] = labels
ext = sold[sold.ratio >= 10]
share_ext = (ext.label.value_counts(normalize=True) * 100).round(1)
share_all = (sold.label.value_counts(normalize=True) * 100).round(1)
expl = pd.DataFrame({"pct_of_10x_weeks": share_ext, "pct_of_all_selling_weeks": share_all}).fillna(0)
expl["over_represented_x"] = (expl.pct_of_10x_weeks / expl.pct_of_all_selling_weeks).round(1)
summary["weeks_10x_typical"] = int(len(ext))
summary["explanations"] = expl.reset_index(names="label").to_dict(orient="records")
by_month = (ext.wk.dt.month.value_counts(normalize=True).sort_index() * 100).round(1)
summary["pct_10x_weeks_by_month"] = {int(k): float(v) for k, v in by_month.items()}
with open(os.path.join(OUT, "eda_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps(summary, indent=2))

# Figure 1: one item that disappears from most stores at the same time (supply gap)
item = 1158720
g = df[(df.item_nbr == item) & (df.wk >= "2015-07-01")]
pv = (g.pivot(index="store_nbr", columns="wk", values="units") > 0).astype(float)
pv = pv.loc[pv.mean(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(11, 4.4))
from matplotlib.colors import ListedColormap
ax.imshow(pv.values, aspect="auto", cmap=ListedColormap(["#e9eef6", BLUE]), interpolation="nearest")
cols = list(pv.columns)
ticks = [i for i, d in enumerate(cols) if d.day <= 7 and d.month in (1, 4, 7, 10)]
ax.set_xticks(ticks); ax.set_xticklabels([cols[i].strftime("%b %Y") for i in ticks])
ax.set_yticks([]); ax.set_ylabel(f"{len(pv)} stores")
ax.set_title(f"Item {item}: blue = sold that week, light = no sales", loc="left")
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "supply_gap_example.png"), dpi=150); plt.close(fig)

# Figure 2: share of 10x weeks by month
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(range(1, 13), [by_month.get(m, 0) for m in range(1, 13)],
       color=[ORANGE if m == 12 else BLUE for m in range(1, 13)], width=0.7)
ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
ax.set_title("Weeks at 10x+ the typical week, by month (%)", loc="left")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "extreme_weeks_by_month.png"), dpi=150); plt.close(fig)
