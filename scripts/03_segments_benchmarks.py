import pandas as pd

panel = pd.read_parquet("data/processed/panel")

print("Shape:", panel.shape)
print("\nColumns:")
print(panel.columns.tolist())

print("\nFirst 5 rows:")
print(panel.head())

import sys
sys.path.append("src")

from load_data import load_panel, training_rows

df = load_panel()
train = training_rows(df, ["train"])

print("Full panel shape:", df.shape)
print("Training shape:", train.shape)

print("\nTraining date range:")
print(train["wk"].min(), "to", train["wk"].max())

print("\nNumber of training series:")
print(train[["store_nbr", "item_nbr"]].drop_duplicates().shape[0])

print("\nSplit counts:")
print(df["split"].value_counts())

import sys
sys.path.append("src")

import numpy as np
import pandas as pd

from load_data import load_panel, training_rows




# ============================================================
# 1. Load Tim's completed panel and keep training data only
# ============================================================

df = load_panel()

# Removes excluded weeks according to Tim's rules
train = training_rows(df, ["train"]).copy()

print("Training rows:", train.shape)
print(
    "Training series:",
    train[["store_nbr", "item_nbr"]].drop_duplicates().shape[0]
)


# ============================================================
# STEP 1: Calculate demand characteristics for each series
# ============================================================

def calculate_series_metrics(group):

    # Put usable training observations in chronological order
    group = group.sort_values("wk").reset_index(drop=True)

    units = group["units"]

    n_weeks = len(group)

    # --------------------------------------------------------
    # 1. Share of zero weeks
    # --------------------------------------------------------
    zero_week_share = (units == 0).mean()

    # Positions of weeks with positive sales
    positive_mask = units > 0
    positive_positions = np.flatnonzero(positive_mask.to_numpy())

    positive_units = units[positive_mask]

    n_positive = len(positive_units)

    # --------------------------------------------------------
    # 2. Average gap between sales
    #
    # IMPORTANT:
    # Use positions in the USABLE training observations,
    # not calendar dates.
    #
    # Example:
    # units:     5, 0, 0, 8, 0, 4
    # positions: 0        3     5
    #
    # intervals = 3 and 2
    # average gap = 2.5 usable weeks
    # --------------------------------------------------------
    if n_positive >= 2:
        intervals = np.diff(positive_positions)
        avg_gap_weeks = intervals.mean()
    else:
        avg_gap_weeks = np.nan

    # --------------------------------------------------------
    # 3. Variability of sales sizes
    #
    # CV^2 = (standard deviation / mean)^2
    #
    # Only positive sales are used because this measures
    # variation in demand SIZE when demand occurs.
    # --------------------------------------------------------
    if n_positive >= 2 and positive_units.mean() > 0:
        cv2 = (
            positive_units.std(ddof=1)
            / positive_units.mean()
        ) ** 2
    else:
        cv2 = np.nan

    # --------------------------------------------------------
    # Average Demand Interval (ADI)
    #
    # Number of usable observations / number of weeks
    # with positive demand
    # --------------------------------------------------------
    if n_positive > 0:
        adi = n_weeks / n_positive
    else:
        adi = np.nan

    return pd.Series({
        "n_weeks": n_weeks,
        "positive_sales_weeks": n_positive,
        "zero_week_share": zero_week_share,
        "avg_gap_weeks": avg_gap_weeks,
        "ADI": adi,
        "CV2": cv2
    })


# Calculate one row per store-item series
series_metrics = (
    train
    .groupby(["store_nbr", "item_nbr"])
    .apply(
        calculate_series_metrics,
        include_groups=False
    )
    .reset_index()
)


# ============================================================
# STEP 2: Classify demand pattern
# ============================================================

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def classify_demand(row):

    adi = row["ADI"]
    cv2 = row["CV2"]

    # Cannot classify if insufficient positive sales history
    if pd.isna(adi) or pd.isna(cv2):
        return "unclassified"

    # Frequent demand + low variability
    if adi < ADI_CUTOFF and cv2 < CV2_CUTOFF:
        return "smooth"

    # Frequent demand + high variability
    elif adi < ADI_CUTOFF and cv2 >= CV2_CUTOFF:
        return "erratic"

    # Infrequent demand + low variability
    elif adi >= ADI_CUTOFF and cv2 < CV2_CUTOFF:
        return "intermittent"

    # Infrequent demand + high variability
    else:
        return "lumpy"


series_metrics["segment"] = series_metrics.apply(
    classify_demand,
    axis=1
)


# ============================================================
# STEP 3: Check results
# ============================================================

print("\nFirst 10 series:")
print(series_metrics.head(10))

print("\nSegment counts:")
print(series_metrics["segment"].value_counts())

print("\nSegment percentages:")
print(
    series_metrics["segment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nSummary:")
print(
    series_metrics[
        [
            "zero_week_share",
            "avg_gap_weeks",
            "ADI",
            "CV2"
        ]
    ].describe()
)


# ============================================================
# STEP 4: Basic validation checks
# ============================================================

print("\nTotal series:")
print(len(series_metrics))

print("\nMissing values:")
print(
    series_metrics[
        [
            "zero_week_share",
            "avg_gap_weeks",
            "ADI",
            "CV2",
            "segment"
        ]
    ].isna().sum()
)

# %%
# ============================================================
# STEP 2: Select ~3,000 series
# 750 from each demand segment
# balanced across stores and perishable status
# ============================================================

SAMPLE_SIZE_PER_SEGMENT = 750
RANDOM_SEED = 6156

# Get item information from the loaded panel
series_info = (
    df[
        ["store_nbr", "item_nbr", "perishable"]
    ]
    .drop_duplicates()
)

# Add perishable status to segmentation results
sampling_frame = series_metrics.merge(
    series_info,
    on=["store_nbr", "item_nbr"],
    how="left"
)

sampling_frame = sampling_frame[
    sampling_frame["segment"] != "unclassified"
].copy()


# CHECK AVAILABILITY HERE
availability = pd.crosstab(
    sampling_frame["segment"],
    sampling_frame["perishable"]
)

print("\nAvailable series:")
print(availability)




def balanced_sample(group, n, random_state):

    # Randomize first
    group = group.sample(
        frac=1,
        random_state=random_state
    )

    # Create store/perishable strata
    strata = group.groupby(
        ["store_nbr", "perishable"],
        dropna=False
    )

    # Number available in each stratum
    sizes = strata.size().reset_index(name="available")

    # Allocate sample proportionally
    sizes["quota"] = (
        sizes["available"]
        / sizes["available"].sum()
        * n
    ).round().astype(int)

    # Make sure quotas add exactly to n
    difference = n - sizes["quota"].sum()

    if difference != 0:

        sizes = sizes.sort_values(
            "available",
            ascending=False
        ).reset_index(drop=True)

        step = 1 if difference > 0 else -1

        for i in range(abs(difference)):
            sizes.loc[i % len(sizes), "quota"] += step

    samples = []

    for _, row in sizes.iterrows():

        subset = group[
            (group["store_nbr"] == row["store_nbr"])
            & (group["perishable"] == row["perishable"])
        ]

        take = min(
            int(row["quota"]),
            len(subset)
        )

        if take > 0:
            samples.append(
                subset.sample(
                    n=take,
                    random_state=random_state
                )
            )

    result = pd.concat(samples)

    # Fill any shortfall caused by small strata
    if len(result) < n:

        remaining = group[
            ~group.index.isin(result.index)
        ]

        extra = remaining.sample(
            n=n - len(result),
            random_state=random_state
        )

        result = pd.concat([result, extra])

    return result.head(n)


sample_parts = []

for i, segment in enumerate(
    ["smooth", "erratic", "intermittent", "lumpy"]
):

    segment_data = sampling_frame[
        sampling_frame["segment"] == segment
    ]

    selected = balanced_sample(
        segment_data,
        SAMPLE_SIZE_PER_SEGMENT,
        RANDOM_SEED + i
    )

    sample_parts.append(selected)


chosen_series = pd.concat(
    sample_parts,
    ignore_index=True
)


# Save permanent sample
chosen_series.to_csv(
    "data/processed/chosen_series_3000.csv",
    index=False
)


print("\nChosen series:")
print(chosen_series["segment"].value_counts())

print("\nTotal selected:")
print(len(chosen_series))

print("\nPerishable balance:")
print(
    pd.crosstab(
        chosen_series["segment"],
        chosen_series["perishable"]
    )
)

print("\nNumber of stores represented:")
print(
    chosen_series.groupby("segment")["store_nbr"].nunique()
)


# ============================================================
# STEP 3: Benchmark forecasts
# ============================================================

# Always use saved sample
chosen_series = pd.read_csv(
    "data/processed/chosen_series_3000.csv"
)

sample_keys = chosen_series[
    ["store_nbr", "item_nbr", "segment"]
]

# Keep only sampled series
sample_panel = df.merge(
    sample_keys,
    on=["store_nbr", "item_nbr"],
    how="inner"
)

sample_panel = sample_panel.sort_values(
    ["store_nbr", "item_nbr", "wk"]
).copy()


# ------------------------------------------------------------
# Moving Average
# trailing 4 weeks
# ------------------------------------------------------------

sample_panel["forecast_ma4"] = (
    sample_panel
    .groupby(["store_nbr", "item_nbr"])["units"]
    .transform(
        lambda x: x.shift(1).rolling(
            window=4,
            min_periods=1
        ).mean()
    )
)


# ------------------------------------------------------------
# Seasonal Naive
# 52-week lag
# ------------------------------------------------------------

sample_panel["forecast_snaive52"] = (
    sample_panel
    .groupby(["store_nbr", "item_nbr"])["units"]
    .shift(52)
)

# Fallback if 52-week history is unavailable:
# use previous observed week
previous_week = (
    sample_panel
    .groupby(["store_nbr", "item_nbr"])["units"]
    .shift(1)
)

sample_panel["forecast_snaive52"] = (
    sample_panel["forecast_snaive52"]
    .fillna(previous_week)
)


# ------------------------------------------------------------
# Croston Classic
# alpha = 0.1
# ------------------------------------------------------------

def croston_forecast(series, alpha=0.1):

    y = series.to_numpy(dtype=float)

    forecasts = np.full(len(y), np.nan)

    positive = np.flatnonzero(y > 0)

    if len(positive) == 0:
        return pd.Series(
            forecasts,
            index=series.index
        )

    first = positive[0]

    # Initial positive demand size
    z = y[first]

    # Initial demand interval
    p = 1.0

    # Number of periods since last positive demand
    q = 1.0

    for t in range(first + 1, len(y)):

        # Forecast BEFORE observing current demand
        forecasts[t] = z / p

        if y[t] > 0:

            # Update demand size
            z = z + alpha * (y[t] - z)

            # Update interval
            p = p + alpha * (q - p)

            q = 1.0

        else:

            q += 1.0

    return pd.Series(
        forecasts,
        index=series.index
    )


sample_panel["forecast_croston"] = (
    sample_panel
    .groupby(
        ["store_nbr", "item_nbr"],
        group_keys=False
    )["units"]
    .apply(
        lambda x: croston_forecast(
            x,
            alpha=0.1
        )
    )
)

# %%
# ============================================================
# STEP 4: Evaluate validation folds
# ============================================================

validation = sample_panel[
    sample_panel["split"].isin(
        ["val1", "val2", "val3"]
    )
    & (~sample_panel["exclude_week"])
].copy()


forecast_columns = {
    "Moving Average (4-week)": "forecast_ma4",
    "Seasonal Naive (52-week)": "forecast_snaive52",
    "Croston (alpha=0.1)": "forecast_croston"
}


results = []

for segment in [
    "smooth",
    "erratic",
    "intermittent",
    "lumpy"
]:

    seg = validation[
        validation["segment"] == segment
    ]

    for model_name, forecast_col in forecast_columns.items():

        valid = seg[
            seg[forecast_col].notna()
        ].copy()

        actual = valid["units"]
        forecast = valid[forecast_col]

        absolute_error = (
            actual - forecast
        ).abs()

        # MAE
        mae = absolute_error.mean()

        # WAPE
        if actual.abs().sum() > 0:

            wape = (
                absolute_error.sum()
                / actual.abs().sum()
            )

        else:
            wape = np.nan

        results.append({
            "segment": segment,
            "model": model_name,
            "n_obs": len(valid),
            "MAE": mae,
            "WAPE": wape
        })


benchmark_results = pd.DataFrame(results)

print("\nBenchmark results:")
print(
    benchmark_results
    .sort_values(["segment", "WAPE"])
    .to_string(index=False)
)

import os

os.makedirs(
    "outputs",
    exist_ok=True
)


# Save table
benchmark_results.to_csv(
    "outputs/benchmark_results.csv",
    index=False
)


# ============================================================
# STEP 5: Progress-report figure
# ============================================================


import matplotlib.pyplot as plt



plot_data = (
    benchmark_results
    .pivot(
        index="segment",
        columns="model",
        values="WAPE"
    )
)

plot_data = plot_data.loc[
    ["smooth", "erratic", "intermittent", "lumpy"]
]


ax = plot_data.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title(
    "Benchmark Forecast Accuracy by Demand Segment"
)

ax.set_xlabel(
    "Demand Segment"
)

ax.set_ylabel(
    "WAPE"
)

ax.legend(
    title="Benchmark"
)

plt.xticks(
    rotation=0
)

plt.tight_layout()

plt.savefig(
    "outputs/benchmark_wape_by_segment.png",
    dpi=300
)

plt.show()


availability = pd.crosstab(
    sampling_frame["segment"],
    sampling_frame["perishable"]
)

print("\nAvailable series by segment and perishable:")
print(availability)

raise SystemExit