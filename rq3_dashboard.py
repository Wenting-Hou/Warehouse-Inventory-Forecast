
"""
RQ3: Forecast-driven inventory policy optimization.

Benchmark:
    data/processed/chosen_series_3000.csv

Evaluation:
    3,000 selected store-item series
    750 series per demand segment

Forecasting methods:
    Moving Average (4-week)
    Seasonal Naive (52-week)
    Croston (alpha=0.1)

Run:
    python -m streamlit run rq3_dashboard.py
"""

import pandas as pd
import streamlit as st
import pyarrow.dataset as ds
import altair as alt
from pathlib import Path
import numpy as np

from src.rq3_engine import (
    MODELS,
    evaluate_calibration,
    evaluate_test,
)

TARGET_FILL = 0.95
LEAD_TIMES = [1, 2, 3, 4]

st.set_page_config(
    page_title="Inventory Policy Optimization",
    layout="wide",
)

st.title("Inventory Policy Optimization")
st.caption(
    "DSBA 6156 · Team 1 · Corporación Favorita · "
)

st.info(
    "**Research objective:** Which forecasting-based replenishment "
    "policy achieves a 95% unit fill rate with the lowest average "
    "inventory, and how does performance change with demand type "
    "and supplier lead time?"
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def sample_data():
    return pd.read_csv(
        "data/processed/chosen_series_3000.csv"
    )


@st.cache_data
def item_metadata():
    path = Path("data/processed/items.parquet")

    if path.exists():
        items = pd.read_parquet(path)
    else:
        csv_path = Path("data/raw/items.csv")
        if not csv_path.exists():
            raise FileNotFoundError(
                "Cannot find items.parquet or items.csv"
            )
        items = pd.read_csv(csv_path)

    required = {"item_nbr", "family"}
    missing = required - set(items.columns)

    if missing:
        raise ValueError(
            f"Item metadata missing columns: {missing}"
        )

    items = items[["item_nbr", "family"]].copy()
    items["item_nbr"] = pd.to_numeric(
        items["item_nbr"], errors="raise"
    ).astype("int64")
    items["family"] = (
        items["family"].astype("string").str.strip().str.upper()
    )

    return items.drop_duplicates("item_nbr")


@st.cache_data
def sample_with_family():
    sample = sample_data().copy()
    sample["item_nbr"] = pd.to_numeric(
        sample["item_nbr"], errors="raise"
    ).astype("int64")

    sample["segment"] = (
        sample["segment"].astype(str).str.lower()
    )

    sample = sample.merge(
        item_metadata(),
        on="item_nbr",
        how="left",
        validate="many_to_one",
    )

    if sample["family"].isna().any():
        missing = sample.loc[
            sample["family"].isna(), "item_nbr"
        ].unique()
        raise ValueError(
            f"Missing family metadata for {len(missing)} items"
        )

    return sample


@st.cache_data
def series_data(store, item):
    dataset = ds.dataset(
        "data/processed/panel",
        format="parquet",
    )

    table = dataset.to_table(
        filter=(
            (ds.field("store_nbr") == store)
            & (ds.field("item_nbr") == item)
        ),
        columns=[
            "store_nbr",
            "item_nbr",
            "wk",
            "units",
            "split",
            "exclude_week",
        ],
    )

    df = table.to_pandas().sort_values("wk")

    df["wk"] = pd.to_datetime(df["wk"])
    df["exclude_week"] = (
        df["exclude_week"]
        .fillna(False)
        .astype(bool)
    )

    return df



@st.cache_data
def compare(
    store,
    item,
    lead_time,
    family,
    shelf_life_adjustment=0,
):
    series = series_data(store, item)

    calib, calib_traces = evaluate_calibration(
        series,
        lead_time=lead_time,
        target_fill=TARGET_FILL,
        family=family,
        shelf_life_adjustment=shelf_life_adjustment,
    )

    test, test_traces = evaluate_test(
        series,
        calib,
        lead_time=lead_time,
        family=family,
        shelf_life_adjustment=shelf_life_adjustment,
    )

    return calib, calib_traces, test, test_traces




# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

sample = sample_with_family()

segment_descriptions = {
    "smooth": "Frequent, relatively stable demand",
    "erratic": "Frequent demand with variable quantities",
    "intermittent": "Infrequent demand with stable quantities",
    "lumpy": "Infrequent, highly variable demand",
}

st.sidebar.header("Experiment Settings")

# 1. Demand segment filter
segment = st.sidebar.selectbox(
    "Demand segment",
    ["All", "smooth", "erratic", "intermittent", "lumpy"],
)

# 2. Product family filter
family_filter = st.sidebar.selectbox(
    "Product family",
    ["All"] + sorted(sample["family"].unique().tolist()),
)

# 3. Shelf-life sensitivity
shelf_life_adjustment = st.sidebar.selectbox(
    "Shelf-life sensitivity (weeks)",
    [-1, 0, 1],
    index=1,
    format_func=lambda x: {
        -1: "Shorter shelf life (-1)",
         0: "Baseline",
         1: "Longer shelf life (+1)",
    }[x],
)

# 4. Apply filters
subset = sample.copy()

if segment != "All":
    subset = subset.loc[
        subset["segment"].eq(segment)
    ]

if family_filter != "All":
    subset = subset.loc[
        subset["family"].eq(family_filter)
    ]

if subset.empty:
    st.warning(
        "No sampled series match the selected filters."
    )
    st.stop()

st.sidebar.caption(
    f"{len(subset):,} sampled series available"
)

# 5. Store selection

# Store selection: one store or all stores
store_options = ["All"] + sorted(
    subset["store_nbr"].astype(int).unique().tolist()
)

store = st.sidebar.selectbox(
    "Store",
    store_options,
)

# Available items depend on selected store
if store == "All":
    item_source = subset
else:
    item_source = subset.loc[
        subset["store_nbr"].eq(store)
    ]

item_options = ["All"] + sorted(
    item_source["item_nbr"].astype(int).unique().tolist()
)

item = st.sidebar.selectbox(
    "Item",
    item_options,
)

# Apply store and item filters
selected_subset = subset.copy()

if store != "All":
    selected_subset = selected_subset.loc[
        selected_subset["store_nbr"].eq(store)
    ]

if item != "All":
    selected_subset = selected_subset.loc[
        selected_subset["item_nbr"].eq(item)
    ]

st.sidebar.caption(
    f"{len(selected_subset):,} store-item series selected"
)


# 7. Lead-time selection
lead_time = st.sidebar.selectbox(
    "Supplier lead time (weeks)",
    LEAD_TIMES,
)

# 8. Selected series metadata

# Tabs 1-3 require one specific series
single_series_mode = (
    store != "All" and item != "All"
)

if single_series_mode:
    selected = selected_subset.iloc[0]
    actual_segment = str(selected["segment"]).lower()
    actual_family = str(selected["family"])
else:
    selected = None
    actual_segment = "All"
    actual_family = "All"

if single_series_mode:
    st.subheader(
        f"Store {store} · Item {item} · "
        f"{actual_segment.capitalize()} demand · "
        f"{actual_family}"
    )

st.sidebar.divider()
st.sidebar.markdown("**Selected series**")
st.sidebar.write(f"Store: {store}")
st.sidebar.write(f"Item: {item}")
st.sidebar.write(
    f"Segment: {actual_segment.capitalize()}"
)
st.sidebar.write(f"Family: {actual_family}")

st.sidebar.caption(
    segment_descriptions.get(
        actual_segment,
        "Demand characteristics unavailable",
    )
)

st.sidebar.info(
    "Supplier lead times are simulation assumptions, "
    "not observed delivery times."
)



# 10. Load selected series

# Run a single-series simulation only when both IDs are selected
if single_series_mode:

    series = series_data(int(store), int(item))

    if series.empty:
        st.error("No weekly data found for this series.")
        st.stop()

    try:
        calib, calib_traces, test, test_traces = compare(
            int(store),
            int(item),
            lead_time,
            actual_family,
            shelf_life_adjustment,
        )

    except (ValueError, KeyError) as exc:
        st.error(f"Simulation failed: {exc}")
        st.stop()

else:
    st.info(
        f"{len(selected_subset):,} store-item series selected. "
        "Use Tab 4 to run a batch comparison, or select "
        "a specific store and item for Tabs 1–3."
    )




# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def prepare_summary(summary):
    result = summary.copy()

    result["target_met"] = (
        result["fill_rate"] >= TARGET_FILL
    )

    result["target_status"] = result["target_met"].map({
        True: "Meets 95%",
        False: "Below 95%",
    })

    return result


def policy_scatter(summary, title):
    data = prepare_summary(summary)
    data = data.dropna(
        subset=["fill_rate", "average_stock"]
    )

    if data.empty:
        st.warning("No valid policy results to plot.")
        return

    points = (
        alt.Chart(data)
        .mark_circle(size=150)
        .encode(
            x=alt.X(
                "average_stock:Q",
                title="Weekly beginning/ending inventory (average)",
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y(
                "fill_rate:Q",
                title="Unit fill rate",
                axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color(
                "model:N",
                title="Forecast model",
            ),
            shape=alt.Shape(
                "target_status:N",
                title="95% target",
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip(
                    "fill_rate:Q",
                    title="Fill rate",
                    format=".1%",
                ),
                alt.Tooltip(
                    "average_stock:Q",
                    title="Average inventory",
                    format=".2f",
                ),
                alt.Tooltip(
                    "lost_units:Q",
                    title="Lost units",
                    format=".2f",
                ),
                alt.Tooltip(
                "spoiled_units:Q",
                title="Spoiled units",
                format=".2f",
                ),
                "target_status:N",
            ],
        )
    )

    target_line = (
        alt.Chart(
            pd.DataFrame({"target": [TARGET_FILL]})
        )
        .mark_rule(
            color="red",
            strokeDash=[6, 4],
        )
        .encode(y="target:Q")
    )

    chart = (
        (points + target_line)
        .properties(height=380, title=title)
        .interactive()
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )


def show_summary(summary):
    columns = [
        "model",
        "fill_rate",
        "average_stock",
        "lost_units",
        "spoiled_units",
        "total_ordered",
        "initial_stock",
        "safety_multiplier",
        "target_status",
    ]

    data = prepare_summary(summary)

    visible = [
        col for col in columns
        if col in data.columns
    ]

    st.dataframe(
        data[visible],
        column_config={
            "model": "Forecast model",
            "fill_rate": st.column_config.ProgressColumn(
            "Fill rate",
            min_value=0.0,
            max_value=1.0,
            format="percent",
            ),
            
            "average_stock": st.column_config.NumberColumn(
                "Average inventory", format="%.2f"
            ),
            "lost_units": st.column_config.NumberColumn(
                "Lost units", format="%.2f"
            ),
            "spoiled_units": st.column_config.NumberColumn(
            "Spoiled units",
            format="%.2f",
            ),
            "total_ordered": st.column_config.NumberColumn(
                "Total ordered", format="%.2f"
            ),
            "initial_stock": st.column_config.NumberColumn(
                "Initial stock", format="%.2f"
            ),
            "safety_multiplier": st.column_config.NumberColumn(
                "Safety multiplier", format="%.2f"
            ),
        },
    hide_index=True,
    use_container_width=True,
    )


def best_feasible_policy(summary):
    valid = summary.loc[
        summary["fill_rate"] >= TARGET_FILL
    ]

    if valid.empty:
        return None

    return valid.sort_values(
        ["average_stock", "lost_units"]
    ).iloc[0]
 
@st.cache_data(show_spinner=False)
def evaluate_sample_batch(
    sample_rows,
    lead_time,
    shelf_life_adjustment,
):
    results = []
    failures = []

    for row in sample_rows:
        store = int(row["store_nbr"])
        item = int(row["item_nbr"])
        family = str(row["family"])
        segment = str(row["segment"])

        try:
            _, _, test_summary, test_traces = compare(
                store,
                item,
                lead_time,
                family,
                shelf_life_adjustment,
            )

            for result in test_summary.to_dict("records"):
                model = result["model"]
                trace = test_traces[model]
                valid = trace.loc[
                    ~trace["exclude_week"].astype(bool)
                ]

                results.append({
                    "store_nbr": store,
                    "item_nbr": item,
                    "family": family,
                    "segment": segment,
                    "model": model,
                    "lead_time": lead_time,
                    "safety_multiplier": result[
                        "safety_multiplier"
                    ],
                    "fill_rate": result["fill_rate"],
                    "average_stock": result["average_stock"],
                    "lost_units": result["lost_units"],
                    "spoiled_units": result["spoiled_units"],
                    "fulfilled_units": float(
                        valid["fulfilled"].sum()
                    ),
                    "demand_units": float(
                        valid["demand"].sum()
                    ),
                    "scored_weeks": len(valid),
                })

        except (ValueError, KeyError, FileNotFoundError) as exc:
            failures.append({
                "store_nbr": store,
                "item_nbr": item,
                "error": str(exc),
            })

    return pd.DataFrame(results), pd.DataFrame(failures)


def aggregate_inventory_results(results, group_cols):
    """Aggregate series-level results without averaging fill rates."""
    if results.empty:
        return pd.DataFrame()

    rows = []

    for keys, group in results.groupby(
        group_cols, dropna=False
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        total_demand = group["demand_units"].sum()
        total_fulfilled = group["fulfilled_units"].sum()
        total_scored_weeks = group["scored_weeks"].sum()

        # Weighted mean of weekly average inventory,
        # not a sum of average stock across series.
        weighted_inventory = (
            group["average_stock"] * group["scored_weeks"]
        ).sum()

        rows.append({
            **dict(zip(group_cols, keys)),
            "series_count": len(group),
            "fill_rate": (
                total_fulfilled / total_demand
                if total_demand > 0 else np.nan
            ),
            "average_stock": (
                weighted_inventory / total_scored_weeks
                if total_scored_weeks > 0 else np.nan
            ),
            "lost_units": group["lost_units"].sum(),
            "spoiled_units": group["spoiled_units"].sum(),
            "demand_units": total_demand,
            "scored_weeks": total_scored_weeks,
            "share_meeting_95": (
                group["fill_rate"].ge(TARGET_FILL).mean()
            ),
        })

    return pd.DataFrame(rows)

def aggregate_policy_comparison(results, group_cols):
    """
    Compare forecasting policies within each selected
    family/segment group using held-out test results.
    """
    grouped = aggregate_inventory_results(
        results,
        group_cols + ["model"],
    )

    if grouped.empty:
        return grouped

    grouped["target_met"] = (
        grouped["fill_rate"] >= TARGET_FILL
    )

    grouped["target_status"] = np.where(
        grouped["target_met"],
        "Meets 95%",
        "Below 95%",
    )

    # Inventory per unit fulfilled is an additional
    # descriptive efficiency indicator.
    return grouped


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------


tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Policy Comparison",
    "Inventory Timeline",
    "Segment & Lead-Time Analysis",
    "Family & Segment Comparison",
    "Research Notes",
])

# ==================================================
# TAB 1: POLICY COMPARISON
# ==================================================

with tab1:
    st.header("Forecast Policy Comparison")
    st.markdown(
        "**RQ3:** Which forecasting approach achieves higher service "
        "levels with less inventory?"
    )

    comparison_view = st.radio(
        "Comparison level",
        ["Family & Segment", "Single Series"],
        horizontal=True,
        key="policy_comparison_view",
    )

    if comparison_view == "Family & Segment":
        st.caption(
            "Held-out test results from Tab 4. Product family, demand "
            "segment, store, item and lead time come from the sidebar."
        )

        batch_results = st.session_state.get("rq3_batch_results")
        batch_settings = st.session_state.get("rq3_batch_settings")

        # Tab 4 currently saves a tuple of six sidebar filters
        # followed by the batch size. Accept its existing format.
        current_filters = (
            lead_time,
            shelf_life_adjustment,
            segment,
            family_filter,
            store,
            item,
        )
        if isinstance(batch_settings, (tuple, list)):
            settings_match = (
                len(batch_settings) >= 6
                and tuple(batch_settings[:6]) == current_filters
            )
        elif isinstance(batch_settings, dict):
            # Also support the dictionary format if Tab 4 was updated.
            expected = {
                "lead_time": int(lead_time),
                "shelf_life_adjustment": int(shelf_life_adjustment),
                "segment": str(segment),
                "family": str(family_filter),
                "store": str(store),
                "item": str(item),
            }
            settings_match = all(
                str(batch_settings.get(k)) == str(v)
                for k, v in expected.items()
            )
        else:
            settings_match = False

        has_results = (
            isinstance(batch_results, pd.DataFrame)
            and not batch_results.empty
        )

        if not has_results:
            st.info(
                "No completed batch results are saved in this Streamlit "
                "session. Go to Tab 4 and run the comparison."
            )
        elif not settings_match:
            st.warning(
                "Saved batch results were generated with different "
                "sidebar settings. Run Tab 4 with the current selections."
            )
            with st.expander("See saved and current settings"):
                st.write("Saved:", batch_settings)
                st.write("Current:", current_filters)
        else:
            # Tab 4 already evaluates selected_subset, which reflects
            # ALL sidebar filters. Do not add duplicate dropdowns.
            filtered = batch_results.copy()
            if segment != "All":
                filtered = filtered.loc[
                    filtered["segment"].astype(str).str.lower().eq(
                        str(segment).lower()
                    )
                ]
            if family_filter != "All":
                filtered = filtered.loc[
                    filtered["family"].astype(str).str.upper().eq(
                        str(family_filter).upper()
                    )
                ]
            if store != "All":
                filtered = filtered.loc[
                    pd.to_numeric(filtered["store_nbr"]).eq(int(store))
                ]
            if item != "All":
                filtered = filtered.loc[
                    pd.to_numeric(filtered["item_nbr"]).eq(int(item))
                ]

            st.subheader("Selected Research Scope")
            st.caption(
                f"Segment: {segment} | Family: {family_filter} | "
                f"Store: {store} | Item: {item} | "
                f"Lead time: {lead_time} week(s)"
            )

            if filtered.empty:
                st.warning("No saved results match the sidebar filters.")
            else:
                n_series = filtered[
                    ["store_nbr", "item_nbr"]
                ].drop_duplicates().shape[0]
                n_models = filtered["model"].nunique()
                st.caption(
                    f"Evaluated {n_series:,} of "
                    f"{len(selected_subset):,} matching benchmark series; "
                    f"{n_models} forecasting model(s)."
                )
                if n_models < len(MODELS):
                    st.warning(
                        "Not all forecasting models appear in these "
                        "results. Check Tab 4 for failed evaluations."
                    )
                if n_series < len(selected_subset):
                    st.info(
                        "This is a partial batch, not the full filtered "
                        "benchmark. Interpret findings as preliminary."
                    )

                model_comparison = aggregate_inventory_results(
                    filtered, ["model"]
                )
                model_comparison["target_met"] = (
                    model_comparison["fill_rate"] >= TARGET_FILL
                )
                model_comparison["target_status"] = np.where(
                    model_comparison["target_met"],
                    "Meets target", "Below target",
                )
                feasible = model_comparison.loc[
                    model_comparison["target_met"]
                ].sort_values(["average_stock", "lost_units"])
                best = feasible.iloc[0] if not feasible.empty else None

                st.subheader("Overall Policy Performance")
                m1, m2, m3 = st.columns(3)
                m1.metric("Service-level target", f"{TARGET_FILL:.0%}")
                m2.metric(
                    "Models meeting target",
                    f"{len(feasible)} / {len(model_comparison)}",
                )
                m3.metric(
                    "Lowest feasible avg. inventory",
                    f"{best['average_stock']:.2f}"
                    if best is not None else "N/A",
                )
                if best is None:
                    st.warning(
                        "No model meets the 95% pooled fill-rate target "
                        "for this evaluated batch."
                    )
                else:
                    st.success(
                        f"**{best['model']}** has the lowest average "
                        "inventory among the models meeting the 95% "
                        "pooled fill-rate target."
                    )

                st.subheader("Service Level vs Average Inventory")
                points = alt.Chart(model_comparison).mark_circle(
                    size=240
                ).encode(
                    x=alt.X(
                        "average_stock:Q",
                        title="Average weekly inventory (units)",
                        scale=alt.Scale(zero=False),
                    ),
                    y=alt.Y(
                        "fill_rate:Q",
                        title="Pooled unit fill rate",
                        axis=alt.Axis(format=".0%"),
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    color=alt.Color("model:N", title="Forecast model"),
                    shape=alt.Shape(
                        "target_status:N", title="Target status"
                    ),
                    tooltip=[
                        "model:N",
                        alt.Tooltip("fill_rate:Q", format=".1%"),
                        alt.Tooltip("average_stock:Q", format=".2f"),
                        alt.Tooltip("share_meeting_95:Q", format=".1%"),
                        "series_count:Q",
                        alt.Tooltip("lost_units:Q", format=".0f"),
                        alt.Tooltip("spoiled_units:Q", format=".0f"),
                    ],
                )
                target_rule = alt.Chart(
                    pd.DataFrame({"target": [TARGET_FILL]})
                ).mark_rule(color="red", strokeDash=[6, 4]).encode(
                    y="target:Q"
                )
                st.altair_chart(
                    (points + target_rule).properties(height=390),
                    use_container_width=True,
                )

                st.subheader("Forecasting Model Performance")
                cols = [
                    "model", "series_count", "fill_rate",
                    "average_stock", "share_meeting_95",
                    "lost_units", "spoiled_units", "target_status",
                ]
                display = model_comparison[cols].copy()
                display["fill_rate"] *= 100
                display["share_meeting_95"] *= 100
                st.dataframe(
                    display.sort_values("average_stock"),
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "model": "Forecast model",
                        "series_count": "Series",
                        "fill_rate": st.column_config.NumberColumn(
                            "Pooled fill rate (%)", format="%.1f"
                        ),
                        "average_stock": st.column_config.NumberColumn(
                            "Average inventory", format="%.2f"
                        ),
                        "share_meeting_95": st.column_config.NumberColumn(
                            "Series meeting 95% (%)", format="%.1f"
                        ),
                        "lost_units": st.column_config.NumberColumn(
                            "Lost units", format="%.0f"
                        ),
                        "spoiled_units": st.column_config.NumberColumn(
                            "Spoiled units", format="%.0f"
                        ),
                    },
                )

                st.subheader("Performance by Demand Segment")
                by_segment = aggregate_inventory_results(
                    filtered, ["segment", "model"]
                )
                segment_chart = alt.Chart(by_segment).mark_bar().encode(
                    x=alt.X("model:N", title="Forecast model"),
                    y=alt.Y(
                        "fill_rate:Q",
                        title="Pooled fill rate",
                        axis=alt.Axis(format=".0%"),
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    color=alt.Color("model:N", legend=None),
                    column=alt.Column(
                        "segment:N", title="Demand segment"
                    ),
                    tooltip=[
                        "segment:N", "model:N",
                        alt.Tooltip("fill_rate:Q", format=".1%"),
                        alt.Tooltip("average_stock:Q", format=".2f"),
                        "series_count:Q",
                    ],
                ).properties(width=160, height=260)
                st.altair_chart(segment_chart)
                st.dataframe(
                    by_segment.sort_values(["segment", "model"]),
                    hide_index=True,
                    use_container_width=True,
                )

                st.subheader("Performance by Product Family")
                by_family = aggregate_inventory_results(
                    filtered, ["family", "model"]
                )
                st.dataframe(
                    by_family.sort_values(["family", "model"]),
                    hide_index=True,
                    use_container_width=True,
                )

                st.subheader("Best Feasible Policy by Family and Segment")
                by_both = aggregate_inventory_results(
                    filtered, ["family", "segment", "model"]
                )
                winners = []
                for (fam, seg), group in by_both.groupby(
                    ["family", "segment"]
                ):
                    eligible = group.loc[
                        group["fill_rate"] >= TARGET_FILL
                    ].sort_values(["average_stock", "lost_units"])
                    if eligible.empty:
                        winners.append({
                            "family": fam,
                            "segment": seg,
                            "preferred_model": "No feasible model",
                            "fill_rate": np.nan,
                            "average_stock": np.nan,
                            "series_count": int(group["series_count"].max()),
                        })
                    else:
                        winner = eligible.iloc[0]
                        winners.append({
                            "family": fam,
                            "segment": seg,
                            "preferred_model": winner["model"],
                            "fill_rate": winner["fill_rate"],
                            "average_stock": winner["average_stock"],
                            "series_count": int(winner["series_count"]),
                        })
                st.dataframe(
                    pd.DataFrame(winners).sort_values(
                        ["family", "segment"]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption(
                    "A preferred policy is chosen only when its pooled "
                    "fill rate reaches 95%. Also examine the proportion "
                    "of individual series meeting 95%, especially in "
                    "small family–segment groups."
                )
                st.download_button(
                    "Download policy comparison (CSV)",
                    model_comparison.to_csv(index=False),
                    file_name="rq3_policy_comparison.csv",
                    mime="text/csv",
                    key="download_policy_comparison",
                )

    else:
        # ==================================================
        # VIEW B: SINGLE SERIES COMPARISON
        # ==================================================
        if not single_series_mode:
            st.info(
                "Select a specific Store and Item in the sidebar "
                "to view one store–item series."
            )
        else:
            period = st.radio(
                "Evaluation period",
                ["Test", "Calibration"],
                horizontal=True,
                key="comparison_period",
            )
            summary = test if period == "Test" else calib
            st.caption(
                "Calibration selects safety multipliers; held-out "
                "test evaluates the frozen policies."
            )
            best = best_feasible_policy(summary)
            c1, c2, c3 = st.columns(3)
            c1.metric("Service-level target", f"{TARGET_FILL:.0%}")
            c2.metric(
                "Models meeting target",
                f"{int((summary['fill_rate'] >= TARGET_FILL).sum())} "
                f"/ {len(summary)}",
            )
            c3.metric(
                "Lowest feasible avg. inventory",
                f"{best['average_stock']:.2f}"
                if best is not None else "N/A",
            )
            if best is None:
                st.warning(
                    "No tested policy reaches the 95% fill-rate "
                    "target for this series and lead time."
                )
            st.subheader("Service Level vs Average Inventory")
            policy_scatter(summary, f"{period} policy trade-off")
            st.subheader("Model Performance Table")
            show_summary(summary)
            st.subheader("Inventory Outcomes by Forecast Model")
            metrics = summary.melt(
                id_vars=["model"],
                value_vars=["average_stock", "lost_units", "spoiled_units"],
                var_name="metric",
                value_name="value",
            )
            outcome_chart = alt.Chart(metrics).mark_bar().encode(
                x=alt.X("model:N", title="Forecast model"),
                y=alt.Y("value:Q", title="Units"),
                color=alt.Color("model:N", legend=None),
                column=alt.Column("metric:N", title=None),
                tooltip=[
                    "model:N", "metric:N",
                    alt.Tooltip("value:Q", format=".2f"),
                ],
            ).properties(width=180, height=260)
            st.altair_chart(outcome_chart)
            if period == "Calibration":
                st.warning(
                    "Calibration performance is for parameter selection. "
                    "Use held-out test results for RQ3 conclusions."
                )



# ==================================================
# TAB 2: INVENTORY TIMELINE
# ==================================================

with tab2:
    if not single_series_mode:
        st.info(
            "Select one store and one item to view "
            "the weekly inventory timeline."
        )

    else:
        st.header("Weekly Inventory Behavior")

        timeline_period = st.radio(
            "Period",
            ["Test", "Calibration"],
            horizontal=True,
            key="timeline_period",
        )

        traces = (
            test_traces
            if timeline_period == "Test"
            else calib_traces
        )

        model = st.selectbox(
            "Forecast model",
            list(MODELS),
            key="timeline_model",
        )

        trace = traces[model].copy()
        trace["wk"] = pd.to_datetime(trace["wk"])

        st.subheader("Demand and Fulfillment")

        demand_columns = [
            "demand",
            "fulfilled",
            "lost_units",
        ]

        st.line_chart(
            trace.set_index("wk")[demand_columns],
            use_container_width=True,
        )

        st.caption(
            "Demand is proxied by recorded sales. "
            "Lost units are simulated unmet demand, "
            "not observed historical stockouts."
        )

        st.subheader("Inventory and Deliveries")

        
        
        inventory_columns = [
            "starting_stock",
            "ending_stock",
            "average_week_stock",
            "received",
            "order_qty",
            "spoiled_units",
        ]

        st.line_chart(
            trace.set_index("wk")[inventory_columns],
            use_container_width=True,
        )



        
        
        st.subheader("Weekly Spoilage")

        shelf_life_rules = {
            "BREAD/BAKERY": 1,
            "DELI": 1,
            "PREPARED FOODS": 1,
            "SEAFOOD": 1,
            "MEATS": 1,
            "POULTRY": 1,
            "DAIRY": 2,
            "EGGS": 3,
        }

        family_name = actual_family.strip().upper()

        baseline_shelf_life = shelf_life_rules.get(
            family_name
        )

        total_spoiled = float(
            trace["spoiled_units"].sum()
        )

        if baseline_shelf_life is None:
            st.info(
                f"{family_name} is treated as nonperishable "
                "in the current inventory model. "
                "Spoilage is therefore always zero."
            )

        else:
            effective_shelf_life = max(
                1,
                baseline_shelf_life + shelf_life_adjustment,
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Assumed shelf life",
                f"{effective_shelf_life} week(s)",
            )

            col2.metric(
                "Total simulated spoilage",
                f"{total_spoiled:,.1f} units",
            )

            if total_spoiled == 0:
                st.warning(
                    "This product is perishable, but no "
                    "inventory expired during the selected "
                    "simulation period. Check inventory "
                    "levels and replenishment behavior."
                )

            else:
                st.success(
                    f"{total_spoiled:,.1f} units expired "
                    "during the selected simulation period."
                )

        st.bar_chart(
            trace.set_index("wk")[["spoiled_units"]],
            use_container_width=True,
        )

        with st.expander("Inspect spoilage and inventory"):
            debug_columns = [
                "wk",
                "demand",
                "starting_stock",
                "received",
                "fulfilled",
                "spoiled_units",
                "ending_stock",
                "order_qty",
            ]

            st.dataframe(
                trace[debug_columns],
                hide_index=True,
                use_container_width=True,
            )



# ==================================================
# TAB 3: SEGMENT AND LEAD-TIME ANALYSIS
# ==================================================

with tab3:

    if not single_series_mode:
        st.info(
            "Select one store and one item to view "
            "the weekly inventory timeline."
        )

    else:
        st.header("Demand Segment and Lead-Time Analysis")

        st.info(
            "This tab currently evaluates the selected series "
            "under different lead times. It does not yet report "
            "aggregate results for all 3,000 series."
        )

        st.subheader("Validation WAPE by Segment")

        wape = pd.DataFrame({
            "Segment": [
                "Smooth",
                "Erratic",
                "Intermittent",
                "Lumpy",
            ],
            "MA-4": [26.5, 57.5, 53.2, 95.5],
            "Seasonal Naive": [40.9, 85.5, 93.2, 92.2],
            "Croston": [25.9, 59.1, 58.0, 99.9],
        })

        st.dataframe(
            wape,
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Validation WAPE (%) from Team 1's mid-term report. "
            "Lower is better. These are forecasting results, "
            "not inventory simulation results."
        )

        st.markdown(
            "**Follow-up question:** Does the model with "
            "the lowest forecasting error also achieve the "
            "95% service target with less inventory?"
        )

        st.subheader(
            "Lead-Time Sensitivity — Selected Series"
        )

        sensitivity_rows = []

        with st.spinner(
            "Running calibration and test for lead times 1–4"
        ):
            for L in LEAD_TIMES:
                try:
                    _, _, test_L, _ = compare(
                        int(store),
                        int(item),
                        L,
                        actual_family,
                        shelf_life_adjustment,
                    )

                    for row in test_L.to_dict("records"):
                        sensitivity_rows.append({
                            "lead_time": L,
                            **row,
                        })

                except (ValueError, KeyError) as exc:
                    st.warning(
                        f"Lead time {L} could not be evaluated: "
                        f"{exc}"
                    )

        if sensitivity_rows:
            sensitivity = pd.DataFrame(
                sensitivity_rows
            )

            metric = st.selectbox(
                "Compare metric",
                [
                    "fill_rate",
                    "average_stock",
                    "lost_units",
                    "spoiled_units",
                ],
                format_func=lambda x: {
                    "fill_rate": "Unit fill rate",
                    "average_stock": "Average inventory",
                    "lost_units": "Lost units",
                    "spoiled_units": "Spoiled units",
                }[x],
            )

            sensitivity_chart = (
                alt.Chart(sensitivity)
                .mark_line(point=True)
                .encode(
                    x=alt.X(
                        "lead_time:O",
                        title="Supplier lead time (weeks)",
                    ),
                    y=alt.Y(
                        f"{metric}:Q",
                        title=metric.replace("_", " ").title(),
                        axis=(
                            alt.Axis(format=".0%")
                            if metric == "fill_rate"
                            else alt.Axis()
                        ),
                    ),
                    color=alt.Color(
                        "model:N",
                        title="Forecast model",
                    ),
                    tooltip=[
                        "model:N",
                        "lead_time:O",
                        alt.Tooltip(
                            f"{metric}:Q",
                            format=(
                                ".1%"
                                if metric == "fill_rate"
                                else ".2f"
                            ),
                        ),
                    ],
                )
                .properties(height=350)
            )

            if metric == "fill_rate":
                target = (
                    alt.Chart(
                        pd.DataFrame({
                            "target": [TARGET_FILL]
                        })
                    )
                    .mark_rule(
                        color="red",
                        strokeDash=[6, 4],
                    )
                    .encode(y="target:Q")
                )
                sensitivity_chart = (
                    sensitivity_chart + target
                )

            st.altair_chart(
                sensitivity_chart,
                use_container_width=True,
            )

            st.dataframe(
                sensitivity,
                hide_index=True,
                use_container_width=True,
            )

        st.divider()

        st.subheader("Future 3,000-Series Comparison")

        st.markdown(
            "The batch analysis should report results by "
            "Smooth, Erratic, Intermittent and Lumpy demand, "
            "including:"
        )

        st.markdown(
            "- Median and pooled unit fill rate\n"
            "- Average inventory and lost units\n"
            "- Share of series meeting the 95% target\n"
            "- Preferred feasible policy by segment\n"
            "- Sensitivity to lead time"
        )

        st.warning(
            "The development sample contains 750 series "
            "per demand segment. Unweighted sample-wide "
            "results are not representative of the full "
            "Favorita population. Report segment results "
            "and use population weights where appropriate."
        )



# ==================================================
# TAB 4: FAMILY AND SEGMENT COMPARISON
# ==================================================

with tab4:
    st.header("Inventory Performance by Family and Segment")

    st.caption(
        "Held-out test results. Each store-item series is "
        "calibrated separately. Family-specific shelf life "
        "is applied during simulation."
    )

    max_series = len(selected_subset)

    
    max_series = len(selected_subset)

    st.subheader("Benchmark Evaluation")

    evaluation_scope = st.radio(
        "Evaluation scope",
        [
            "Quick test (20 series)",
            "Custom sample",
            "All selected benchmark series",
        ],
        horizontal=True,
        key="rq3_evaluation_scope",
    )

    if evaluation_scope == "Quick test (20 series)":
        batch_size = min(20, max_series)

    elif evaluation_scope == "Custom sample":
        batch_size = st.number_input(
            "Number of series to evaluate",
            min_value=1,
            max_value=max_series,
            value=min(100, max_series),
            step=1,
            key="rq3_custom_batch_size",
        )

    else:
        batch_size = max_series

    st.caption(
        f"Benchmark: {len(sample):,} selected series. "
        f"Matching sidebar filters: {max_series:,}. "
        f"Series to evaluate: {int(batch_size):,}."
    )


    st.caption(
        "Start with 20 series for a quick check. "
        "A larger sample gives broader coverage but "
        "requires more computation."
    )

    
    current_settings = (
        lead_time,
        shelf_life_adjustment,
        segment,
        family_filter,
        store,
        item,
        int(batch_size),
    )

    if st.button(
        "Run family and segment comparison",
        type="primary",
    ):
        
        if evaluation_scope == "All selected benchmark series":

            # Use every selected benchmark series
            # matching the sidebar filters.
            selected_sample = selected_subset.copy()

        else:

            segments = [
                "smooth",
                "erratic",
                "intermittent",
                "lumpy",
            ]

            groups = {
                seg: (
                    selected_subset.loc[
                        selected_subset["segment"].eq(seg)
                    ]
                    .sample(frac=1, random_state=42)
                    .reset_index(drop=True)
                )
                for seg in segments
                if selected_subset["segment"].eq(seg).any()
            }

            selected_parts = []
            remaining = int(batch_size)

            while remaining > 0:
                active = [
                    seg for seg in segments
                    if seg in groups and not groups[seg].empty
                ]

                if not active:
                    break

                for seg in active:
                    if remaining == 0:
                        break

                    selected_parts.append(
                        groups[seg].iloc[[0]]
                    )

                    groups[seg] = groups[seg].iloc[1:]
                    remaining -= 1

            selected_sample = pd.concat(
                selected_parts,
                ignore_index=True,
            )

        selected_rows = selected_sample.to_dict("records")


        with st.spinner("Running inventory simulations..."):
            batch_results, batch_failures = evaluate_sample_batch(
                selected_rows,
                lead_time,
                shelf_life_adjustment,
            )

        
        st.session_state["rq3_batch_results"] = batch_results
        st.session_state["rq3_batch_failures"] = batch_failures
        st.session_state["rq3_batch_settings"] = current_settings
        st.session_state["rq3_selected_sample"] = selected_sample

        # Refresh Tab 1 after Tab 4 finishes saving results.
        st.rerun()


    # These statements are OUTSIDE the button block
    # but still INSIDE with tab4
    batch_results = st.session_state.get(
        "rq3_batch_results",
        pd.DataFrame(),
    )

    batch_settings = st.session_state.get(
        "rq3_batch_settings"
    )


    if batch_settings != current_settings:
        st.info(
            "Run the comparison with the current filters "
            "and simulation settings."
        )

    elif batch_results.empty:
        st.info("Run the batch comparison to view results.")

    else:
        failures = st.session_state.get(
            "rq3_batch_failures", pd.DataFrame()
        )

        if not failures.empty:
            st.warning(
                f"{len(failures)} series could not be evaluated."
            )
            with st.expander("View failed series"):
                st.dataframe(failures, hide_index=True)

        st.success(
            f"Evaluated {batch_results[['store_nbr', 'item_nbr']].drop_duplicates().shape[0]} "
            "store-item series."
        )

        display_model = st.selectbox(
            "Forecast model",
            list(MODELS),
            key="batch_model",
        )

        filtered = batch_results.loc[
            batch_results["model"].eq(display_model)
        ]

        by_family = aggregate_inventory_results(
            filtered, ["family"]
        )

        by_segment = aggregate_inventory_results(
            filtered, ["segment"]
        )

        by_both = aggregate_inventory_results(
            filtered, ["family", "segment"]
        )

        st.subheader("By Product Family")

        st.dataframe(
            by_family.sort_values("family"),
            hide_index=True,
            use_container_width=True,
        )

        st.subheader("By Demand Segment")

        st.dataframe(
            by_segment.sort_values("segment"),
            hide_index=True,
            use_container_width=True,
        )

        st.subheader("By Family and Demand Segment")

        st.dataframe(
            by_both.sort_values(["family", "segment"]),
            hide_index=True,
            use_container_width=True,
        )

        metric_options = {
            "Spoiled units": "spoiled_units",
            "Average inventory": "average_stock",
            "Unit fill rate": "fill_rate",
            "Lost units": "lost_units",
        }

        metric_label = st.selectbox(
            "Metric to visualize",
            list(metric_options),
            key="family_segment_metric",
        )

        metric = metric_options[metric_label]

        chart = (
            alt.Chart(by_both)
            .mark_bar()
            .encode(
                x=alt.X(
                    "family:N",
                    title="Product family",
                    sort="-y",
                ),
                y=alt.Y(
                    f"{metric}:Q",
                    title=metric_label,
                    axis=(
                        alt.Axis(format=".0%")
                        if metric == "fill_rate"
                        else alt.Axis()
                    ),
                ),
                color=alt.Color(
                    "segment:N",
                    title="Demand segment",
                ),
                xOffset="segment:N",
                tooltip=[
                    "family:N",
                    "segment:N",
                    "series_count:Q",
                    alt.Tooltip(
                        f"{metric}:Q",
                        format=(
                            ".1%" if metric == "fill_rate"
                            else ".2f"
                        ),
                    ),
                ],
            )
            .properties(height=400)
        )

        st.altair_chart(
            chart,
            use_container_width=True,
        )

        st.download_button(
            "Download series-level results (CSV)",
            data=batch_results.to_csv(index=False),
            file_name="rq3_family_segment_results.csv",
            mime="text/csv",
        )

# ==================================================
# TAB 5: RESEARCH NOTES
# ==================================================

with tab5:

    st.header("Research Design and Limitations")


    # --------------------------------------------------
    # 1. RESEARCH OBJECTIVE
    # --------------------------------------------------

    st.subheader("1. Research Objective")

    st.markdown(
        """
        **Research Question 3 (RQ3)**

        Which forecasting approach achieves higher service levels with less inventory?

        The main objective is to identify policies that:

        - Achieve a **95% unit fill rate**
        - Minimize average inventory
        - Reduce lost sales
        - Limit spoilage for perishable products
        - Remain effective under different supplier
          lead-time assumptions

        The analysis compares three forecasting
        methods using the same inventory simulation
        framework.
        """
    )

    # --------------------------------------------------
    # 2. FORECASTING MODELS
    # --------------------------------------------------

    st.subheader("2. Forecasting Methods")

    forecast_methods = pd.DataFrame({
        "Model": [
            "Moving Average (4-week)",
            "Seasonal Naive (52-week)",
            "Croston (alpha=0.1)",
        ],
        "Description": [
            "Average of the last four eligible "
            "observations",
            "Uses the observation 52 eligible "
            "positions earlier",
            "Intermittent-demand forecasting "
            "using Croston smoothing",
        ],
        "Main application": [
            "Relatively stable demand",
            "Demand with annual seasonality",
            "Intermittent and sparse demand",
        ],
    })

    st.dataframe(
        forecast_methods,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "All three models are evaluated using the same "
        "inventory simulation rules. The current seasonal "
        "implementation uses eligible-observation positions, "
        "which may differ from calendar-week alignment."
    )

    # --------------------------------------------------
    # 3. INVENTORY SIMULATION RULES
    # --------------------------------------------------

    st.subheader("3. Inventory Simulation Rules")

    simulation_rules = pd.DataFrame({
        "Component": [
            "Simulation frequency",
            "Ordering policy",
            "Order timing",
            "Delivery timing",
            "Lead time",
            "Demand input",
            "Inventory allocation",
            "Spoilage",
            "Unmet demand",
            "Safety stock",
        ],
        "Implementation": [
            "Weekly",
            "Forecast-based order-up-to",
            "End of each week",
            "Beginning of week t + L",
            "1, 2, 3, or 4 weeks",
            "Historical sales as demand proxy",
            "First-in, first-out (FIFO)",
            "Family-specific shelf life",
            "Lost sales, not backorders",
            "Recent demand variability "
            "multiplied by a safety factor",
        ],
    })

    st.dataframe(
        simulation_rules,
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        "An order placed at the end of week t "
        "arrives at the beginning of week t + L. "
        "For example, L = 1 means delivery at "
        "the beginning of the following week."
    )

    # --------------------------------------------------
    # 4. PRODUCT FAMILY AND SPOILAGE
    # --------------------------------------------------

    st.subheader("4. Product Family and Shelf Life")

    shelf_life_table = pd.DataFrame({
        "Product family": [
            "BREAD/BAKERY",
            "DELI",
            "PREPARED FOODS",
            "SEAFOOD",
            "MEATS",
            "POULTRY",
            "DAIRY",
            "EGGS",
            "Other families",
        ],
        "Shelf life (weeks)": [
            "1", "1", "1", "1",
            "1", "1", "2", "3",
            "No modeled expiration",
        ],
    })

    st.dataframe(
        shelf_life_table,
        hide_index=True,
        use_container_width=True,
    )

    st.markdown(
        """
        **FIFO spoilage logic**

        - Inventory is tracked by arrival batch.
        - Older inventory is sold before newer inventory.
        - Products remain usable during their final
          shelf-life week.
        - Unsold products expire at the end of that week.
        - Spoiled inventory is removed from available stock.
        - Nonperishable families have no modeled expiration.

        **Sensitivity analysis**

        The dashboard allows shelf life to change by
        -1, 0, or +1 week. Shelf life cannot fall below
        one week for modeled perishable families.
        """
    )

    st.warning(
        "Shelf-life values are modeling assumptions, "
        "not observed product expiration dates. "
        "Results should be interpreted as scenario-based "
        "estimates of spoilage."
    )

    # --------------------------------------------------
    # 5. DEMAND SEGMENTATION
    # --------------------------------------------------

    st.subheader("5. Demand Segmentation")

    segment_table = pd.DataFrame({
        "Segment": [
            "Smooth",
            "Erratic",
            "Intermittent",
            "Lumpy",
        ],
        "Demand frequency": [
            "Frequent",
            "Frequent",
            "Infrequent",
            "Infrequent",
        ],
        "Demand variability": [
            "Relatively low",
            "High",
            "Relatively low",
            "High",
        ],
        "Population share": [
            "86.1%",
            "8.4%",
            "3.2%",
            "2.3%",
        ],
    })

    st.dataframe(
        segment_table,
        hide_index=True,
        use_container_width=True,
    )

    st.markdown(
    """
    The project classifies store–item demand into
    four segments based on demand frequency and
    variability.

    The benchmark contains **3,000 selected
    store–item series**, with **750 series from
    each demand segment**.

    This balanced sampling design provides
    sufficient representation of less common
    demand patterns for comparative analysis.

    However, the benchmark's equal segment
    proportions differ from the distribution
    of demand segments in the full dataset.
    """
    )

    st.warning(
        "Unweighted results from the balanced sample "
        "must not be interpreted as population-wide "
        "inventory performance. Segment-level comparisons "
        "and appropriate population weighting are needed."
    )

    # --------------------------------------------------
    # 6. CALIBRATION AND TEST DESIGN
    # --------------------------------------------------

    st.subheader("6. Calibration and Test Design")

    evaluation_table = pd.DataFrame({
        "Stage": [
            "Historical training/validation",
            "Calibration",
            "Held-out test",
        ],
        "Purpose": [
            "Provide eligible historical demand",
            "Select safety-stock multiplier",
            "Evaluate frozen inventory policy",
        ],
        "Parameter handling": [
            "No test-period information",
            "Tune to 95% fill-rate target",
            "Reuse calibrated safety multiplier",
        ],
    })

    st.dataframe(
        evaluation_table,
        hide_index=True,
        use_container_width=True,
    )

    st.markdown(
    """
    **Calibration**

    Each forecasting method is evaluated using
    candidate safety-stock multipliers.

    The calibration procedure:

    1. Simulates inventory operations over the
       calibration period.
    2. Calculates unit fill rate and average
       inventory.
    3. Identifies candidates meeting the
       95% unit fill-rate target.
    4. Selects the feasible candidate with
       the lowest average inventory.
    5. If no candidate meets the target,
       retains the highest-fill-rate candidate
       for evaluation without classifying
       it as feasible.

    **Held-out testing**

    The selected safety-stock multiplier for
    each forecasting method is fixed before
    the held-out test evaluation.

    All methods are evaluated on the same
    store–item series and test period.

    Test-period observations are not used
    to select or modify calibration parameters.
    """
)

    # --------------------------------------------------
    # 7. INITIAL INVENTORY
    # --------------------------------------------------

    st.subheader("7. Initial Inventory Assumptions")

    st.markdown(
    """
    Actual warehouse inventory quantities
    are unavailable; therefore, starting
    inventory is estimated from historical
    demand information.

    **Calibration initial inventory**

    Initial stock is estimated using eligible
    demand history, the forecasting method,
    supplier lead time, and the candidate
    safety-stock multiplier.

    **Held-out test initial inventory**

    Initial stock is calculated using a
    common historical-demand-based rule.

    For each store–item series and lead-time
    scenario, all three forecasting methods
    begin the test period with the same
    inventory quantity.

    This supports a fair comparison of
    replenishment policies by reducing
    differences caused by initial stock.

    The initial delivery pipeline is assumed
    to be empty.
    """
)

    st.caption(
        "The current initialization rule assumes "
        "starting inventory is fresh. This can affect "
        "early-period spoilage and service levels."
    )

    # --------------------------------------------------
    # 8. PERFORMANCE METRICS
    # --------------------------------------------------

    st.subheader("8. Inventory Performance Metrics")

    metrics_table = pd.DataFrame({
        "Metric": [
            "fill_rate",
            "average_stock",
            "lost_units",
            "spoiled_units",
        ],
        "Definition": [
            "Fulfilled demand / total demand",
            "Mean weekly midpoint inventory",
            "Total simulated unmet demand",
            "Total expired unsold inventory",
        ],
        "Preferred direction": [
            "Higher, target >= 95%",
            "Lower, subject to fill-rate target",
            "Lower",
            "Lower",
        ],
    })

    st.dataframe(
        metrics_table,
        hide_index=True,
        use_container_width=True,
    )

    st.markdown(
        """
        **Metric interpretation**

        **Fill rate** measures the share of simulated
        demand fulfilled from available inventory.

        **Average stock** is calculated using the
        midpoint between inventory available after
        deliveries and ending inventory after sales
        and spoilage.

        **Lost units** measure simulated unmet demand
        under a lost-sales policy.

        **Spoiled units** measure inventory that expires
        before being sold.

        For comparisons across multiple series:

        - Fill rate is pooled using total fulfilled
          units divided by total demand.
        - Average stock is averaged across scored
          series-weeks.
        - Lost units are summed.
        - Spoiled units are summed.
        """
    )

    # --------------------------------------------------
    # 9. EXCLUDED WEEKS
    # --------------------------------------------------

    st.subheader("9. Excluded Weeks")

    st.markdown(
        """
        Some weekly observations are flagged as
        `exclude_week` because they may represent
        supply gaps or unusually long zero-sales periods.

        **Excluded weeks remain in the physical
        simulation timeline.**

        Therefore:

        - Inventory can still be received.
        - Recorded sales can still consume inventory.
        - Inventory can still expire.
        - Replenishment decisions still occur.
        - The observation is not added to eligible
          forecasting history.
        - The week is excluded from scored metrics.

        Ordinary zero-sales weeks that are not flagged
        remain in both forecast history and scoring.
        """
    )

    # --------------------------------------------------
    # 10. FAMILY AND SEGMENT COMPARISON
    # --------------------------------------------------

    st.subheader("10. Family and Demand-Segment Analysis")

    st.markdown(
        """
        The **Family & Segment Comparison** tab
        evaluates multiple sampled store-item series
        using the held-out test period.

        Results can be grouped by:

        - Product family
        - Demand segment
        - Product family and demand segment
        - Forecasting model

        The analysis compares:

        - Unit fill rate
        - Average inventory
        - Lost units
        - Spoiled units
        - Share of series meeting the 95% target

        Family-specific spoilage rules are passed
        into the simulator for each evaluated series.

        The benchmark contains 3,000 selected store–item series.

        Results are interpreted according to the
        number of series actually evaluated.
        Comparisons based on smaller subsets are
        considered preliminary.
        """
    )

    # --------------------------------------------------
    # 11. RESEARCH LIMITATIONS
    # --------------------------------------------------

    st.subheader("11. Research Limitations")

    limitations = pd.DataFrame({
        "Limitation": [
            "Demand measurement",
            "Shelf-life assumptions",
            "Supplier lead times",
            "Initial inventory",
            "Seasonal alignment",
            "Calibration design",
            "Sample representation",
            "Inventory costs",
            "Disruptions",
        ],
        "Implication": [
            "Sales may underestimate true demand "
            "during historical stockouts",
            "Spoilage is simulated rather than observed",
            "Lead times are assumed scenarios",
            "Starting stock is estimated, not observed",
            "Eligible-observation lag may not match "
            "calendar-year seasonality",
            "Per-series calibration may overfit "
            "short calibration periods",
            "Balanced segment sampling requires "
            "careful aggregation",
            "Monetary holding, shortage, and spoilage "
            "costs are not explicitly optimized",
            "Supplier disruptions are not represented "
            "by the standard fixed lead-time scenarios",
        ],
    })

    st.dataframe(
        limitations,
        hide_index=True,
        use_container_width=True,
    )



    # --------------------------------------------------
    #  CONCLUSION
    # --------------------------------------------------

    st.subheader("12. Research Interpretation")

    st.markdown(
        """
        Forecast accuracy alone does not determine
        inventory performance.

        A forecasting model with lower prediction error
        may not achieve the best combination of service
        level, inventory efficiency, and spoilage.

        The RQ3 analysis therefore evaluates forecasting
        methods as inputs to replenishment policies,
        rather than judging them solely by forecasting
        accuracy.

        **Primary decision criterion**

        Identify policies meeting the 95% unit fill-rate
        target, then compare their average inventory.

        Lost sales and spoilage provide additional
        operational outcomes, especially when comparing
        perishable product families.
        """
    )
