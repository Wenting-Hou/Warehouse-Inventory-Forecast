"""Load the processed Favorita panel, optionally with the side tables joined.

Example:
    import sys; sys.path.append("src")
    from load_data import load_panel, training_rows
    df = load_panel()                      # panel + item, store, calendar, store-week columns
    train = training_rows(df, splits=["train"])
"""
import os

import pandas as pd

PROCESSED = os.path.join("data", "processed")


def load_panel(processed_dir=PROCESSED, join=True, columns=None):
    """Return the weekly item-store panel.

    join=True adds family/class/perishable, store city/state/type/cluster, the calendar
    columns (december_week, payday_days, oil_mean, national holidays) and the store-week
    columns (transactions, local_holiday_days). Same-week transactions and oil must be
    lagged before they are used as forecasting features.
    """
    panel = pd.read_parquet(os.path.join(processed_dir, "panel"), columns=columns)
    if not join:
        return panel
    items = pd.read_parquet(os.path.join(processed_dir, "items.parquet"))
    stores = pd.read_parquet(os.path.join(processed_dir, "stores.parquet"))
    cal = pd.read_parquet(os.path.join(processed_dir, "calendar_weekly.parquet")).drop(columns=["split", "earthquake_week"])
    sw = pd.read_parquet(os.path.join(processed_dir, "store_weekly.parquet"))
    df = (panel.merge(items, on="item_nbr", how="left")
               .merge(stores, on="store_nbr", how="left")
               .merge(cal, on="wk", how="left")
               .merge(sw, on=["store_nbr", "wk"], how="left"))
    assert len(df) == len(panel), "a join added rows"
    return df


def training_rows(df, splits=("train",)):
    """Rows usable as training targets or for scoring: the chosen splits, minus excluded weeks
    (supply gaps and weeks 8+ of a no-sales run)."""
    return df[df["split"].isin(list(splits)) & ~df["exclude_week"]]
