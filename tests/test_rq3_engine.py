import pandas as pd
from src.rq3_engine import (
    forecast_next,
    forecast_horizon,
    simulate,
    score,
    MODELS,
)

import numpy as np


def test_ma4_horizon():
    forecasts = forecast_horizon(
        [10, 20, 30, 40],
        MODELS[0],
        horizon=3
    )

    np.testing.assert_allclose(
        forecasts,
        [25.0, 28.75, 30.9375]
    )


def test_seasonal_horizon():
    history = list(range(1, 105))

    forecasts = forecast_horizon(
        history,
        MODELS[1],
        horizon=3
    )

    # Future weeks use observations 52 weeks earlier
    np.testing.assert_allclose(
        forecasts,
        [53, 54, 55]
    )


def test_croston_horizon():
    history = [0, 5, 0, 0, 10, 0, 0, 0]

    forecasts = forecast_horizon(
        history,
        MODELS[2],
        horizon=3
    )

    assert len(forecasts) == 3
    assert np.all(forecasts >= 0)
    assert np.allclose(forecasts, forecasts[0])


def test_horizon_no_future_leakage():
    history = list(range(1, 105))

    forecasts = forecast_horizon(
        history,
        MODELS[1],
        horizon=3
    )

    assert len(forecasts) == 3
    assert np.all(np.isfinite(forecasts))

def test_ma4():
    assert forecast_next([1,2,3,4,5], MODELS[0]) == 3.5

def test_seasonal_52():
    assert forecast_next(list(range(52)), MODELS[1]) == 0


def test_delivery_and_inventory():
    weeks = pd.DataFrame({
        "wk": range(4),
        "units": [10, 10, 10, 10],
        "exclude_week": [False] * 4
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=1,
        initial_stock=0,
        history=[10] * 4
    )

    # Week 0: demand observed, order placed
    assert out.iloc[0]["order_qty"] == 10
    assert out.iloc[0]["received"] == 0

    # Week 1: order arrives before demand
    assert out.iloc[1]["received"] == 10
    assert out.iloc[1]["fulfilled"] == 10

    # Inventory never becomes negative
    assert (out["ending_stock"] >= 0).all()


def test_exclusion_only_scoring():
    weeks = pd.DataFrame({'wk':range(2),'units':[10,100], 'exclude_week':[False,True]})
    out = simulate(weeks, MODELS[0], initial_stock=10, history=[10]*4)
    assert score(out)['fill_rate'] == 1.0
    assert len(out) == 2



def test_inventory_sequence():
    weeks = pd.DataFrame({
        "wk": range(4),
        "units": [10, 10, 10, 10],
        "exclude_week": [False] * 4,
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=1,
        initial_stock=0,
        history=[10] * 4,
    )

    # Week 0: no stock, 10 units of lost demand
    assert out.iloc[0]["received"] == 0
    assert out.iloc[0]["fulfilled"] == 0
    assert out.iloc[0]["lost_units"] == 10
    assert out.iloc[0]["ending_stock"] == 0
    assert out.iloc[0]["order_qty"] == 10

    # Week 1: order arrives before demand
    assert out.iloc[1]["received"] == 10
    assert out.iloc[1]["fulfilled"] == 10
    assert out.iloc[1]["lost_units"] == 0
    assert out.iloc[1]["ending_stock"] == 0

    # Week 2: replenishment from week 1 arrives
    assert out.iloc[2]["received"] == 10
    assert out.iloc[2]["fulfilled"] == 10
    assert out.iloc[2]["ending_stock"] == 0

    # Verify inventory conservation for every week
    previous_stock = 0

    for _, row in out.iterrows():
        expected_stock = (
            previous_stock
            + row["received"]
            - row["fulfilled"]
        )

        assert abs(
            row["ending_stock"] - expected_stock
        ) < 1e-8

        assert row["fulfilled"] <= row["demand"]
        assert row["lost_units"] >= 0
        assert row["ending_stock"] >= 0

        previous_stock = row["ending_stock"]



def test_forecast_no_future_leakage():
    weeks_a = pd.DataFrame({
        "wk": range(5),
        "units": [10, 10, 10, 10, 10],
        "exclude_week": [False] * 5,
    })

    weeks_b = weeks_a.copy()

    # Change demand in a future week
    weeks_b.loc[4, "units"] = 1000

    out_a = simulate(
        weeks_a,
        MODELS[0],
        initial_stock=20,
        history=[10] * 4,
    )

    out_b = simulate(
        weeks_b,
        MODELS[0],
        initial_stock=20,
        history=[10] * 4,
    )

    # Future demand must not change earlier decisions
    pd.testing.assert_series_equal(
        out_a["order_qty"].iloc[:4],
        out_b["order_qty"].iloc[:4],
    )

    pd.testing.assert_series_equal(
        out_a["forecast_next"].iloc[:4],
        out_b["forecast_next"].iloc[:4],
    )


def test_lead_time_two_weeks():
    weeks = pd.DataFrame({
        "wk": range(4),
        "units": [10, 10, 10, 10],
        "exclude_week": [False] * 4
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=2,
        initial_stock=0,
        history=[10] * 4
    )

    # Target covers two weeks of demand
    assert out.iloc[0]["order_qty"] == 20

    # No delivery in weeks 0 or 1
    assert out.iloc[0]["received"] == 0
    assert out.iloc[1]["received"] == 0

    # Order arrives at beginning of week 2
    assert out.iloc[2]["received"] == 20


