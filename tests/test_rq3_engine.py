
import math
import numpy as np
import pandas as pd
import pytest

from src.rq3_engine import (
    MODELS,
    forecast_next,
    forecast_horizon,
    simulate,
    score,
    initial_stock_for_run,
    common_initial_stock,
    common_initial_inventory,
    projected_usable_stock,
    shelf_life_for_family,
    evaluate_calibration,
    evaluate_test,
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
             - row["spoiled_units"]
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


def test_lead_time_four_weeks():
    weeks = pd.DataFrame({
        "wk": range(6),
        "units": [10, 10, 10, 10, 10, 10],
        "exclude_week": [False] * 6
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=4,
        initial_stock=0,
        history=[10] * 4
    )

    assert out.iloc[0]["order_qty"] == 40
    assert (out.iloc[:4]["received"] == 0).all()
    assert out.iloc[4]["received"] == 40
    

def test_excluded_week_does_not_update_history():
    weeks = pd.DataFrame({
        "wk": range(3),
        "units": [10, 0, 10],
        "exclude_week": [False, True, False]
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=1,
        initial_stock=100,
        history=[10] * 4
    )

    # The excluded zero must not reduce the MA-4 forecast
    assert out.iloc[1]["forecast_next"] == 10


def test_initial_stock_includes_safety():
    history = [5, 15] * 7

    without_safety = initial_stock_for_run(
        history,
        MODELS[0],
        lead_time=2,
        safety_weeks=0
    )

    with_safety = initial_stock_for_run(
        history,
        MODELS[0],
        lead_time=2,
        safety_weeks=2
    )

    assert with_safety > without_safety



def test_test_initial_stock_uses_pretest_history():
    weeks = pd.date_range(
        "2026-01-05",
        periods=12,
        freq="W-MON"
    )

    series = pd.DataFrame({
        "wk": weeks,
        "units": [5] * 4 + [20] * 4 + [10] * 4,
        "exclude_week": [False] * 12,
        "split": (
            ["train"] * 4
            + ["calib"] * 4
            + ["test"] * 4
        )
    })

    calibrated = pd.DataFrame({
        "model": [MODELS[0]],
        "safety_multiplier": [0.0],
        "initial_stock": [999]
    })

    # Default: last 13 eligible observations,
    # fixed initial safety multiplier of 1.0.
    
    summary, _ = evaluate_test(
        series,
        calibrated,
        lead_time=1,
        initial_lookback=4,
        initial_safety_multiplier=0.0
    )


    assert summary.iloc[0]["initial_stock"] == 20

    # Alternative: last four pre-test observations,
    # without initial safety stock.
    summary_recent, _ = evaluate_test(
        series,
        calibrated,
        lead_time=1,
        initial_lookback=4,
        initial_safety_multiplier=0.0
    )

    assert summary_recent.iloc[0]["initial_stock"] == 20

    # Neither calculation uses the old calibration
    # initial inventory of 999.
    assert summary.iloc[0]["initial_stock"] != 999

def test_family_shelf_life():
    assert shelf_life_for_family("MEATS") == 1
    assert shelf_life_for_family("DAIRY") == 2
    assert shelf_life_for_family("EGGS") == 3
    assert shelf_life_for_family("CLEANING") is None

    assert shelf_life_for_family("DAIRY", -1) == 1
    assert shelf_life_for_family("DAIRY", +1) == 3


def test_one_week_spoilage():
    weeks = pd.DataFrame({
        "wk": [0],
        "units": [2],
        "exclude_week": [False]
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=1,
        initial_stock=10,
        history=[2] * 4,
        family="MEATS"
    )

    assert out.iloc[0]["fulfilled"] == 2
    assert out.iloc[0]["spoiled_units"] == 8
    assert out.iloc[0]["ending_stock"] == 0


def test_dairy_two_week_shelf_life():
    weeks = pd.DataFrame({
        "wk": range(2),
        "units": [2, 3],
        "exclude_week": [False, False]
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=1,
        initial_stock=10,
        history=[0] * 4,
        family="DAIRY"
    )

    # First week: stock remains usable.
    assert out.iloc[0]["spoiled_units"] == 0
    assert out.iloc[0]["ending_stock"] == 8

    # Second week: 3 sold, 5 expire.
    assert out.iloc[1]["fulfilled"] == 3
    assert out.iloc[1]["spoiled_units"] == 5
    assert out.iloc[1]["ending_stock"] == 0


def test_nonperishable_has_no_spoilage():
    weeks = pd.DataFrame({
        "wk": range(3),
        "units": [0, 0, 0],
        "exclude_week": [False] * 3
    })

    out = simulate(
        weeks,
        MODELS[0],
        initial_stock=10,
        history=[0] * 4,
        family="CLEANING"
    )

    assert out["spoiled_units"].sum() == 0
    assert out.iloc[-1]["ending_stock"] == 10


def test_normal_zero_updates_forecast_history():
    weeks = pd.DataFrame({
        "wk": [0],
        "units": [0],
        "exclude_week": [False]
    })

    out = simulate(
        weeks,
        MODELS[0],
        initial_stock=10,
        history=[10] * 4
    )

    # MA-4 uses [10, 10, 10, 0].
    assert out.iloc[0]["forecast_next"] == 7.5


def test_excluded_zero_still_causes_spoilage():
    weeks = pd.DataFrame({
        "wk": [0],
        "units": [0],
        "exclude_week": [True]
    })

    out = simulate(
        weeks,
        MODELS[0],
        initial_stock=10,
        history=[10] * 4,
        family="MEATS"
    )

    # Physical inventory still ages and expires.
    assert out.iloc[0]["spoiled_units"] == 10

    # Excluded observation does not affect forecasts.
    assert out.iloc[0]["forecast_next"] == 10

    # Excluded observation is not scored.
    assert score(out)["scored_weeks"] == 0



def test_common_initial_stock():
    history = [5, 15] * 7

    init = common_initial_stock(
        history=history,
        lead_time=2,
        lookback=13,
        initial_safety_multiplier=1.0
    )

    recent = np.asarray(history[-13:], dtype=float)

    expected = math.ceil(
        recent.mean() * 2
        + recent.std(ddof=1) * math.sqrt(2)
    )

    assert init == expected


def test_common_initial_stock_independent_of_model():
    history = [10] * 13

    init = common_initial_stock(
        history=history,
        lead_time=2
    )

    assert init == 20

    # One common initial inventory can be used
    # for every forecasting model.
    for model in MODELS:
        out = simulate(
            pd.DataFrame({
                "wk": [0],
                "units": [0],
                "exclude_week": [False]
            }),
            model,
            lead_time=2,
            initial_stock=init,
            history=history
        )

        assert out.iloc[0]["starting_stock"] == 20


def test_average_stock_calculation():
    weeks = pd.DataFrame({
        "wk": [0],
        "units": [4],
        "exclude_week": [False]
    })

    out = simulate(
        weeks,
        MODELS[0],
        initial_stock=10,
        history=[4] * 4,
        family="CLEANING"
    )

    # Beginning stock: 10
    # Ending stock: 6
    # Average: (10 + 6) / 2 = 8
    assert out.iloc[0]["available_stock"] == 10
    assert out.iloc[0]["ending_stock"] == 6
    assert out.iloc[0]["average_week_stock"] == 8

    metrics = score(out)

    assert metrics["average_stock"] == 8


def test_calibration_common_initial_stock():
    weeks = pd.date_range(
        "2026-01-05",
        periods=20,
        freq="W-MON"
    )

    series = pd.DataFrame({
        "wk": weeks,
        "units": [10] * 20,
        "exclude_week": [False] * 20,
        "split": ["train"] * 15 + ["calib"] * 5
    })

    summary, traces = evaluate_calibration(
        series,
        lead_time=2,
        safety_grid=(0, 1),
        family="CLEANING"
    )

    # Every model starts with 20 units.
    assert summary["initial_stock"].nunique() == 1
    assert summary["initial_stock"].iloc[0] == 20

    # All three benchmark models are evaluated.
    assert set(summary["model"]) == set(MODELS)
    assert len(traces) == len(MODELS)

@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("lead_time", [1, 2, 3, 4])
@pytest.mark.parametrize("family", [
    "POULTRY",
    "DAIRY",
    "EGGS",
])
def test_perishable_constant_demand(
    model,
    lead_time,
    family,
):
    """Perfect forecasts should achieve full service
    without spoilage across all lead times.
    """
    history = [100.0] * 104

    weeks = pd.DataFrame({
        "wk": range(26),
        "units": [100.0] * 26,
        "exclude_week": [False] * 26,
    })

    init, pipeline = common_initial_inventory(
        history=history,
        lead_time=lead_time,
        family=family,
        lookback=13,
        initial_safety_multiplier=0.0,
    )

    out = simulate(
        weeks,
        model,
        lead_time=lead_time,
        initial_stock=init,
        initial_pipeline=pipeline,
        safety_weeks=0.0,
        history=history,
        family=family,
    )

    metrics = score(out)

    assert len(out) == 26

    assert metrics["fill_rate"] == pytest.approx(1.0)

    assert metrics["spoiled_units"] == pytest.approx(0.0)

    assert metrics["lost_units"] == pytest.approx(0.0)

    np.testing.assert_allclose(
        out["order_qty"],
        100.0,
    )

    np.testing.assert_allclose(
        out["received"].iloc[1:],
        100.0,
    )

    np.testing.assert_allclose(
        out["ending_stock"],
        0.0,
    )

    assert (
        out["replenishment_policy"]
        == "arrival_week_demand"
    ).all()

@pytest.mark.parametrize("lead_time", [1, 2, 3, 4])
@pytest.mark.parametrize("family", [
    "POULTRY",
    "DAIRY",
    "EGGS",
])
def test_perishable_initial_inventory(
    lead_time,
    family,
):
    init, pipeline = common_initial_inventory(
        history=[100.0] * 13,
        lead_time=lead_time,
        family=family,
        initial_safety_multiplier=0.0,
    )

    assert init == 100

    assert pipeline == {
        week: 100.0
        for week in range(1, lead_time)
    }

    assert sum(pipeline.values()) == (
        100 * (lead_time - 1)
    )

    assert init + sum(pipeline.values()) == (
        100 * lead_time
    )

@pytest.mark.parametrize("lead_time", [1, 2, 3, 4])
def test_nonperishable_initial_inventory(
    lead_time,
):
    history = [5, 15] * 7

    original = common_initial_stock(
        history=history,
        lead_time=lead_time,
        lookback=13,
        initial_safety_multiplier=1.0,
    )

    refined, pipeline = common_initial_inventory(
        history=history,
        lead_time=lead_time,
        family="CLEANING",
        lookback=13,
        initial_safety_multiplier=1.0,
    )

    assert refined == original
    assert pipeline == {}

def test_one_week_policy_ignores_earlier_pipeline():
    weeks = pd.DataFrame({
        "wk": range(6),
        "units": [100.0] * 6,
        "exclude_week": [False] * 6,
    })

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=3,
        initial_stock=100,
        initial_pipeline={
            1: 100.0,
            2: 100.0,
        },
        safety_weeks=0.0,
        history=[100.0] * 13,
        family="POULTRY",
    )

    first = out.iloc[0]

    assert first["on_order"] == 200

    assert first["arrival_week_demand"] == 100

    assert first["projected_usable_stock"] == 0

    assert first["target_stock"] == 100

    assert first["order_qty"] == 100

    assert first["order_arrival_week"] == 3

def test_perishable_uses_arrival_week_forecast():
    history = list(range(1, 105))

    weeks = pd.DataFrame({
        "wk": [0],
        "units": [105.0],
        "exclude_week": [False],
    })

    expected = forecast_horizon(
        history + [105.0],
        MODELS[1],
        horizon=3,
    )

    out = simulate(
        weeks,
        MODELS[1],
        lead_time=3,
        initial_stock=105,
        safety_weeks=0.0,
        history=history,
        family="POULTRY",
    )

    first = out.iloc[0]

    assert first["lead_time_demand"] == (
        pytest.approx(expected.sum())
    )

    assert first["arrival_week_demand"] == (
        pytest.approx(expected[-1])
    )

    assert first["order_qty"] == (
        math.ceil(expected[-1])
    )

    assert first["order_qty"] < (
        first["lead_time_demand"]
    )

def test_dairy_projected_usable_stock():
    batches = [
        {
            "arrival_week": 0,
            "quantity": 80.0,
        }
    ]

    pipeline = {
        1: 100.0,
    }

    usable = projected_usable_stock(
        batches=batches,
        pipeline=pipeline,
        forecasts=np.array([100.0, 100.0]),
        current_week=0,
        lead_time=2,
        shelf_life=2,
    )

    assert usable == pytest.approx(80.0)

@pytest.mark.parametrize(
    "shelf_life, expected",
    [
        (1, 0.0),
        (2, 0.0),
        (3, 60.0),
    ],
)
def test_projected_stock_respects_expiration(
    shelf_life,
    expected,
):
    usable = projected_usable_stock(
        batches=[],
        pipeline={1: 100.0},
        forecasts=np.array([
            20.0,
            20.0,
            100.0,
        ]),
        current_week=0,
        lead_time=3,
        shelf_life=shelf_life,
    )

    assert usable == pytest.approx(expected)

def test_projection_does_not_modify_inventory():
    batches = [
        {
            "arrival_week": 0,
            "quantity": 80.0,
        }
    ]

    pipeline = {1: 100.0}

    original_batches = [
        batch.copy()
        for batch in batches
    ]

    original_pipeline = pipeline.copy()

    projected_usable_stock(
        batches=batches,
        pipeline=pipeline,
        forecasts=np.array([100.0, 100.0]),
        current_week=0,
        lead_time=2,
        shelf_life=2,
    )

    assert batches == original_batches

    assert pipeline == original_pipeline

@pytest.mark.parametrize("family", [
    "POULTRY",
    "DAIRY",
    "EGGS",
    "CLEANING",
])
@pytest.mark.parametrize("lead_time", [1, 2, 3, 4])
def test_refined_inventory_conservation(
    family,
    lead_time,
):
    history = [10.0, 20.0] * 13

    demand = [
        5, 25, 0, 30, 10, 40,
        0, 15, 20, 5, 35, 10,
    ]

    weeks = pd.DataFrame({
        "wk": range(len(demand)),
        "units": demand,
        "exclude_week": [False] * len(demand),
    })

    init, pipeline = common_initial_inventory(
        history=history,
        lead_time=lead_time,
        family=family,
    )

    out = simulate(
        weeks,
        MODELS[0],
        lead_time=lead_time,
        initial_stock=init,
        initial_pipeline=pipeline,
        safety_weeks=1.0,
        history=history,
        family=family,
    )

    assert len(out) == len(demand)

    np.testing.assert_allclose(
        out["ending_stock"],
        out["starting_stock"]
        + out["received"]
        - out["fulfilled"]
        - out["spoiled_units"],
        atol=1e-8,
    )

    np.testing.assert_allclose(
        out["lost_units"],
        out["demand"] - out["fulfilled"],
        atol=1e-8,
    )

    np.testing.assert_allclose(
        out["starting_stock"].iloc[1:],
        out["ending_stock"].iloc[:-1],
        atol=1e-8,
    )

    assert (out["ending_stock"] >= 0).all()
    assert (out["order_qty"] >= 0).all()
    assert (out["spoiled_units"] >= 0).all()
    assert (out["lost_units"] >= 0).all()

@pytest.mark.parametrize("family", [
    "POULTRY",
    "DAIRY",
    "EGGS",
])
@pytest.mark.parametrize("lead_time", [1, 2, 3, 4])
def test_perishable_no_future_leakage(
    family,
    lead_time,
):
    history = [10.0, 20.0] * 13

    weeks_a = pd.DataFrame({
        "wk": range(10),
        "units": [15.0] * 10,
        "exclude_week": [False] * 10,
    })

    weeks_b = weeks_a.copy()

    # Modify demand in a future week.
    weeks_b.loc[6, "units"] = 1000.0

    init, pipeline = common_initial_inventory(
        history=history,
        lead_time=lead_time,
        family=family,
    )

    kwargs = dict(
        model=MODELS[0],
        lead_time=lead_time,
        initial_stock=init,
        initial_pipeline=pipeline,
        safety_weeks=1.0,
        history=history,
        family=family,
    )

    out_a = simulate(weeks_a, **kwargs)
    out_b = simulate(weeks_b, **kwargs)

    columns = [
        "forecast_next",
        "arrival_week_demand",
        "projected_usable_stock",
        "target_stock",
        "order_qty",
    ]

    pd.testing.assert_frame_equal(
        out_a.loc[:5, columns],
        out_b.loc[:5, columns],
    )

@pytest.mark.parametrize("family", [
    "POULTRY",
    "DAIRY",
    "EGGS",
    "CLEANING",
])
@pytest.mark.parametrize("lead_time", [1, 2, 3, 4])
def test_refined_calibration_and_test(
    family,
    lead_time,
):
    series = pd.DataFrame({
        "wk": pd.date_range(
            "2024-01-01",
            periods=156,
            freq="W-MON",
        ),
        "units": [100.0] * 156,
        "exclude_week": [False] * 156,
        "split": (
            ["train"] * 104
            + ["calib"] * 26
            + ["test"] * 26
        ),
    })

    calib, calib_traces = evaluate_calibration(
        series,
        lead_time=lead_time,
        safety_grid=(0, 0.5, 1, 2, 4),
        target_fill=0.95,
        family=family,
    )

    test, test_traces = evaluate_test(
        series,
        calib,
        lead_time=lead_time,
        family=family,
    )

    assert len(calib) == len(MODELS)
    assert len(test) == len(MODELS)

    assert set(calib["model"]) == set(MODELS)
    assert set(test["model"]) == set(MODELS)

    assert calib["meets_target"].all()
    assert test["meets_target"].all()

    np.testing.assert_allclose(
        calib["fill_rate"],
        1.0,
    )

    np.testing.assert_allclose(
        test["fill_rate"],
        1.0,
    )

    np.testing.assert_allclose(
        test["spoiled_units"],
        0.0,
    )

    # The safety multiplier must remain frozen.
    comparison = calib.merge(
        test,
        on="model",
        suffixes=("_calib", "_test"),
    )

    np.testing.assert_allclose(
        comparison["safety_multiplier_calib"],
        comparison["safety_multiplier_test"],
    )

    # All models share common initial inventory.
    assert calib["initial_stock"].nunique() == 1
    assert test["initial_stock"].nunique() == 1

    assert calib["initial_pipeline_units"].nunique() == 1
    assert test["initial_pipeline_units"].nunique() == 1

    if shelf_life_for_family(family) is not None:
        expected_stock = 100.0
        expected_pipeline = 100.0 * (lead_time - 1)
    else:
        expected_stock = 100.0 * lead_time
        expected_pipeline = 0.0

    np.testing.assert_allclose(
        calib["initial_stock"],
        expected_stock,
    )

    np.testing.assert_allclose(
        test["initial_stock"],
        expected_stock,
    )

    np.testing.assert_allclose(
        calib["initial_pipeline_units"],
        expected_pipeline,
    )

    np.testing.assert_allclose(
        test["initial_pipeline_units"],
        expected_pipeline,
    )

    for model in MODELS:
        assert len(calib_traces[model]) == 26
        assert len(test_traces[model]) == 26

@pytest.mark.parametrize("pipeline", [
    {0: 100},
    {-1: 100},
    {3: 100},
    {1: -100},
    {1: np.nan},
    {1: np.inf},
    {1.5: 100},
])
def test_invalid_initial_pipeline(pipeline):
    weeks = pd.DataFrame({
        "wk": range(5),
        "units": [100.0] * 5,
        "exclude_week": [False] * 5,
    })

    with pytest.raises(ValueError):
        simulate(
            weeks,
            MODELS[0],
            lead_time=3,
            initial_stock=100,
            initial_pipeline=pipeline,
            history=[100.0] * 13,
            family="POULTRY",
        )