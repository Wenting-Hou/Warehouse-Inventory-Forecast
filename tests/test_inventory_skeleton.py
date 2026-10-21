import numpy as np
import pandas as pd
from src.src_inventory_skeleton import simulate_ma4


def weeks(units):
    return pd.DataFrame({'wk': range(len(units)), 'units': units,
                         'exclude_week': [False] * len(units)})


def test_no_negative_stock_and_lost_sales():
    out = simulate_ma4(weeks([10, 10, 10, 10]), lead_time=1, initial_stock=0, history=[10]*4)
    assert (out.ending_stock >= 0).all()
    assert (out.fulfilled <= out.demand).all()
    assert out.iloc[0].lost_units == 10


def test_delivery_at_t_plus_lead_time():
    out = simulate_ma4(weeks([10]*5), lead_time=1, initial_stock=0, history=[10]*4)
    assert out.iloc[0].order_qty == 10
    assert out.iloc[0].received == 0
    assert out.iloc[1].received == 10
    assert out.iloc[1].fulfilled == 10


def test_inventory_balance_each_week():
    out = simulate_ma4(weeks([3, 12, 2, 15, 0, 8]), lead_time=2,
                       initial_stock=5, history=[4]*4)
    np.testing.assert_allclose(out.ending_stock,
                               out.starting_stock + out.received - out.fulfilled - out.spoilage)
    np.testing.assert_allclose(out.lost_units, out.demand - out.fulfilled)
    np.testing.assert_allclose(out.starting_stock.iloc[1:], out.ending_stock.iloc[:-1])


def test_high_starting_stock_fulfills_all_demand():
    out = simulate_ma4(weeks([3, 12, 2, 15]), lead_time=3,
                       initial_stock=100, history=[4]*4)
    assert out.fulfilled.sum() == 32
    assert out.lost_units.sum() == 0
    assert (out.fulfilled == out.demand).all()


def test_lead_time_scenarios_arrival():
    for lead_time in (1, 2, 3):
        out = simulate_ma4(weeks([10] * 6), lead_time=lead_time,
                           initial_stock=0, history=[10] * 4)
        assert out.iloc[0].order_qty == 10 * lead_time
        assert (out.iloc[:lead_time].received == 0).all()
        assert out.iloc[lead_time].received == 10 * lead_time
