"""Tests for the optional simulate() hooks used by scripts/06_rq3_final.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rq3_engine import MODELS, common_initial_inventory, simulate  # noqa: E402


def weeks(n=10, units=100.0):
    return pd.DataFrame({'wk': pd.date_range('2017-02-13', periods=n, freq='W-MON'),
                         'units': [units] * n, 'exclude_week': False})


def run(family, L, **kw):
    init, pipe = common_initial_inventory(history=[100.0] * 13, lead_time=L, family=family,
                                          initial_safety_multiplier=0)
    return simulate(weeks(), MODELS[0], lead_time=L, initial_stock=init, initial_pipeline=pipe or None,
                    history=[100.0] * 13, family=family, **kw)


def test_defaults_unchanged():
    a = run('CLEANING', 2, safety_weeks=1.0)
    b = run('CLEANING', 2, safety_weeks=1.0, forecast_fn=None, target_fn=None, safety_sigma=None)
    pd.testing.assert_frame_equal(a, b)


def test_forecast_fn_perfect_forecast_every_family_and_lead():
    for fam in ('POULTRY', 'DAIRY', 'EGGS', 'CLEANING'):
        for L in (1, 2, 3, 4):
            out = run(fam, L, forecast_fn=lambda wk, L=L: np.full(L, 100.0))
            assert out.lost_units.sum() == 0
            assert out.spoiled_units.sum() == 0
            assert (out.order_qty == 100).all()


def test_safety_sigma_has_no_sqrt_lead_time():
    out = run('CLEANING', 4, safety_weeks=2.0, safety_sigma=5.0)
    assert np.allclose(out.safety_stock, 10.0)


def test_target_fn_sets_order_up_to_and_zero_safety():
    out = run('CLEANING', 1, safety_weeks=3.0, safety_sigma=50.0, target_fn=lambda wk: 130.0)
    assert (out.safety_stock == 0).all()
    assert (out.target_stock == 130).all()


def test_forecast_fn_length_checked():
    try:
        run('CLEANING', 3, forecast_fn=lambda wk: np.zeros(2))
    except ValueError:
        return
    raise AssertionError('wrong forecast length was accepted')
