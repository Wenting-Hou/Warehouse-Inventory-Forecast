"""Runs one store-item series through the inventory simulator for the test period (Feb to Aug 2017).

Same rules as scripts/06_rq3_final.py in the project repository:
- MA-4, seasonal naive and Croston forecast inside the simulator from the eligible-week history.
- ARIMA, ETS and LightGBM median read their cumulative 1 to 4 week forecasts; weekly values are the
  differences of the cumulative totals.
- Those six order up to forecast + z * sigma_e, where sigma_e is the RMSE of the method's own errors on
  the calibration weeks (L-week total; arrival week for perishables).
- LightGBM quantile orders up to its quantile of the L-week total (perishables: quantile of L weeks
  minus the median of L-1 weeks), with no extra cushion.
- Tuned settings come from chosen_settings.csv (picked on calibration weeks, frozen for test).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from rq3_engine import MODELS, common_initial_inventory, forecast_horizon, shelf_life_for_family, simulate

DATA = Path(__file__).parent
KEYS = ['store_nbr', 'item_nbr']
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)
Z_GRID = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6)
ERROR_WINDOW = 26
QUAKE = (pd.Timestamp('2016-04-11'), pd.Timestamp('2016-05-30'))
METHODS = {
    'lgbm_quantile': 'LightGBM quantile',
    'lgbm_median': 'LightGBM median',
    'arima': 'ARIMA',
    'ets': 'ETS',
    'ma4': 'MA-4',
    'croston': 'Croston',
    'snaive': 'Seasonal naive',
}
INTERNAL = {'ma4': MODELS[0], 'snaive': MODELS[1], 'croston': MODELS[2]}

SERIES = pd.read_csv(DATA / 'series.csv')
SALES = pd.read_parquet(DATA / 'weekly_sales.parquet')
FC = pd.read_parquet(DATA / 'forecasts.parquet')
SETTINGS = pd.read_csv(DATA / 'settings_by_target.csv')
_SALES = {k: g.sort_values('wk').reset_index(drop=True) for k, g in SALES.groupby(KEYS)}
_FC = {k: g.set_index('origin_wk').sort_index() for k, g in FC.groupby(KEYS)}


def series_info(store, item):
    r = SERIES[(SERIES.store_nbr == store) & (SERIES.item_nbr == item)].iloc[0]
    life = shelf_life_for_family(r.family)
    return dict(segment=r.segment, family=r.family, shelf_life=life, perishable=life is not None)


def tuned_setting(store, item, L, method, target=0.95):
    """Setting picked on calibration weeks for this segment, perishable flag, lead time, method and fill target."""
    info = series_info(store, item)
    row = SETTINGS[(SETTINGS.segment == info['segment']) & (SETTINGS.perishable == info['perishable'])
                   & (SETTINGS.lead_time == L) & (SETTINGS.method == method)
                   & np.isclose(SETTINGS.target, target)]
    return float(row.setting.iloc[0]), bool(row.feasible.iloc[0])


def _lookup(fc, wk, col):
    """Forecast made at origin wk, or the latest earlier origin (only after the last origin)."""
    sub = fc.loc[:wk, col].dropna()
    return float(sub.iloc[-1])


def _cum_col(method, h):
    return {'lgbm_median': f'lgbm_q50_h{h}', 'arima': f'arima_h{h}', 'ets': f'ets_h{h}'}[method]


def _weekly(fc, method, wk, L):
    cum = [0.0] + [max(0.0, _lookup(fc, wk, _cum_col(method, h))) for h in range(1, L + 1)]
    return np.maximum(np.diff(cum), 0.0)


def _quantile_target(fc, wk, L, q, perishable):
    upper = _lookup(fc, wk, f'lgbm_q{int(round(q * 100))}_h{L}')
    if not perishable or L == 1:
        return upper
    return max(0.0, upper - _lookup(fc, wk, f'lgbm_q50_h{L - 1}'))


def _hist_at(series):
    out, run = {}, []
    for w, u, ex in zip(series.wk, series.units, series.exclude_week):
        if not ex:
            run.append(float(u))
        out[w] = np.asarray(run)
    return out


def _sigma(series, fc_at, L, perishable, start, origins):
    units = series.set_index('wk')
    errs = []
    for o in sorted(origins, reverse=True):
        window = [o + pd.Timedelta(weeks=k) for k in range(1, L + 1)]
        if window[-1] >= start or any(w not in units.index for w in window):
            continue
        rows = units.loc[window]
        if rows.exclude_week.any() or any(QUAKE[0] <= w <= QUAKE[1] for w in window):
            continue
        f = fc_at(o)
        e = float(rows.units.iloc[-1]) - float(f[-1]) if perishable else float(rows.units.sum()) - float(np.sum(f))
        errs.append(e)
        if len(errs) == ERROR_WINDOW:
            break
    if len(errs) < 3:
        return None
    return float(np.sqrt(np.mean(np.square(errs))))


def run(store, item, L, method, setting=None, target=0.95):
    """Simulate the test period. Returns (weekly DataFrame, summary dict)."""
    series = _SALES[(store, item)]
    info = series_info(store, item)
    fc = _FC[(store, item)]
    test = series.loc[series.split.eq('test'), ['wk', 'units', 'exclude_week']]
    before = series.loc[series.split.ne('test')]
    hist = before.loc[~before.exclude_week, 'units'].to_numpy(float)
    start = test.wk.min()
    init, pipe = common_initial_inventory(history=hist, lead_time=L, family=info['family'])
    tuned, feasible = tuned_setting(store, item, L, method, target)
    setting = tuned if setting is None else float(setting)
    kw = dict(lead_time=L, initial_stock=init, initial_pipeline=pipe or None, history=hist, family=info['family'])
    sigma = None
    if method == 'lgbm_quantile':
        out = simulate(test, METHODS[method], forecast_fn=lambda wk: _weekly(fc, 'lgbm_median', wk, L),
                       target_fn=lambda wk: _quantile_target(fc, wk, L, setting, info['perishable']), **kw)
    else:
        if method in INTERNAL:
            hist_at = _hist_at(series)
            fc_at = lambda o: forecast_horizon(hist_at[o], INTERNAL[method], L)  # noqa: E731
        else:
            fc_at = lambda o: _weekly(fc, method, o, L)  # noqa: E731
            kw['forecast_fn'] = lambda wk: _weekly(fc, method, wk, L)
        origins = [o for o in fc.index if fc.loc[o, f'lgbm_q50_h{L}'] == fc.loc[o, f'lgbm_q50_h{L}'] and o < start]
        sigma = _sigma(series, fc_at, L, info['perishable'], start, origins)
        if sigma is None:
            recent = hist[-13:]
            sigma = float(recent.std(ddof=1)) if len(recent) > 1 else 0.0
            sigma *= 1 if info['perishable'] else np.sqrt(L)
        out = simulate(test, INTERNAL.get(method, METHODS[method]), safety_weeks=setting, safety_sigma=sigma, **kw)
    v = out.loc[~out.exclude_week.astype(bool)]
    demand = v.demand.sum()
    summary = dict(
        method=METHODS[method], setting=setting, tuned_setting=tuned, tuned_feasible=feasible,
        fill_rate=v.fulfilled.sum() / demand if demand > 0 else np.nan,
        avg_stock=v.average_week_stock.mean(),
        weeks_of_cover=(v.average_week_stock.mean() / (demand / len(v))) if demand > 0 else np.nan,
        demand=demand, lost=v.lost_units.sum(), spoiled=v.spoiled_units.sum(), ordered=v.order_qty.sum(),
        sigma_e=sigma, scored_weeks=len(v), **info,
    )
    return out, summary
