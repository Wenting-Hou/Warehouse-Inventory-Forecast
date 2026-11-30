"""RQ3 final experiment: benchmarks and LightGBM through the inventory simulator.

Run from the repository root:
    python scripts/06_rq3_final.py                  # full 3,000 sample, L = 1 to 4
    python scripts/06_rq3_final.py --n 40 --leads 1 # quick check

Agreed rules (Oct 27 and Nov 18 decisions):
- Seven policies: MA-4, seasonal naive, Croston, ARIMA, ETS and LightGBM median, each with
  a safety cushion z * sigma_e, where sigma_e is the RMSE of that method's own
  past forecast errors (L-week total for nonperishables, arrival week for
  perishables); and LightGBM quantile, where the forecast quantile itself is
  the order-up-to level (no extra cushion).
- One setting (z or quantile) per segment, perishable flag, lead time and
  method: the lowest one whose pooled unit fill rate in the calibration period
  reaches 95%. It is then frozen and applied to the test period.
- sigma_e for the calibration run uses errors from forecasts made before the
  calibration period; sigma_e for the test run uses calibration-period errors.
  No test data is used to choose anything.
- Earthquake weeks and excluded weeks never enter the error windows; excluded
  weeks are not scored (the simulator rule).
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rq3_engine import (  # noqa: E402
    MODELS, common_initial_inventory, forecast_horizon, shelf_life_for_family, simulate,
)

KEYS = ['store_nbr', 'item_nbr']
TARGET = 0.95
Z_GRID = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6)
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)
ERROR_WINDOW = 26
QUAKE = (pd.Timestamp('2016-04-11'), pd.Timestamp('2016-05-30'))
POP_SHARES = {'smooth': 0.861, 'erratic': 0.084, 'intermittent': 0.032, 'lumpy': 0.023}
METHOD_NAMES = {
    'ma4': MODELS[0], 'snaive': MODELS[1], 'croston': MODELS[2],
    'lgbm_median': 'LightGBM median', 'lgbm_quantile': 'LightGBM quantile',
    'arima': 'ARIMA', 'ets': 'ETS',
}
G = {}  # shared with worker processes (fork)


def lgbm_tables(fc):
    """Per series: sorted origin weeks and an array of predictions [origin, horizon, quantile]."""
    wide = fc.pivot_table(index=KEYS + ['origin_wk'], columns=['horizon', 'quantile'], values='prediction')
    wide = wide.reindex(columns=pd.MultiIndex.from_product([range(1, 5), QUANTILES]))
    out = {}
    for key, g in wide.groupby(level=[0, 1], sort=False):
        orig = g.index.get_level_values('origin_wk').values.astype('datetime64[ns]')
        out[key] = {'orig': orig, 'pred': g.to_numpy(np.float32).reshape(len(g), 4, len(QUANTILES))}
    return out


QIX = {q: i for i, q in enumerate(QUANTILES)}


def lookup(tab, wk, h, q):
    """Prediction at origin wk, or at the latest earlier origin with a value (only needed after the last origin)."""
    i = int(np.searchsorted(tab['orig'], np.datetime64(wk, 'ns'), side='right')) - 1
    while i >= 0:
        v = tab['pred'][i, h - 1, QIX[q]]
        if np.isfinite(v):
            return float(v)
        i -= 1
    raise KeyError((wk, h, q))


def lgbm_weekly(tab, wk, L):
    cum = [0.0] + [max(0.0, lookup(tab, wk, h, 0.5)) for h in range(1, L + 1)]
    return np.maximum(np.diff(cum), 0.0)


def lgbm_target(tab, wk, L, q, perishable):
    upper = lookup(tab, wk, L, q)
    if not perishable or L == 1:
        return upper
    # Arrival-week quantile approximated as Q_q(total over L) minus median(total over L-1).
    return max(0.0, upper - lookup(tab, wk, L - 1, 0.5))


def error_sigma(series, origins, forecast_at, L, perishable, start):
    """RMSE of the method's own errors at the given origins, using only windows that end before start."""
    units = series.set_index('wk')
    errs = []
    for o in sorted(origins, reverse=True):
        o = pd.Timestamp(o)
        window = [o + pd.Timedelta(weeks=k) for k in range(1, L + 1)]
        if window[-1] >= start or any(w not in units.index for w in window):
            continue
        w_rows = units.loc[window]
        if w_rows.exclude_week.any() or any(QUAKE[0] <= w <= QUAKE[1] for w in window):
            continue
        f = forecast_at(o)
        if perishable:
            e = float(w_rows.units.iloc[-1]) - float(f[-1])
        else:
            e = float(w_rows.units.sum()) - float(np.sum(f))
        errs.append(e)
        if len(errs) == ERROR_WINDOW:
            break
    if len(errs) < 3:
        return None, len(errs)
    return float(np.sqrt(np.mean(np.square(errs)))), len(errs)


def run_metrics(out):
    v = out.loc[~out.exclude_week.astype(bool)]
    return dict(
        demand=float(v.demand.sum()), fulfilled=float(v.fulfilled.sum()),
        lost=float(v.lost_units.sum()), spoiled=float(v.spoiled_units.sum()),
        stock_weeks=float(v.average_week_stock.sum()), scored_weeks=int(len(v)),
        ordered=float(v.order_qty.sum()),
    )


def run_series(key):
    series = G['groups'][key].sort_values('wk').reset_index(drop=True)
    meta = G['meta'][key]
    tab = G['lgbm'].get(key)
    life = shelf_life_for_family(meta['family'])
    perishable = life is not None
    eligible = ~series.exclude_week
    rows, notes = [], []
    phases = {
        'calib': (series.split.isin(['train', 'val1', 'val2', 'val3']), series.split.eq('calib')),
        'test': (series.split.ne('test'), series.split.eq('test')),
    }
    for L in G['leads']:
        for phase, (before_mask, sim_mask) in phases.items():
            sim = series.loc[sim_mask, ['wk', 'units', 'exclude_week']]
            before = series.loc[before_mask]
            hist = before.loc[eligible[before_mask], 'units'].to_numpy(float)
            if sim.empty or len(hist) == 0 or not (~sim.exclude_week).any():
                notes.append(dict(store_nbr=key[0], item_nbr=key[1], lead_time=L, phase=phase,
                                  note='no history or no scored weeks'))
                continue
            start = sim.wk.min()
            init, pipe = common_initial_inventory(history=hist, lead_time=L, family=meta['family'])
            # Error origins: the forecast origins LightGBM has before this phase (same set for every method).
            origins = [pd.Timestamp(w) for w, v in zip(tab['orig'], tab['pred'][:, L - 1, QIX[0.5]])
                       if np.isfinite(v) and w < np.datetime64(start, 'ns')]
            hist_at = {}
            run_hist = []
            for w, u, ex in zip(series.wk, series.units, series.exclude_week):
                if not ex:
                    run_hist.append(float(u))
                hist_at[w] = np.asarray(run_hist)
            fc_methods = {
                'ma4': lambda o, m=MODELS[0]: forecast_horizon(hist_at[o], m, L),
                'snaive': lambda o, m=MODELS[1]: forecast_horizon(hist_at[o], m, L),
                'croston': lambda o, m=MODELS[2]: forecast_horizon(hist_at[o], m, L),
                'lgbm_median': lambda o: lgbm_weekly(tab, o, L),
            }
            # Point forecasts read from forecast files (ARIMA, ETS): same handling as the LightGBM median.
            for m, tabs in G['point'].items():
                fc_methods[m] = lambda o, t=tabs[key]: lgbm_weekly(t, o, L)
            fc_methods = {m: f for m, f in fc_methods.items() if m in G['methods']}
            base = dict(store_nbr=key[0], item_nbr=key[1], segment=meta['segment'], family=meta['family'],
                        perishable=perishable, lead_time=L, phase=phase, initial_stock=init)
            for method, fc in fc_methods.items():
                sigma, n_err = error_sigma(series, origins, fc, L, perishable, start)
                sigma_source = 'own_errors'
                if sigma is None:
                    recent = hist[-13:]
                    sigma = float(recent.std(ddof=1)) if len(recent) > 1 else 0.0
                    sigma = sigma * (1 if perishable else math.sqrt(L))
                    sigma_source = 'demand_std_fallback'
                kw = dict(lead_time=L, initial_stock=init, initial_pipeline=pipe or None, history=hist,
                          family=meta['family'], safety_sigma=sigma)
                if method == 'lgbm_median':
                    kw['forecast_fn'] = lambda wk: lgbm_weekly(tab, wk, L)
                elif method in G['point']:
                    kw['forecast_fn'] = lambda wk, t=G['point'][method][key]: lgbm_weekly(t, wk, L)
                for z in Z_GRID:
                    out = simulate(sim, METHOD_NAMES[method], safety_weeks=z, **kw)
                    rows.append(base | dict(method=method, setting=float(z), sigma_e=sigma, n_errors=n_err,
                                            sigma_source=sigma_source) | run_metrics(out))
            for q in (QUANTILES if 'lgbm_quantile' in G['methods'] else ()):
                out = simulate(sim, METHOD_NAMES['lgbm_quantile'], lead_time=L, initial_stock=init,
                               initial_pipeline=pipe or None, history=hist, family=meta['family'],
                               forecast_fn=lambda wk: lgbm_weekly(tab, wk, L),
                               target_fn=lambda wk, q=q: lgbm_target(tab, wk, L, q, perishable))
                rows.append(base | dict(method='lgbm_quantile', setting=float(q), sigma_e=np.nan, n_errors=0,
                                        sigma_source='none') | run_metrics(out))
    return rows, notes


def pooled(df, groups):
    g = df.groupby(groups, observed=True)
    out = g[['demand', 'fulfilled', 'lost', 'spoiled', 'stock_weeks', 'scored_weeks', 'ordered']].sum()
    out['fill_rate'] = out.fulfilled / out.demand
    out['avg_stock'] = out.stock_weeks / out.scored_weeks
    out['weekly_demand'] = out.demand / out.scored_weeks
    out['weeks_of_cover'] = out.avg_stock / out.weekly_demand
    out['spoilage_rate'] = out.spoiled / out.demand
    out['n_series'] = g.size()
    per_series = df.assign(f=df.fulfilled / df.demand.where(df.demand > 0))
    out['share_series_95'] = per_series.groupby(groups, observed=True).f.apply(lambda s: (s.dropna() >= TARGET).mean())
    return out.reset_index()


def choose(cal):
    """Lowest setting with pooled calibration fill >= 95%, per segment, perishable flag, lead time and method."""
    p = pooled(cal, ['segment', 'perishable', 'lead_time', 'method', 'setting'])
    picks = []
    for k, g in p.groupby(['segment', 'perishable', 'lead_time', 'method']):
        g = g.sort_values('setting')
        ok = g[g.fill_rate >= TARGET]
        row = (ok.iloc[0] if len(ok) else g.iloc[-1]).copy()
        row['feasible'] = bool(len(ok))
        picks.append(row)
    return pd.DataFrame(picks)[['segment', 'perishable', 'lead_time', 'method', 'setting', 'feasible', 'fill_rate']] \
        .rename(columns={'fill_rate': 'calib_fill'})


def population_weighted(t):
    """Overall numbers re-weighted to the population segment shares (sample is 750 per segment)."""
    seg = pooled(t, ['lead_time', 'method', 'segment'])
    seg['w'] = seg.segment.map(POP_SHARES)
    cols = ['fill_rate', 'weeks_of_cover', 'spoilage_rate', 'share_series_95']
    return seg.groupby(['lead_time', 'method']).apply(
        lambda g: pd.Series({c: np.average(g[c], weights=g.w) for c in cols}), include_groups=False).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--leads', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', default='outputs/RQ3/final')
    ap.add_argument('--methods', nargs='+', default=list(METHOD_NAMES),
                    help='methods to run; arima and ets read data/processed/forecasts_revised/<method>.parquet')
    ap.add_argument('--append', action='store_true',
                    help='replace only these methods in an existing <out>/all_runs.parquet, keep the others')
    args = ap.parse_args()
    t0 = time.time()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(ROOT / 'data/processed/chosen_series_3000.csv')[KEYS + ['segment']]
    items = pd.read_parquet(ROOT / 'data/processed/items.parquet')[['item_nbr', 'family']]
    sample = sample.merge(items, on='item_nbr', validate='many_to_one')
    sample['family'] = sample.family.str.strip().str.upper()
    if args.n < len(sample):
        sample = sample.groupby('segment', group_keys=False).apply(
            lambda g: g.sample(args.n // 4, random_state=42), include_groups=True)
    panel = pd.read_parquet(ROOT / 'data/processed/panel', columns=KEYS + ['wk', 'units', 'split', 'exclude_week'])
    panel = panel.merge(sample[KEYS], on=KEYS)
    panel['wk'] = pd.to_datetime(panel.wk)
    panel['exclude_week'] = panel.exclude_week.fillna(False).astype(bool)
    fc = pd.read_parquet(ROOT / 'outputs/RQ2/lightgbm_quantile/full/forecast_checkpoint.parquet')
    fc = fc[fc.method.eq('lightgbm_quantile')].merge(sample[KEYS], on=KEYS)
    fc['origin_wk'] = pd.to_datetime(fc.origin_wk)
    G['groups'] = {k: g for k, g in panel.groupby(KEYS, sort=False)}
    G['meta'] = sample.set_index(KEYS)[['segment', 'family']].to_dict('index')
    G['lgbm'] = lgbm_tables(fc)
    G['leads'] = args.leads
    G['methods'] = args.methods
    G['point'] = {}
    for m in ('arima', 'ets'):
        if m in args.methods:
            f = pd.read_parquet(ROOT / f'data/processed/forecasts_revised/{m}.parquet').merge(sample[KEYS], on=KEYS)
            f['origin_wk'] = pd.to_datetime(f.origin_wk)
            G['point'][m] = lgbm_tables(f.assign(quantile=0.5))
    keys = [k for k in G['groups'] if k in G['lgbm']]
    print(f'{len(keys)} series, leads {args.leads}, setup {time.time()-t0:.0f}s', flush=True)

    del panel, fc
    parts_dir = out / ('parts_' + '_'.join(args.methods) if args.append else 'parts')
    parts_dir.mkdir(exist_ok=True)
    for f in parts_dir.glob('*.parquet'):
        f.unlink()
    rows, notes, part = [], [], 0
    with Pool(args.workers, maxtasksperchild=200) as pool:
        for i, (r, n) in enumerate(pool.imap_unordered(run_series, keys, chunksize=4), 1):
            rows += r
            notes += n
            if i % 250 == 0 or i == len(keys):
                pd.DataFrame(rows).to_parquet(parts_dir / f'part-{part:03d}.parquet', index=False)
                rows, part = [], part + 1
                print(f'  {i}/{len(keys)} series, {time.time()-t0:.0f}s', flush=True)
    res = pd.concat([pd.read_parquet(f) for f in sorted(parts_dir.glob('*.parquet'))], ignore_index=True)
    if args.append:
        old = pd.read_parquet(out / 'all_runs.parquet')
        res = pd.concat([old[~old.method.isin(args.methods)], res], ignore_index=True)
    else:
        pd.DataFrame(notes).to_csv(out / 'skipped.csv', index=False)
    res.to_parquet(out / 'all_runs.parquet', index=False)
    keys = res[KEYS].drop_duplicates()

    # Only series scored in both phases for every lead time and method enter the comparison.
    cal, test = res[res.phase.eq('calib')], res[res.phase.eq('test')]
    picks = choose(cal)
    picks.to_csv(out / 'chosen_settings.csv', index=False)
    chosen = test.merge(picks[['segment', 'perishable', 'lead_time', 'method', 'setting', 'feasible']],
                        on=['segment', 'perishable', 'lead_time', 'method', 'setting'])
    chosen_cal = cal.merge(picks[['segment', 'perishable', 'lead_time', 'method', 'setting']],
                           on=['segment', 'perishable', 'lead_time', 'method', 'setting'])
    chosen.to_csv(out / 'test_chosen_per_series.csv', index=False)
    tables = {
        'test_by_method_lead': ['lead_time', 'method'],
        'test_by_segment': ['segment', 'lead_time', 'method'],
        'test_by_perishable': ['perishable', 'lead_time', 'method'],
        'test_by_family': ['family', 'method'],
    }
    for name, groups in tables.items():
        pooled(chosen, groups).to_csv(out / f'{name}.csv', index=False)
    pooled(chosen_cal, ['lead_time', 'method']).to_csv(out / 'calib_by_method_lead.csv', index=False)
    population_weighted(chosen).to_csv(out / 'test_population_weighted.csv', index=False)
    (out / 'config.json').write_text(json.dumps(dict(
        n_series=len(keys), leads=args.leads, methods=sorted(res.method.unique().tolist()), target_fill=TARGET, z_grid=Z_GRID, quantiles=QUANTILES,
        error_window=ERROR_WINDOW, selection='lowest setting with pooled calib fill >= 95% per segment x perishable x L x method',
        safety='z * RMSE of own forecast errors (L-week total; arrival week for perishables)',
        quantile_policy='order-up-to = LightGBM quantile of L-week total; perishable: Q(L) - median(L-1)',
        population_shares=POP_SHARES, runtime_s=round(time.time() - t0)), indent=2))
    print(pooled(chosen, ['lead_time', 'method'])[['lead_time', 'method', 'fill_rate', 'weeks_of_cover',
                                                   'spoilage_rate', 'share_series_95']].round(3).to_string(index=False))
    print(f'done in {time.time()-t0:.0f}s -> {out}')


if __name__ == '__main__':
    main()
