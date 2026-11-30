"""ARIMA and exponential smoothing (ETS) benchmarks on the fixed 3,000-series sample.

Run from the repo root: python scripts/model_refine/03_arima_ets.py

Same rules as the other methods (data/FORECASTS.md):
- History is the series' eligible weeks only (excluded weeks left out), as for MA-4 and Croston.
- Parameters are fit once per stage, on history through the same cutoff week LightGBM used
  (2015-11-09 for val1 origins, 2016-02-08 for val2, 2016-05-09 for val3, 2016-08-08 for calib
  and test), then frozen; at each origin the frozen model is updated with the history up to that
  week (statsforecast `forward`) and forecasts the next 4 weeks.
- Forecasts are the cumulative totals over 1 to 4 weeks, negatives clipped to 0.
- Models: AutoARIMA (non-seasonal; a 52-week seasonal ARIMA is too slow for 3,000 weekly series)
  and AutoETS with additive or multiplicative error and trend chosen by AICc, no seasonality.
- Scored on exactly the benchmark rows (earthquake weeks removed), written in the shared
  forecast format to data/processed/forecasts_revised/{arima,ets}.parquet.
"""
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
IDS = ['store_nbr', 'item_nbr']
KEY = IDS + ['origin_wk', 'horizon']
H = 4
CUTOFFS = [pd.Timestamp(d) for d in ('2015-11-09', '2016-02-08', '2016-05-09', '2016-08-08')]
METHODS = ('arima', 'ets')
G = {}


def stage_cutoff(origin):
    """Latest cutoff at or before the origin: the fit end LightGBM used for that origin."""
    return max(c for c in CUTOFFS if c <= origin)


def make(method):
    from statsforecast.models import AutoARIMA, AutoETS
    return AutoARIMA() if method == 'arima' else AutoETS(model='ZZN')


def run_series(key):
    warnings.filterwarnings('ignore')
    s = G['series'][key]
    wk, units = s['wk'], s['units']
    origins = G['origins'][key]
    out, notes = [], []
    for method in METHODS:
        for cutoff in sorted({stage_cutoff(o) for o in origins}):
            y_fit = units[wk <= cutoff]
            stage_origins = [o for o in origins if stage_cutoff(o) == cutoff]
            model = None
            if len(y_fit) >= 8 and y_fit.std() > 0:
                try:
                    model = make(method).fit(y_fit)
                except Exception as e:  # noqa: BLE001
                    notes.append(dict(store_nbr=key[0], item_nbr=key[1], method=method, cutoff=cutoff,
                                      note=f'fit failed, MA-4 used: {type(e).__name__}'))
            elif len(y_fit):
                notes.append(dict(store_nbr=key[0], item_nbr=key[1], method=method, cutoff=cutoff,
                                  note='constant or short history, last-4 mean used'))
            for o in stage_origins:
                y = units[wk <= o]
                f = None
                if model is not None:
                    try:
                        f = np.asarray(model.forward(y, h=H)['mean'], float)
                    except Exception:  # noqa: BLE001
                        f = None
                if f is None or not np.isfinite(f).all():
                    f = np.full(H, y[-4:].mean() if len(y) else 0.0)
                cum = np.cumsum(np.clip(f, 0, None))
                for h in range(1, H + 1):
                    out.append((key[0], key[1], o, h, method, cum[h - 1], cutoff))
    return out, notes


def score_table(scored, groups, methods):
    rec = []
    for k, g in scored.groupby(groups, observed=True, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        y = g.target.to_numpy(float)
        for m in methods:
            e = g[m].to_numpy(float) - y
            rec.append(dict(zip(groups, k)) | dict(method=m, n_obs=len(g), actual_units=y.sum(),
                       MAE=np.abs(e).mean(), WAPE=np.abs(e).sum() / y.sum(), bias=e.mean(),
                       relative_bias=e.sum() / y.sum()))
    return pd.DataFrame(rec)


def main():
    from load_features import load_features, training_targets
    from forecast_io import required_keys, write_forecasts
    t0 = time.time()
    out_dir = ROOT / 'outputs/RQ2/arima_ets'
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_csv = str(ROOT / 'data/processed/chosen_series_3000.csv')
    feat = load_features(features_dir=str(ROOT / 'data/processed/features'), columns=['segment'],
                         horizons=(1, 2, 3, 4), sample_csv=sample_csv)
    need = required_keys(feat, horizons=(1, 2, 3, 4), blocks=('val1', 'val2', 'val3'), simulator=True)
    need['origin_wk'] = pd.to_datetime(need.origin_wk)
    panel = pd.read_parquet(ROOT / 'data/processed/panel', columns=IDS + ['wk', 'units', 'exclude_week'])
    panel = panel.merge(pd.read_csv(sample_csv)[IDS], on=IDS)
    panel['wk'] = pd.to_datetime(panel.wk)
    panel = panel[~panel.exclude_week.fillna(False).astype(bool)].sort_values(IDS + ['wk'])
    G['series'] = {k: {'wk': g.wk.to_numpy(), 'units': g.units.to_numpy(float)} for k, g in panel.groupby(IDS)}
    G['origins'] = {k: sorted(g.origin_wk.unique()) for k, g in need.groupby(IDS)}
    keys = [k for k in G['origins'] if k in G['series']]
    if os.environ.get('SMOKE'):
        keys = keys[:int(os.environ['SMOKE'])]
        need = need.merge(pd.DataFrame(keys, columns=IDS), on=IDS)
        feat = feat.merge(pd.DataFrame(keys, columns=IDS), on=IDS)
        out_dir = out_dir / 'smoke'
        out_dir.mkdir(exist_ok=True)
    print(f'{len(keys)} series, {len(need):,} forecast keys per method, setup {time.time()-t0:.0f}s', flush=True)
    rows, notes = [], []
    with Pool(2, maxtasksperchild=300) as pool:
        for i, (r, n) in enumerate(pool.imap_unordered(run_series, keys, chunksize=10), 1):
            rows += r
            notes += n
            if i % 500 == 0:
                print(f'  {i}/{len(keys)} series, {time.time()-t0:.0f}s', flush=True)
    fc = pd.DataFrame(rows, columns=['store_nbr', 'item_nbr', 'origin_wk', 'horizon', 'method', 'prediction',
                                     'fit_end_wk'])
    fc['quantile'] = np.nan
    pd.DataFrame(notes).to_csv(out_dir / 'fit_notes.csv', index=False)
    fc_need = fc.merge(need, on=KEY)  # keep only required rows (each origin forecasts all 4 horizons)
    for m in METHODS:
        write_forecasts(fc_need[fc_need.method.eq(m)], m, forecast_dir=str(out_dir / 'forecast_files' if os.environ.get('SMOKE') else ROOT / 'data/processed/forecasts_revised'),
                        required=need, note='AutoARIMA/AutoETS, eligible-week history, params frozen per stage, '
                        'updated weekly with forward(); same cutoffs as LightGBM')
    fc_need.to_parquet(out_dir / 'forecasts_arima_ets.parquet', index=False)

    wide = fc_need.pivot_table(index=KEY, columns='method', values='prediction').reset_index()
    scored = []
    for h in (1, 2, 3, 4):
        for b in ('val1', 'val2', 'val3'):
            a = training_targets(feat, h, [b], score=True, drop_earthquake=True)
            a = a[IDS + ['wk', 'segment', 'target']].rename(columns={'wk': 'origin_wk'}).assign(horizon=h, fold=b)
            a['origin_wk'] = pd.to_datetime(a.origin_wk)
            scored.append(a)
    s = pd.concat(scored, ignore_index=True).merge(wide, on=KEY, how='left', validate='one_to_one')
    if s[list(METHODS)].isna().any().any():
        raise ValueError('Missing ARIMA/ETS forecasts on scoring rows')
    res = score_table(s, ['segment', 'horizon'], METHODS)
    res.to_csv(out_dir / 'arima_ets_results.csv', index=False)
    score_table(s, ['segment', 'horizon', 'fold'], METHODS).to_csv(out_dir / 'arima_ets_results_by_fold.csv', index=False)
    print(res.pivot_table(index=['segment', 'horizon'], columns='method', values='WAPE').round(3).to_string())
    print('rows scored per horizon:', s.groupby('horizon').size().to_dict())
    print(f'notes: {len(notes)}; done in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
