"""RQ4: how the forecasts hold up during the April 2016 earthquake.

Run from the repository root: python scripts/07_rq4_earthquake.py

Compares the benchmarks and LightGBM on the val2 and val3 forecast rows whose target window
touches the earthquake weeks (Apr 11 to May 30, 2016), against the same folds' normal rows.
Uses the fold models (fit before each fold), so every forecast is as-of the origin week.
Also splits the quake rows into Manabi and Esmeraldas (the two provinces hit hardest) and the rest.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from load_features import load_features, training_targets  # noqa: E402
from forecast_io import required_keys  # noqa: E402

spec = importlib.util.spec_from_file_location('bench', ROOT / 'scripts/model_refine/01_segments_benchmarks_revised.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

IDS = ['store_nbr', 'item_nbr']
KEY = IDS + ['origin_wk', 'horizon']
HARD_HIT = {'Manabi', 'Esmeraldas'}
POP = {'smooth': 0.861, 'erratic': 0.084, 'intermittent': 0.032, 'lumpy': 0.023}


def score(df, groups, methods):
    rec = []
    for k, g in df.groupby(groups, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        y = g.target.to_numpy(float)
        for m in methods:
            e = g[m].to_numpy(float) - y
            rec.append(dict(zip(groups, k)) | dict(method=m, n_obs=len(g), actual_units=y.sum(),
                       WAPE=np.abs(e).sum() / y.sum(), relative_bias=e.sum() / y.sum()))
    return pd.DataFrame(rec)


def main():
    out = ROOT / 'outputs/RQ4'
    out.mkdir(parents=True, exist_ok=True)
    sample_csv = str(ROOT / 'data/processed/chosen_series_3000.csv')
    cols = ['segment', 'units_t', 'exclude_t', 'roll4_mean', 'state'] + \
        [f'{p}{h}' for h in (1, 2, 3, 4) for p in ('ly_', 'ly_excluded_')]
    feat = load_features(features_dir=str(ROOT / 'data/processed/features'), columns=cols,
                         horizons=(1, 2, 3, 4), sample_csv=sample_csv)
    need = required_keys(feat, horizons=(1, 2, 3, 4), blocks=('val1', 'val2', 'val3'), simulator=True)
    rows = bench.predictions(feat, need)
    fc = pd.read_parquet(ROOT / 'outputs/RQ2/lightgbm_quantile/full/forecast_checkpoint.parquet')
    fc['origin_wk'] = pd.to_datetime(fc.origin_wk)
    med = fc[fc['quantile'].eq(0.5)].rename(columns={'prediction': 'lgbm_median'})[KEY + ['lgbm_median']]
    q95 = fc[fc['quantile'].eq(0.95)].rename(columns={'prediction': 'lgbm_q95'})[KEY + ['lgbm_q95']]
    for m in ('arima', 'ets'):
        f = pd.read_parquet(ROOT / f'data/processed/forecasts_revised/{m}.parquet')
        f['origin_wk'] = pd.to_datetime(f.origin_wk)
        rows = rows.merge(f.rename(columns={'prediction': m})[KEY + [m]], on=KEY, how='left')
    state = feat[IDS + ['state']].drop_duplicates()
    scored = []
    for h in (1, 2, 3, 4):
        for block in ('val2', 'val3'):
            a = training_targets(feat, h, [block], score=True, drop_earthquake=False)
            a = a[IDS + ['wk', 'segment', 'target', f'target_quake_{h}']].rename(
                columns={'wk': 'origin_wk', f'target_quake_{h}': 'quake'}).assign(horizon=h, fold=block)
            scored.append(a)
    s = pd.concat(scored, ignore_index=True)
    s = s.merge(rows[KEY + ['ma4', 'snaive', 'croston', 'arima', 'ets']], on=KEY, validate='one_to_one') \
         .merge(med, on=KEY, validate='one_to_one').merge(q95, on=KEY, validate='one_to_one') \
         .merge(state, on=IDS, validate='many_to_one')
    s['period'] = np.where(s.quake, 'earthquake', 'normal')
    s['region'] = np.where(s.state.isin(HARD_HIT), 'Manabi and Esmeraldas', 'rest of Ecuador')
    methods = ['ma4', 'snaive', 'croston', 'arima', 'ets', 'lgbm_median']
    by_seg = score(s, ['period', 'segment', 'horizon'], methods)
    by_seg.to_csv(out / 'wape_by_period_segment_horizon.csv', index=False)
    by_seg['w'] = by_seg.segment.map(POP)
    overall = by_seg.groupby(['period', 'horizon', 'method']).apply(
        lambda g: pd.Series({'WAPE': np.average(g.WAPE, weights=g.w),
                             'relative_bias': np.average(g.relative_bias, weights=g.w)}),
        include_groups=False).reset_index()
    overall.to_csv(out / 'wape_by_period_horizon_popweighted.csv', index=False)
    region = score(s[s.quake], ['region', 'segment', 'horizon'], methods)
    region['w'] = region.segment.map(POP)
    region = region.groupby(['region', 'horizon', 'method']).apply(
        lambda g: pd.Series({'WAPE': np.average(g.WAPE, weights=g.w),
                             'relative_bias': np.average(g.relative_bias, weights=g.w),
                             'n_obs': g.n_obs.sum()}), include_groups=False).reset_index()
    region.to_csv(out / 'wape_quake_by_region.csv', index=False)
    cov = s.assign(covered=s.target <= s.lgbm_q95).groupby(['period', 'region', 'horizon']).covered.mean().reset_index()
    cov.to_csv(out / 'q95_coverage_by_period_region.csv', index=False)
    weekly = s[s.horizon.eq(1)].groupby(['origin_wk', 'region']).agg(
        actual=('target', 'sum'), lgbm_median=('lgbm_median', 'sum'), ma4=('ma4', 'sum')).reset_index()
    weekly.to_csv(out / 'weekly_totals_h1.csv', index=False)
    print(overall.pivot_table(index=['period', 'horizon'], columns='method', values='WAPE').round(3).to_string())
    print(region.pivot_table(index=['region', 'horizon'], columns='method', values='WAPE').round(3).to_string())
    print(cov.pivot_table(index=['period', 'region'], columns='horizon', values='covered').round(3).to_string())
    print('rows:', s.groupby('period').size().to_dict())


if __name__ == '__main__':
    main()
