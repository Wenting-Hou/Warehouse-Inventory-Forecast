"""Decision 13: common-sample cumulative benchmark forecasts and validation scores.
Run from repository root. Uses the feature table built from the shared Drive panel;
never resamples or changes segmentation. Earthquake windows are excluded from
normal scoring, not from historical observations or exported forecasts.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
HORIZONS = (1, 2, 3, 4)
BLOCKS = ('val1', 'val2', 'val3')
KEY = ['store_nbr', 'item_nbr', 'origin_wk', 'horizon']
METHODS = {'ma4': 'Moving Average (4-week)', 'snaive': 'Seasonal Naive (52-week)', 'croston': 'Croston (alpha=0.1)'}
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']


def croston_after(units, excluded, alpha=0.1):
    """Forecast after observing t; excluded weeks do not advance the interval.
    Initial interval 1 matches the original benchmark; no positive history -> 0.
    """
    z, p, elapsed = None, 1.0, 0
    out = np.zeros(len(units))
    for t, (u, skip) in enumerate(zip(units, excluded)):
        if not skip:
            elapsed += 1
            if u > 0:
                if z is None:
                    z = float(u)
                else:
                    z += alpha * (u - z)
                    p += alpha * (elapsed - p)
                elapsed = 0
        out[t] = 0.0 if z is None else z / p
    return out


def predictions(feat, need):
    feat = feat.sort_values(['store_nbr', 'item_nbr', 'wk']).reset_index(drop=True).copy()
    feat['croston_weekly'] = 0.0
    for _, g in feat.groupby(['store_nbr', 'item_nbr'], sort=False):
        feat.loc[g.index, 'croston_weekly'] = croston_after(g.units_t.to_numpy(), g.exclude_t.to_numpy())
    cols = ['store_nbr', 'item_nbr', 'wk', 'roll4_mean', 'croston_weekly'] + [f'{prefix}{h}' for h in HORIZONS for prefix in ('ly_', 'ly_excluded_')]
    rows = need.merge(feat[cols].rename(columns={'wk': 'origin_wk'}), on=KEY[:3], how='left', validate='many_to_one', indicator=True)
    if not rows['_merge'].eq('both').all():
        raise ValueError('Missing feature origins')
    rows['ma4'] = rows.roll4_mean.fillna(0) * rows.horizon
    rows['croston'] = rows.croston_weekly * rows.horizon
    rows['snaive'] = rows.ma4
    rows['seasonal_fallback'] = True
    for h in HORIZONS:
        valid = rows.horizon.eq(h) & rows[f'ly_{h}'].notna() & rows[f'ly_excluded_{h}'].eq(0)
        rows.loc[valid, 'snaive'] = rows.loc[valid, f'ly_{h}']
        rows.loc[valid, 'seasonal_fallback'] = False
    if not np.isfinite(rows[list(METHODS)].to_numpy()).all() or (rows[list(METHODS)] < 0).any().any():
        raise ValueError('Invalid forecast values')
    return rows


def score_table(scored, groups):
    records = []
    for key, g in scored.groupby(groups, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        actual = g.target.to_numpy(dtype=float)
        total = actual.sum()
        for method, name in METHODS.items():
            error = g[method].to_numpy(dtype=float) - actual
            records.append(dict(zip(groups, key)) | dict(method=method, model=name, n_obs=len(g), n_series=g[['store_nbr','item_nbr']].drop_duplicates().shape[0], actual_units=total, MAE=np.abs(error).mean(), WAPE=np.abs(error).sum()/total if total else np.nan, bias=error.mean(), relative_bias=error.sum()/total if total else np.nan))
    return pd.DataFrame(records)


def main():
    from load_features import load_features, training_targets
    from forecast_io import required_keys, write_forecasts
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir', default='data/processed/features')
    p.add_argument('--sample-csv', default='data/processed/chosen_series_3000.csv')
    p.add_argument('--config', default='config/project.yaml')
    p.add_argument('--out', default='outputs/RQ2/benchmarks_revised')
    p.add_argument('--forecast-dir', default='data/processed/forecasts_revised')
    p.add_argument('--overwrite', action='store_true', help='Allow replacement of existing forecast files')
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(args.sample_csv)
    ids = ['store_nbr', 'item_nbr']
    if len(sample) != 3000 or sample.duplicated(ids).any():
        raise ValueError('Expected the original 3,000 unique sampled series')
    columns = ['segment', 'units_t', 'exclude_t', 'roll4_mean'] + [f'{prefix}{h}' for h in HORIZONS for prefix in ('ly_', 'ly_excluded_')]
    feat = load_features(features_dir=args.features_dir, columns=columns, horizons=HORIZONS, sample_csv=args.sample_csv)
    if feat.duplicated(ids + ['wk']).any() or feat[ids].drop_duplicates().shape[0] != 3000:
        raise ValueError('Feature sample is incomplete or contains duplicate origins')
    if feat[['units_t','exclude_t','segment']].isna().any().any() or not feat.segment.isin(SEGMENTS).all():
        raise ValueError('Invalid history or segment labels')
    if 'segment' in sample:
        labels = feat[ids+['segment']].drop_duplicates().merge(sample[ids+['segment']], on=ids, validate='one_to_one', suffixes=('_feature','_sample'))
        if not labels.segment_feature.eq(labels.segment_sample).all():
            raise ValueError('Feature and sample segments disagree')
    need = required_keys(feat, horizons=HORIZONS, blocks=BLOCKS, simulator=True, config_path=args.config)
    rows = predictions(feat, need)
    if len(rows) != len(need) or rows.duplicated(KEY).any():
        raise ValueError('Forecast keys do not match required keys')
    scored, audit = [], []
    for h in HORIZONS:
        for block in BLOCKS:
            before = training_targets(feat, h, [block], score=True, drop_earthquake=False, config_path=args.config)
            actual = training_targets(feat, h, [block], score=True, drop_earthquake=True, config_path=args.config)
            if actual[f'target_quake_{h}'].any() or actual.empty:
                raise ValueError(f'Invalid scoring rows: {block}, h={h}')
            actual = actual[ids+['wk','segment','target']].rename(columns={'wk':'origin_wk'}).assign(horizon=h, fold=block)
            joined = actual.merge(rows[KEY+list(METHODS)+['seasonal_fallback']], on=KEY, how='left', validate='one_to_one', indicator=True)
            if not joined['_merge'].eq('both').all() or joined[list(METHODS)].isna().any().any():
                raise ValueError('Missing predictions on common scoring rows')
            scored.append(joined.drop(columns='_merge'))
            audit.append(dict(horizon=h, fold=block, before_quake_filter=len(before), scored_rows=len(actual), earthquake_rows_removed=len(before)-len(actual), seasonal_fallback_rows=int(joined.seasonal_fallback.sum())))
    scored = pd.concat(scored, ignore_index=True)
    if scored.duplicated(KEY).any():
        raise ValueError('Validation blocks overlap')
    pooled = score_table(scored, ['segment','horizon'])
    by_fold = score_table(scored, ['segment','horizon','fold'])
    pooled.to_csv(out/'benchmark_results_v2.csv', index=False)
    by_fold.to_csv(out/'benchmark_results_by_fold_v2.csv', index=False)
    score_table(scored, ['horizon']).to_csv(out/'benchmark_overall_v2.csv', index=False)
    pd.DataFrame(audit).to_csv(out/'scoring_audit.csv', index=False)
    wide = pooled.pivot(index=['segment','horizon'], columns='method', values='WAPE').reindex(columns=list(METHODS))
    wide['preferred_model'] = wide.apply(lambda r: 'undefined' if r.isna().all() else ' / '.join(r.index[np.isclose(r.to_numpy(dtype=float), r.min(), rtol=0, atol=1e-12)]), axis=1)
    wide.to_csv(out/'benchmark_wape_table_v2.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 2, figsize=(12,8), sharex=True)
    for seg, ax in zip(SEGMENTS, axes.flat):
        for method in METHODS:
            d = pooled[(pooled.segment == seg) & (pooled.method == method)].sort_values('horizon')
            ax.plot(d.horizon, d.WAPE, marker='o', label=method)
        ax.set(title=seg.title(), xlabel='Cumulative horizon (weeks)', ylabel='WAPE', xticks=HORIZONS)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/'benchmark_wape_by_horizon.png', dpi=200)
    plt.close(fig)
    for method in METHODS:
        fc = rows[KEY].assign(method=method, quantile=np.nan, prediction=rows[method], fit_end_wk=rows.origin_wk)
        write_forecasts(fc, method, forecast_dir=args.forecast_dir, required=need, overwrite=args.overwrite, note='Decision 13: cumulative h=1..4; quake windows excluded from validation scores only; fixed sample')
    print(wide.to_string())
    print(f'Completed: {len(scored):,} common scoring keys; {len(need):,} forecast keys per method.')
    print(f'Results: {out}; forecasts: {args.forecast_dir}')


if __name__ == '__main__':
    main()
