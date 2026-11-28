"""Decision 5: global LightGBM point and quantile forecasts on the fixed sample.
Run from repo root: python -u scripts/model_refine/02_lightgbm_quantile.py
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
HORIZONS = (1, 2, 3, 4)
QUANTILES = (.5, .75, .9, .95, .99)
RATIOS = ['units_ratio_13', 'trend_4_26', 'transactions_ratio4']
IDS = ['store_nbr', 'item_nbr']
KEY = IDS + ['origin_wk', 'horizon']
BLOCKS = ['val1', 'val2', 'val3']


def predict_models(fit, rows, cols, args):
    from lightgbm import LGBMRegressor
    params = dict(n_estimators=args.trees, learning_rate=.05, num_leaves=31,
                  min_child_samples=50, random_state=6156, n_jobs=args.threads,
                  verbosity=-1, deterministic=True, force_col_wise=True)
    X, y = fit[cols], fit.target
    preds = []
    for q in (None, *QUANTILES):
        model = LGBMRegressor(**params, **({'objective':'regression'} if q is None else
                              {'objective':'quantile', 'alpha':q}))
        model.fit(X, y)
        p = model.predict(rows[cols])
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite model predictions')
        preds.append(np.maximum(p, 0))
    raw = np.column_stack(preds[1:])
    return preds[0], raw, np.sort(raw, axis=1)


def metrics(df, groups):
    records = []
    for k, g in df.groupby(groups, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        y = g.target.to_numpy(dtype=float)
        p = g.prediction.to_numpy(dtype=float)
        e = p-y
        q = g.quantile_level.iloc[0]
        total = y.sum()
        records.append(dict(zip(groups,k)) | dict(n_obs=len(g), actual_units=total,
            MAE=np.abs(e).mean(), WAPE=np.abs(e).sum()/total if total else np.nan,
            bias=e.mean(), relative_bias=e.sum()/total if total else np.nan,
            pinball_loss=np.maximum(-q*e,(1-q)*e).mean() if q>0 else np.nan,
            coverage=(y<=p).mean() if q>0 else np.nan,
            coverage_strict=(y<p).mean() if q>0 else np.nan))
    return pd.DataFrame(records)


def main():
    from load_features import load_features, training_targets, feature_columns, split_bounds
    from forecast_io import required_keys, write_forecasts
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trees', type=int, default=300)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--pilot', action='store_true', help='H1, val1 only; no forecast export')
    p.add_argument('--skip-ablation', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    out = ROOT / 'outputs/RQ2/lightgbm_quantile' / ('pilot' if args.pilot else 'full')
    out.mkdir(parents=True, exist_ok=True)
    forecast_dir = ROOT / 'data/processed/forecasts_revised'
    config = str(ROOT / 'config/project.yaml')
    sample_csv = ROOT / 'data/processed/chosen_series_3000.csv'
    sample = pd.read_csv(sample_csv)
    if len(sample)!=3000 or sample.duplicated(IDS).any():
        raise ValueError('Expected original 3000 unique series')
    hs = (1,) if args.pilot else HORIZONS
    feat = load_features(features_dir=str(ROOT/'data/processed/features'),
                         sample_csv=str(sample_csv), horizons=hs)
    feat['wk'] = pd.to_datetime(feat.wk)
    if feat.duplicated(IDS+['wk']).any() or len(feat[IDS].drop_duplicates())!=3000:
        raise ValueError('Invalid feature sample')
    if not set(RATIOS)<=set(feat):
        raise ValueError('Missing v1.1 ratio features')
    cols = feature_columns(feat, include_static_train=False)
    # Strict as-of-origin inputs; no whole-train segmentation features.
    for c in cols:
        if pd.api.types.is_object_dtype(feat[c]) or pd.api.types.is_string_dtype(feat[c]):
            feat[c] = feat[c].astype('category')
        elif pd.api.types.is_numeric_dtype(feat[c]):
            feat[c] = feat[c].replace([np.inf,-np.inf],np.nan)
    bounds = split_bounds(config)
    need = required_keys(feat, horizons=hs, blocks=BLOCKS[:1] if args.pilot else BLOCKS,
                         simulator=not args.pilot, config_path=config)
    scored, exports, audits = [], [], []
    variants = ['with_ratios'] if args.skip_ablation else ['without_ratios','with_ratios']
    for h in hs:
        for j, block in enumerate(BLOCKS[:1] if args.pilot else BLOCKS+['final']):
            final = block=='final'
            train_splits = ['train']+BLOCKS[:j]
            cutoff = bounds[train_splits[-1]][1]
            fit = training_targets(feat,h,train_splits,config_path=config,score=False,
                                   capped=False,drop_earthquake=False,keep_dry_spell_zeros=True)
            if fit.empty or (fit[f'target_end_wk_{h}']>cutoff).any():
                raise ValueError('Empty training set or target leakage')
            if final:
                keys = need[(need.horizon==h)&(need.origin_wk>=bounds['val3'][1])]
                actual = pd.concat([training_targets(feat,h,[b],score=True,config_path=config,
                                      drop_earthquake=True).assign(fold=b) for b in ['calib','test']])
            else:
                keys = training_targets(feat,h,[block],score=True,config_path=config,
                                        drop_earthquake=False)[IDS+['wk']].rename(columns={'wk':'origin_wk'}).assign(horizon=h)
                actual = training_targets(feat,h,[block],score=True,config_path=config,
                                          drop_earthquake=True).assign(fold=block)
            actual = actual[IDS+['wk','segment','target','fold']].rename(columns={'wk':'origin_wk'}).assign(horizon=h)
            rows = keys.merge(feat.rename(columns={'wk':'origin_wk'}),on=IDS+['origin_wk'],validate='one_to_one')
            if len(rows)!=len(keys) or (rows.origin_wk<cutoff).any():
                raise ValueError('Missing prediction origins or fit cutoff leakage')
            for variant in (['with_ratios'] if final else variants):
                inputs = cols if variant=='with_ratios' else [c for c in cols if c not in RATIOS]
                print(f'H{h} {block} {variant}: fit {len(fit):,}, predict {len(rows):,}',flush=True)
                point, raw, corrected = predict_models(fit,rows,inputs,args)
                base = rows[KEY].copy()
                base['crossed'] = (np.diff(raw,axis=1)<0).any(axis=1)
                audit = actual.merge(base,on=KEY,validate='one_to_one')
                if len(audit)!=len(actual): raise ValueError('Missing scoring keys')
                for seg,g in audit.groupby('segment',observed=True):
                    audits.append(dict(horizon=h,stage=block,variant=variant,segment=seg,
                                       n_obs=len(g),raw_crossing_rate=g.crossed.mean()))
                for q, pred in zip((0,*QUANTILES),(point,*corrected.T)):
                    pred_df = rows[KEY].assign(prediction=pred,quantile_level=q)
                    s = actual.merge(pred_df,on=KEY,validate='one_to_one').assign(variant=variant)
                    if len(s)!=len(actual): raise ValueError('Missing scoring predictions')
                    scored.append(s)
                    if variant=='with_ratios' and not args.pilot:
                        exports.append(pred_df.drop(columns='quantile_level').assign(
                            quantile=q if q else np.nan,method='lightgbm_quantile' if q else 'lightgbm_point',fit_end_wk=cutoff))
    scored = pd.concat(scored,ignore_index=True)
    val = scored[scored.fold.isin(BLOCKS)]
    pooled = metrics(val,['variant','segment','horizon','quantile_level'])
    pooled.to_csv(out/'validation_metrics.csv',index=False)
    metrics(scored,['variant','fold','segment','horizon','quantile_level']).to_csv(out/'metrics_by_fold.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'crossing_audit.csv',index=False)
    if not args.pilot:
        benchmark = pd.read_csv(ROOT/'outputs/RQ2/benchmarks_revised/benchmark_results_v2.csv')
        point = pooled[pooled.quantile_level.eq(0)&pooled.variant.eq('with_ratios')].copy()
        cmp = benchmark.merge(point,on=['segment','horizon'],suffixes=('_benchmark','_ml'),validate='many_to_one')
        if len(cmp)!=len(benchmark) or not cmp.n_obs_benchmark.eq(cmp.n_obs_ml).all() or not np.allclose(cmp.actual_units_benchmark,cmp.actual_units_ml):
            raise ValueError('Benchmark scoring totals differ')
        cmp.to_csv(out/'benchmark_comparison.csv',index=False)
        fc = pd.concat(exports,ignore_index=True)
        # Save predictions before forecast validation and export.
        fc.to_parquet(
            out / 'forecast_checkpoint.parquet',
            index=False
        )

        print('Forecast checkpoint saved.', flush=True)

        for method,g in fc.groupby('method'):
            for q in ([np.nan] if method=='lightgbm_point' else QUANTILES):
                part = g[g["quantile"].isna() if np.isnan(q) else g["quantile"].eq(q)]
                if part.duplicated(KEY).any() or len(part)!=len(need) or len(part.merge(need,on=KEY))!=len(need):
                    raise ValueError(f'Incorrect export keys {method} {q}')
            write_forecasts(g,method,forecast_dir=str(forecast_dir),required=need,overwrite=args.overwrite,
                            note='Decision 5; fixed sample; raw fitting targets; sorted nonnegative quantiles; frozen final fit')
    (out/'run_config.json').write_text(json.dumps(vars(args)|{'features':cols,'ratios':RATIOS,'quantile_level_zero':'point forecast'},indent=2))
    print(f'Completed. Results: {out}',flush=True)

if __name__=='__main__':
    main()
