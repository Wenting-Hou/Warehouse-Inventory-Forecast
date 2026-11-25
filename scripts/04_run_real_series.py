"""RQ3 batch experiment. Run from repository root.
python scripts/04_run_real_series.py --sample-size 20 --lead-times 1
python scripts/04_run_real_series.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_data import load_panel
from src.rq3_engine import MODELS, evaluate_calibration, evaluate_test

KEYS = ['store_nbr', 'item_nbr']
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']
TARGET = .95
GRID = (0, .5, 1, 1.5, 2, 3, 4)


def load_sample(n):
    base = ROOT / 'data/processed'
    sample = pd.read_csv(base / 'chosen_series_3000.csv')[KEYS + ['segment']]
    sample['segment'] = sample.segment.str.strip().str.lower()
    if sample.duplicated(KEYS).any() or set(sample.segment) != set(SEGMENTS):
        raise ValueError('Invalid benchmark keys or segments')
    if len(sample) != 3000 or not sample.segment.value_counts().eq(750).all():
        raise ValueError('Expected 750 series in each of four segments')
    path = base / 'items.parquet'
    items = pd.read_parquet(path) if path.exists() else pd.read_csv(ROOT / 'data/raw/items.csv')
    sample = sample.merge(items[['item_nbr', 'family']].drop_duplicates(), on='item_nbr', how='left', validate='many_to_one')
    if sample.family.isna().any():
        raise ValueError('Missing family metadata')
    sample['family'] = sample.family.str.strip().str.upper()
    if n < len(sample):
        # Deterministic, approximately balanced smoke-test sample.
        parts = [g.sort_values(KEYS).sample(frac=1, random_state=42).assign(rank=lambda x: np.arange(len(x))) for _, g in sample.groupby('segment')]
        sample = pd.concat(parts).sort_values(['rank', 'segment']).head(n).drop(columns='rank')
    return sample.sort_values(KEYS)


def aggregate(results, groups):
    rows = []
    for key, g in results.groupby(groups, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        demand = g.demand_units.sum()
        weeks = g.scored_weeks.sum()
        valid = g.fill_rate.notna()
        rows.append(dict(zip(groups, key)) | {
            'series_scenarios': len(g), 'positive_demand_cases': int(valid.sum()),
            'fill_rate': g.fulfilled_units.sum() / demand if demand else np.nan,
            'average_stock': (g.average_stock * g.scored_weeks).sum() / weeks if weeks else np.nan,
            'lost_units': g.lost_units.sum(), 'spoiled_units': g.spoiled_units.sum(),
            'demand_units': demand, 'scored_weeks': weeks,
            'share_meeting_95': g.loc[valid, 'fill_rate'].ge(TARGET).mean(),
        })
    return pd.DataFrame(rows)


def winners(results, groups):
    rows = []
    for key, g in results.groupby(groups, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        valid = g.dropna(subset=['fill_rate', 'average_stock'])
        feasible = valid[valid.fill_rate >= TARGET]
        if valid.empty:
            status, selected = 'undefined_service', []
        elif feasible.empty:
            status = 'no_feasible_model'
            best = valid[ np.isclose(valid.fill_rate, valid.fill_rate.max(), rtol=0, atol=1e-10)]
            selected = best.loc[np.isclose(best.average_stock, best.average_stock.min(), rtol=0, atol=1e-8), 'model'].tolist()
        else:
            status = 'feasible'
            selected = feasible.loc[np.isclose(feasible.average_stock, feasible.average_stock.min(), rtol=0, atol=1e-8), 'model'].tolist()
        rows.append(dict(zip(groups, key)) | {'status': status, 'selected_models': ' | '.join(selected), 'tie': len(selected)>1})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-size', type=int, default=3000)
    parser.add_argument('--lead-times', type=int, nargs='+', choices=[1,2,3,4], default=[1,2,3,4])
    parser.add_argument('--shelf-adjustment', type=int, choices=[-1,0,1], default=0)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if not 4 <= args.sample_size <= 3000:
        parser.error('sample size must be 4 to 3000')
    leads = sorted(set(args.lead_times))
    out = args.output_dir or ROOT / 'outputs/rq3' / f'n{args.sample_size}_L{"-".join(map(str,leads))}_shelf{args.shelf_adjustment:+d}'
    out.mkdir(parents=True, exist_ok=False)
    sample = load_sample(args.sample_size)
    sample.to_csv(out / 'sample.csv', index=False)
    config = dict(sample_size=len(sample), lead_times=leads, shelf_adjustment=args.shelf_adjustment, target_fill=TARGET, safety_grid=GRID, models=MODELS, seed=42)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    panel = load_panel()
    cols = KEYS + ['wk','units','split','exclude_week']
    panel = panel[cols].merge(sample[KEYS], on=KEYS, how='inner', validate='many_to_one')
    panel['wk'] = pd.to_datetime(panel.wk)
    panel['exclude_week'] = panel.exclude_week.fillna(False).astype(bool)
    if panel.duplicated(KEYS+['wk']).any():
        raise ValueError('Duplicate series-week rows')
    grouped = panel.groupby(KEYS, sort=False)
    results, calibrations, failures = [], [], []
    for i, r in enumerate(sample.itertuples(index=False), 1):
        for lead in leads:
            meta = dict(store_nbr=r.store_nbr, item_nbr=r.item_nbr, segment=r.segment, family=r.family, lead_time=lead, shelf_adjustment=args.shelf_adjustment)
            try:
                series = grouped.get_group((r.store_nbr,r.item_nbr)).sort_values('wk')
                if not series.wk.diff().dropna().eq(pd.Timedelta(days=7)).all():
                    raise ValueError('Nonconsecutive weekly observations')
                cal, _ = evaluate_calibration(series, lead_time=lead, safety_grid=GRID, target_fill=TARGET, family=r.family, shelf_life_adjustment=args.shelf_adjustment)
                test, traces = evaluate_test(series, cal, lead_time=lead, family=r.family, shelf_life_adjustment=args.shelf_adjustment)
                if len(test)!=len(MODELS) or set(test.model)!=set(MODELS) or test.initial_stock.nunique()!=1:
                    raise ValueError('Incomplete or unequal model comparison')
                batch = []
                for row in test.to_dict('records'):
                    trace = traces[row['model']]
                    valid = trace.loc[~trace.exclude_week]
                    if valid.empty:
                        raise ValueError('No scored test weeks')
                    if not np.allclose(trace.starting_stock+trace.received-trace.fulfilled-trace.spoiled_units, trace.ending_stock, atol=1e-8, rtol=0):
                        raise ValueError('Inventory conservation failed')
                    batch.append(row | meta | {'demand_units': valid.demand.sum(), 'fulfilled_units': valid.fulfilled.sum()})
                results.extend(batch)
                calibrations.extend(row | meta for row in cal.to_dict('records'))
            except Exception as exc:
                failures.append(meta | {'error': repr(exc)})
        if i % 20 == 0 or i == len(sample):
            print(f'{i}/{len(sample)} series; {len(results)} test rows; {len(failures)} failed scenarios', flush=True)
            pd.DataFrame(results).to_csv(out/'test_results.csv', index=False)
            pd.DataFrame(calibrations).to_csv(out/'calibration_results.csv', index=False)
            pd.DataFrame(failures, columns=KEYS+['segment','family','lead_time','shelf_adjustment','error']).to_csv(out/'failures.csv', index=False)
    if not results:
        raise RuntimeError('No successful comparisons; inspect failures.csv')
    df = pd.DataFrame(results)
    for name, dims in {'overall': [], 'lead_time':['lead_time'], 'segment':['segment','lead_time'], 'family':['family','lead_time'], 'family_segment':['family','segment','lead_time']}.items():
        summary = aggregate(df, dims+['model'])
        summary.to_csv(out/f'summary_{name}.csv', index=False)
        # Overall is an equal-scenario pool; lead-specific tables are primary.
        if dims:
            winners(summary, dims).to_csv(out/f'preferred_{name}.csv', index=False)
    win = winners(df, KEYS+['segment','family','lead_time'])
    win.to_csv(out/'series_winners.csv', index=False)
    rates = []
    for (segment, lead), g in win.groupby(['segment','lead_time']):
        for model in MODELS:
            credit = sum(1/len(s.split(' | ')) for s in g.loc[g.status.eq('feasible'),'selected_models'] if model in s.split(' | '))
            rates.append({'segment':segment,'lead_time':lead,'model':model,'win_share':credit/len(g),'cases':len(g),'no_feasible_share':g.status.eq('no_feasible_model').mean(),'undefined_share':g.status.eq('undefined_service').mean()})
    pd.DataFrame(rates).to_csv(out/'win_rates.csv', index=False)
    print(f'Outputs: {out}; expected test rows: {len(sample)*len(leads)*len(MODELS)}; actual: {len(df)}')
    if failures:
        raise SystemExit('Incomplete experiment: review failures before interpreting results.')


if __name__ == '__main__':
    main()
