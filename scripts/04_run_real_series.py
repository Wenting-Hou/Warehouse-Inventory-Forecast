"""Run from repository root, after installing project requirements.

python scripts/run_real_series.py
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.src_inventory_skeleton import simulate_ma4
from src.load_data import load_panel
from src.rq3_engine import score


def main():
    panel = load_panel()
    needed = {'store_nbr', 'item_nbr', 'wk', 'units', 'split', 'exclude_week'}
    missing = needed - set(panel.columns)
    if missing:
        raise ValueError(f'Missing panel columns: {sorted(missing)}')
    eligible = panel.loc[panel.split.eq('calib'), ['store_nbr', 'item_nbr']].drop_duplicates()
    prior = panel.loc[panel.split.isin(['train', 'val1', 'val2', 'val3']),
                      ['store_nbr', 'item_nbr']].drop_duplicates()
    keys = (eligible.merge(prior, on=['store_nbr', 'item_nbr'])
            .sort_values(['store_nbr', 'item_nbr']).head(3))
    results = []
    output_dir = ROOT / 'outputs' / 'chunk1'
    output_dir.mkdir(parents=True, exist_ok=True)
    for store, item in keys.itertuples(index=False, name=None):
        s = panel.loc[(panel.store_nbr == store) & (panel.item_nbr == item)].sort_values('wk')
        past = s.loc[s.split.isin(['train', 'val1', 'val2', 'val3'])]
        calib = s.loc[s.split.eq('calib'), ['wk', 'units', 'exclude_week']]
        if past.empty or calib.empty:
            print(f'Skipping store={store} item={item}: missing history or calibration')
            continue
        history = past.units.to_numpy(dtype=float)
        initial_stock = int(round(float(history[-13:].mean()) * 1))
        trace = simulate_ma4(calib, lead_time=1, initial_stock=initial_stock, history=history)
        assert (trace.ending_stock >= -1e-9).all()
        assert ((trace.starting_stock + trace.received - trace.fulfilled - trace.spoilage - trace.ending_stock).abs() < 1e-8).all()
        trace.to_csv(output_dir / f'store_{store}_item_{item}_trace.csv', index=False)
        results.append(dict(store_nbr=store, item_nbr=item, initial_stock=initial_stock, **score(trace)))
    if not results:
        raise RuntimeError('No eligible calibration series found')
    summary = pd.DataFrame(results)
    summary.to_csv(output_dir / 'summary.csv', index=False)
    print(summary.to_string(index=False))
    print(f'Saved traces and summary to {output_dir}')


if __name__ == '__main__':
    main()
