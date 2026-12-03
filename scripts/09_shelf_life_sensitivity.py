"""Shelf-life sensitivity for perishables (report Section 4.3). Run from the repository root:
    python scripts/09_shelf_life_sensitivity.py                # shifts -1, 0, +1 week; L = 1 and 2
    python scripts/09_shelf_life_sensitivity.py --shifts 1 --leads 1

Reruns the RQ3 experiment of scripts/06_rq3_final.py on the perishable series of the 3,000 sample
with every assumed shelf life moved by the same number of weeks (never below 1 week, so a -1 shift
only changes dairy and eggs). For each shift the settings are re-chosen on the calibration weeks and
frozen for the test weeks, exactly as in script 06, for MA-4, LightGBM median and LightGBM quantile.

Writes outputs/RQ3/shelf_life_sensitivity/:
    summary.csv           population-weighted test results per shift, lead time and method
    chosen_settings.csv   the setting picked on calibration weeks for each shift
"""
import argparse
import importlib.util
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import rq3_engine  # noqa: E402

spec = importlib.util.spec_from_file_location('m06', ROOT / 'scripts' / '06_rq3_final.py')
m06 = importlib.util.module_from_spec(spec)
sys.modules['m06'] = m06          # so worker processes can unpickle its functions
spec.loader.exec_module(m06)

BASE = dict(rq3_engine.SHELF_LIFE_WEEKS)
METHODS = ['ma4', 'lgbm_median', 'lgbm_quantile']


def run_shift(shift, leads, workers, sample, panel, fc):
    for fam, weeks in BASE.items():
        rq3_engine.SHELF_LIFE_WEEKS[fam] = max(1, weeks + shift)
    m06.shelf_life_for_family = rq3_engine.shelf_life_for_family
    m06.G.update(groups={k: g for k, g in panel.groupby(m06.KEYS)},
                 meta=sample.set_index(m06.KEYS)[['segment', 'family']].to_dict('index'),
                 lgbm=m06.lgbm_tables(fc), leads=leads, methods=METHODS, point={})
    keys = [k for k in m06.G['groups'] if k in m06.G['lgbm']]
    rows = []
    with Pool(workers) as pool:
        for r, _ in pool.imap_unordered(m06.run_series, keys, chunksize=4):
            rows += r
    runs = pd.DataFrame(rows)
    chosen = m06.choose(runs[runs.phase.eq('calib')])
    test = runs[runs.phase.eq('test')].merge(
        chosen[['segment', 'perishable', 'lead_time', 'method', 'setting']],
        on=['segment', 'perishable', 'lead_time', 'method', 'setting'])
    summary = m06.population_weighted(test)
    for df in (summary, chosen):
        df.insert(0, 'shelf_life_shift_weeks', shift)
    return summary, chosen, len(keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shifts', type=int, nargs='+', default=[-1, 0, 1])
    ap.add_argument('--leads', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', default='outputs/RQ3/shelf_life_sensitivity')
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    keys = m06.KEYS
    sample = pd.read_csv(ROOT / 'data/processed/chosen_series_3000.csv')[keys + ['segment']]
    items = pd.read_parquet(ROOT / 'data/processed/items.parquet')[['item_nbr', 'family']]
    sample = sample.merge(items, on='item_nbr')
    sample['family'] = sample.family.str.strip().str.upper()
    sample = sample[sample.family.isin(BASE)]
    panel = pd.read_parquet(ROOT / 'data/processed/panel',
                            columns=keys + ['wk', 'units', 'split', 'exclude_week']).merge(sample[keys], on=keys)
    panel['wk'] = pd.to_datetime(panel.wk)
    panel['exclude_week'] = panel.exclude_week.fillna(False).astype(bool)
    fc = pd.read_parquet(ROOT / 'outputs/RQ2/lightgbm_quantile/full/forecast_checkpoint.parquet')
    fc = fc[fc.method.eq('lightgbm_quantile')].merge(sample[keys], on=keys)
    fc['origin_wk'] = pd.to_datetime(fc.origin_wk)

    summaries, chosen_all = [], []
    for shift in args.shifts:
        t0 = time.time()
        s, c, n = run_shift(shift, args.leads, args.workers, sample, panel, fc)
        summaries.append(s)
        chosen_all.append(c)
        print(f'shift {shift:+d}: {n} perishable series, {time.time() - t0:.0f} s')
    pd.concat(summaries).to_csv(out / 'summary.csv', index=False)
    pd.concat(chosen_all).to_csv(out / 'chosen_settings.csv', index=False)
    print('wrote', out)


if __name__ == '__main__':
    main()
