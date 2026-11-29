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
from src.rq3_engine import (
    MODELS,
    evaluate_calibration,
    evaluate_test,
    shelf_life_for_family,
)

KEYS = ['store_nbr', 'item_nbr']
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']
TARGET = .95
GRID = (0, .5, 1, 1.5, 2, 3, 4)
POLICY_VERSION = 'shelf_life_aware_v2'
INITIAL_LOOKBACK = 13
INITIAL_SAFETY_MULTIPLIER = 1.0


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
        spoiled = g.spoiled_units.sum()

        valid = np.isfinite(g.fill_rate)
        valid_stock = np.isfinite(g.average_stock)

        stock_weeks = g.loc[
            valid_stock, 'scored_weeks'
        ].sum()

        rows.append(dict(zip(groups, key)) | {

            'series_scenarios': len(g),

            'positive_demand_cases': int(valid.sum()),

            'undefined_service_cases': int((~valid).sum()),

            'undefined_service_share': float(
                (~valid).mean()
            ),

            'fill_rate': (
                g.fulfilled_units.sum() / demand
                if demand > 0 else np.nan
            ),

            'average_stock': (
                (
                    g.loc[valid_stock, 'average_stock']
                    * g.loc[valid_stock, 'scored_weeks']
                ).sum() / stock_weeks
                if stock_weeks > 0 else np.nan
            ),

            'lost_units': g.lost_units.sum(),

            'spoiled_units': spoiled,

            'spoilage_to_demand': (
                spoiled / demand
                if demand > 0 else np.nan
            ),

            'demand_units': demand,

            'scored_weeks': weeks,

            'share_meeting_95': (
                g.loc[valid, 'fill_rate']
                .ge(TARGET).mean()
            ),

            'mean_safety_multiplier': (
                g.safety_multiplier.mean()
            ),

            'median_safety_multiplier': (
                g.safety_multiplier.median()
            ),

            'share_at_max_safety': (
                g.at_safety_grid_max.mean()
            ),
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

def calibration_test_diagnostics(calibrations, results):

    keys = KEYS + [
        'segment',
        'family',
        'lead_time',
        'model',
    ]

    columns = keys + [
        'fill_rate',
        'average_stock',
        'spoiled_units',
        'demand_units',
        'safety_multiplier',
        'meets_target',
        'at_safety_grid_max',
    ]

    paired = calibrations[columns].merge(
        results[columns],
        on=keys,
        suffixes=('_calib', '_test'),
        validate='one_to_one',
    )

    if (
        len(paired) != len(results)
        or len(paired) != len(calibrations)
    ):
        raise ValueError(
            'Incomplete calibration-test pairing'
        )

    paired['fill_rate_change'] = (
        paired.fill_rate_test
        - paired.fill_rate_calib
    )

    paired['average_stock_change'] = (
        paired.average_stock_test
        - paired.average_stock_calib
    )

    paired['both_service_defined'] = (
        np.isfinite(paired.fill_rate_calib)
        & np.isfinite(paired.fill_rate_test)
    )

    paired['service_transition'] = np.select(
        [
            ~paired.both_service_defined,

            paired.meets_target_calib
            & paired.meets_target_test,

            paired.meets_target_calib
            & ~paired.meets_target_test,

            ~paired.meets_target_calib
            & paired.meets_target_test,
        ],
        [
            'undefined_service',
            'maintained_target',
            'lost_target',
            'gained_target',
        ],
        default='below_target_both',
    )

    return paired

def summarize_calibration_robustness(paired, groups):

    rows = []

    for key, g in paired.groupby(groups, dropna=False):

        key = key if isinstance(key, tuple) else (key,)

        valid = g.loc[g.both_service_defined]

        calibration_attainment = (
            valid.meets_target_calib.mean()
        )

        test_attainment = (
            valid.meets_target_test.mean()
        )

        reached_calibration_target = valid.loc[
            valid.meets_target_calib
        ]

        rows.append(dict(zip(groups, key)) | {

            'total_cases': len(g),

            'paired_valid_cases': len(valid),

            'undefined_cases': (
                len(g) - len(valid)
            ),

            'calibration_share_meeting_95': (
                calibration_attainment
            ),

            'test_share_meeting_95': (
                test_attainment
            ),

            'attainment_change_pp': (
                100 * (
                    test_attainment
                    - calibration_attainment
                )
            ),

            'mean_fill_rate_calib': (
                valid.fill_rate_calib.mean()
            ),

            'mean_fill_rate_test': (
                valid.fill_rate_test.mean()
            ),

            'mean_fill_rate_change': (
                valid.fill_rate_change.mean()
            ),

            'share_lost_target': (
                valid.service_transition
                .eq('lost_target').mean()
            ),

            'share_gained_target': (
                valid.service_transition
                .eq('gained_target').mean()
            ),

            'target_retention_rate': (
                reached_calibration_target
                .meets_target_test.mean()
            ),

            'share_at_max_safety': (
                g.at_safety_grid_max_calib.mean()
            ),

            'mean_safety_multiplier': (
                g.safety_multiplier_calib.mean()
            ),

            'median_safety_multiplier': (
                g.safety_multiplier_calib.median()
            ),
        })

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
    out = (
        args.output_dir
        or ROOT / 'outputs/RQ3/refined'
        / (
            f'n{args.sample_size}'
            f'_L{"-".join(map(str, leads))}'
            f'_shelf{args.shelf_adjustment:+d}'
        )
    )
    out.mkdir(parents=True, exist_ok=False)
    sample = load_sample(args.sample_size)
    sample.to_csv(out / 'sample.csv', index=False)
    config = dict(
        sample_size=len(sample),
        lead_times=leads,
        shelf_adjustment=args.shelf_adjustment,
        target_fill=TARGET,
        safety_grid=GRID,
        models=MODELS,
        seed=42,

        policy_version=POLICY_VERSION,

        perishable_policy='arrival_week_demand',
        nonperishable_policy='lead_time_demand',

        perishable_safety_stock='z * sigma',
        nonperishable_safety_stock='z * sigma * sqrt(L)',

        perishable_initialization=(
            'one week on hand plus L-1 scheduled deliveries'
        ),

        nonperishable_initialization=(
            'common lead-time initial stock'
        ),

        initial_lookback=INITIAL_LOOKBACK,
        initial_safety_multiplier=INITIAL_SAFETY_MULTIPLIER,

        inventory_consumption='FIFO',
        future_actual_demand_used=False,
        safety_multiplier_frozen_in_test=True,

        forecast_source='internal_traditional_benchmarks',
        safety_tuning='original_common_grid',
    )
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
            meta = dict(
                store_nbr=r.store_nbr,
                item_nbr=r.item_nbr,
                segment=r.segment,
                family=r.family,
                lead_time=lead,
                shelf_adjustment=args.shelf_adjustment,
                policy_version=POLICY_VERSION,
            )

            shelf_life = shelf_life_for_family(
                r.family,
                args.shelf_adjustment,
            )

            meta.update({
                'shelf_life_weeks': shelf_life,
                'is_perishable': shelf_life is not None,
                'replenishment_policy': (
                    'arrival_week_demand'
                    if shelf_life is not None
                    else 'lead_time_demand'
                ),
            })
            try:
                series = grouped.get_group(
                    (r.store_nbr, r.item_nbr)
                ).sort_values('wk')

                if not series.wk.diff().dropna().eq(
                    pd.Timedelta(days=7)
                ).all():
                    raise ValueError(
                        'Nonconsecutive weekly observations'
                    )

                cal, cal_traces = evaluate_calibration(
                    series,
                    lead_time=lead,
                    safety_grid=GRID,
                    target_fill=TARGET,
                    family=r.family,
                    shelf_life_adjustment=args.shelf_adjustment,
                )

                test, traces = evaluate_test(
                    series,
                    cal,
                    lead_time=lead,
                    family=r.family,
                    shelf_life_adjustment=args.shelf_adjustment,
                    initial_lookback=INITIAL_LOOKBACK,
                    initial_safety_multiplier=(
                        INITIAL_SAFETY_MULTIPLIER
                    ),
                )

                # Check that all models are evaluated fairly.
                for stage, table in [
                    ('calibration', cal),
                    ('test', test),
                ]:
                    if (
                        len(table) != len(MODELS)
                        or set(table.model) != set(MODELS)
                        or table.initial_stock.nunique() != 1
                        or table.initial_pipeline_units.nunique() != 1
                    ):
                        raise ValueError(
                            f'Incomplete or unequal {stage} comparison'
                        )

                    if shelf_life is not None:
                        expected_pipeline = (
                            table.initial_stock
                            * (lead - 1)
                        )

                        if not np.allclose(
                            table.initial_pipeline_units,
                            expected_pipeline,
                        ):
                            raise ValueError(
                                f'Incorrect {stage} initial pipeline'
                            )

                    elif not table.initial_pipeline_units.eq(0).all():
                        raise ValueError(
                            'Nonperishable initial pipeline must be empty'
                        )

                # Verify safety multipliers remain frozen.
                paired = cal[
                    ['model', 'safety_multiplier']
                ].merge(
                    test[['model', 'safety_multiplier']],
                    on='model',
                    suffixes=('_calib', '_test'),
                    validate='one_to_one',
                )

                if not np.allclose(
                    paired.safety_multiplier_calib,
                    paired.safety_multiplier_test,
                ):
                    raise ValueError(
                        'Safety multiplier changed during test'
                    )
                batch = []
                cal_batch = []

                for stage, table, stage_traces, destination in [
                    ('calibration', cal, cal_traces, cal_batch),
                    ('test', test, traces, batch),
                ]:

                    for row in table.to_dict('records'):

                        trace = stage_traces[row['model']]
                        valid = trace.loc[~trace.exclude_week]

                        if valid.empty:
                            raise ValueError(
                                f'No scored {stage} weeks'
                            )

                        if not np.allclose(
                            trace.starting_stock
                            + trace.received
                            - trace.fulfilled
                            - trace.spoiled_units,
                            trace.ending_stock,
                            atol=1e-8,
                            rtol=0,
                        ):
                            raise ValueError(
                                f'{stage} inventory conservation failed'
                            )

                        if not np.allclose(
                            trace.demand - trace.fulfilled,
                            trace.lost_units,
                            atol=1e-8,
                            rtol=0,
                        ):
                            raise ValueError(
                                f'{stage} demand conservation failed'
                            )

                        if not trace.replenishment_policy.eq(
                            meta['replenishment_policy']
                        ).all():
                            raise ValueError(
                                'Incorrect replenishment policy'
                            )

                        demand_units = float(valid.demand.sum())
                        fulfilled_units = float(valid.fulfilled.sum())
                        spoiled_units = float(valid.spoiled_units.sum())

                        destination.append(
                            row | meta | {
                                'demand_units': demand_units,
                                'fulfilled_units': fulfilled_units,

                                'spoilage_to_demand': (
                                    spoiled_units / demand_units
                                    if demand_units > 0
                                    else np.nan
                                ),

                                'service_defined': bool(
                                    np.isfinite(row['fill_rate'])
                                ),

                                'at_safety_grid_max': bool(
                                    np.isclose(
                                        row['safety_multiplier'],
                                        max(GRID),
                                    )
                                ),
                            }
                        )

                results.extend(batch)
                calibrations.extend(cal_batch)
            except Exception as exc:
                failures.append(meta | {'error': repr(exc)})
        if i % 20 == 0 or i == len(sample):
            print(f'{i}/{len(sample)} series; {len(results)} test rows; {len(failures)} failed scenarios', flush=True)
            pd.DataFrame(results).to_csv(out/'test_results.csv', index=False)
            pd.DataFrame(calibrations).to_csv(out/'calibration_results.csv', index=False)
            failure_columns = KEYS + [
                'segment',
                'family',
                'lead_time',
                'shelf_adjustment',
                'policy_version',
                'shelf_life_weeks',
                'is_perishable',
                'replenishment_policy',
                'error',
            ]

            pd.DataFrame(
                failures,
                columns=failure_columns,
            ).to_csv(
                out / 'failures.csv',
                index=False,
            )
    if not results:
        raise RuntimeError('No successful comparisons; inspect failures.csv')
    df = pd.DataFrame(results)
    cal_df = pd.DataFrame(calibrations)

    paired = calibration_test_diagnostics(
        cal_df,
        df,
    )

    paired.to_csv(
        out / 'calibration_test_comparison.csv',
        index=False,
    )

    diagnostic_groups = {
        'lead_time': [
            'lead_time',
        ],

        'segment': [
            'segment',
            'lead_time',
        ],

        'family': [
            'family',
            'lead_time',
        ],

        'model': [
            'model',
            'lead_time',
        ],

        'segment_model': [
            'segment',
            'model',
            'lead_time',
        ],

        'family_segment': [
            'family',
            'segment',
            'lead_time',
        ],
    }

    for name, dims in diagnostic_groups.items():

        robustness = summarize_calibration_robustness(
            paired,
            dims,
        )

        robustness.to_csv(
            out / f'calibration_robustness_{name}.csv',
            index=False,
        )

    safety_distribution = (
        cal_df.groupby([
            'segment',
            'lead_time',
            'model',
            'safety_multiplier',
        ])
        .size()
        .rename('cases')
        .reset_index()
    )

    safety_distribution['share'] = (
        safety_distribution['cases']
        / safety_distribution.groupby([
            'segment',
            'lead_time',
            'model',
        ])['cases'].transform('sum')
    )

    safety_distribution.to_csv(
        out / 'safety_multiplier_distribution.csv',
        index=False,
    )

    summary_groups = {
        'overall': [],

        'lead_time': [
            'lead_time',
        ],

        'segment': [
            'segment',
            'lead_time',
        ],

        'family': [
            'family',
            'lead_time',
        ],

        'family_segment': [
            'family',
            'segment',
            'lead_time',
        ],

        'perishable': [
            'is_perishable',
            'lead_time',
        ],

        'shelf_life': [
            'shelf_life_weeks',
            'lead_time',
        ],

        'policy': [
            'replenishment_policy',
            'lead_time',
        ],
    }

    for name, dims in summary_groups.items():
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
