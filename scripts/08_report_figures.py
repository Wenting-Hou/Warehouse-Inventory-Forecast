"""Figures for the final report and slides. Run from the repo root after scripts 06 and 07.

python scripts/08_report_figures.py   ->  outputs/report_figures/*.png (+ the numbers behind each, as CSV)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/report_figures'
OUT.mkdir(parents=True, exist_ok=True)
POP = {'smooth': 0.861, 'erratic': 0.084, 'intermittent': 0.032, 'lumpy': 0.023}
SEGS = ['smooth', 'erratic', 'intermittent', 'lumpy']
# Fixed categorical order (validated palette, light mode). Identity also carried by markers and direct labels.
STYLE = {
    'lgbm_quantile': ('LightGBM quantile', '#257de0', 'o'),
    'lgbm_median': ('LightGBM median', '#f47230', 's'),
    'ma4': ('MA-4', '#00b894', '^'),
    'croston': ('Croston', '#f2a600', 'D'),
    'snaive': ('Seasonal naive', '#ee7fac', 'v'),
    'arima': ('ARIMA', '#008a17', 'P'),
    'ets': ('ETS', '#6a4ce2', 'X'),
}
SEG_COLORS = dict(zip(SEGS, ['#257de0', '#f47230', '#00b894', '#f2a600']))
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.titlesize': 13,
    'axes.titlecolor': INK, 'axes.titlelocation': 'left', 'legend.frameon': False, 'savefig.dpi': 200,
    'savefig.bbox': 'tight', 'lines.linewidth': 2,
})


def pct(ax, axis='y', decimals=0):
    from matplotlib.ticker import PercentFormatter
    (ax.yaxis if axis == 'y' else ax.xaxis).set_major_formatter(PercentFormatter(1, decimals=decimals))


def label_ends(ax, x, series, fmt):
    """Direct labels at the right end of each line, nudged apart so they never overlap."""
    ends = sorted(((ys[-1], name, color) for name, (ys, color) in series.items()), key=lambda t: t[0])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    placed = []
    for y, name, color in ends:
        yy = max(y, placed[-1] + gap) if placed else y
        placed.append(yy)
        ax.annotate(f'{name}  {fmt(y)}', (x[-1], y), xytext=(x[-1] + 0.12, yy), color=INK, fontsize=10,
                    va='center', annotation_clip=False)


def fig_segments():
    """RQ1: ADI vs CV2 for the 3,000 sample, training weeks only, with the Syntetos-Boylan cutoffs."""
    p = pd.read_parquet(ROOT / 'data/processed/panel',
                        columns=['store_nbr', 'item_nbr', 'wk', 'units', 'split', 'exclude_week'])
    s = pd.read_csv(ROOT / 'data/processed/chosen_series_3000.csv')
    p = p.merge(s, on=['store_nbr', 'item_nbr'])
    p = p[p.split.ne('calib') & p.split.ne('test') & ~p.exclude_week.fillna(False).astype(bool)]
    rows = []
    for (st, it, seg), g in p.groupby(['store_nbr', 'item_nbr', 'segment']):
        pos = g.units[g.units > 0]
        if len(pos) < 2:
            continue
        rows.append(dict(segment=seg, adi=len(g) / len(pos), cv2=(pos.std() / pos.mean()) ** 2))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'fig1_segments.csv', index=False)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for seg in SEGS:
        g = d[d.segment.eq(seg)]
        ax.scatter(g.adi, g.cv2, s=10, color=SEG_COLORS[seg], alpha=.55, linewidths=0,
                   label=f'{seg.title()} ({POP[seg]:.1%} of all series)')
    ax.axvline(1.32, color=INK2, lw=1, ls='--')
    ax.axhline(0.49, color=INK2, lw=1, ls='--')
    ax.set_xscale('log')
    ax.set_yscale('log')
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([1, 1.32, 2, 3, 4, 6]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(['1', '1.32', '2', '3', '4', '6'])
    ax.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.49, 1, 3, 10, 30]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(['0.03', '0.1', '0.49', '1', '3', '10', '30'])
    ax.set(xlabel='ADI: average weeks between sales (log)', ylabel='CV² of sale sizes (log)')
    ax.set_title('Four demand segments (3,000-series sample, 750 each)')
    for txt, x, y in [('smooth', 1.02, 0.03), ('erratic', 1.02, 3), ('intermittent', 3, 0.03), ('lumpy', 3, 3)]:
        ax.text(x, y, txt, color=INK2, fontsize=10, style='italic')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), markerscale=2.5)
    fig.savefig(OUT / 'fig1_segments.png')
    plt.close(fig)


def fig_accuracy():
    """RQ2: population-weighted WAPE by horizon, validation folds, earthquake weeks excluded."""
    b = pd.read_csv(ROOT / 'outputs/RQ2/benchmarks_revised/benchmark_results_v2.csv')
    v = pd.read_csv(ROOT / 'outputs/RQ2/lightgbm_quantile/full/validation_metrics.csv')
    v = v[v.variant.eq('with_ratios') & v.quantile_level.isin([0, 0.5])]
    v['method'] = np.where(v.quantile_level.eq(0.5), 'lgbm_median', 'lgbm_point')
    a = pd.read_csv(ROOT / 'outputs/RQ2/arima_ets/arima_ets_results.csv')
    d = pd.concat([b[['segment', 'horizon', 'method', 'WAPE', 'relative_bias']],
                   v[['segment', 'horizon', 'method', 'WAPE', 'relative_bias']],
                   a[['segment', 'horizon', 'method', 'WAPE', 'relative_bias']]])
    d['w'] = d.segment.map(POP)
    pw = d.groupby(['method', 'horizon']).apply(
        lambda g: pd.Series({'WAPE': np.average(g.WAPE, weights=g.w),
                             'relative_bias': np.average(g.relative_bias, weights=g.w)}),
        include_groups=False).reset_index()
    pw.to_csv(OUT / 'fig2_wape_popweighted.csv', index=False)
    d.pivot_table(index=['segment', 'horizon'], columns='method', values='WAPE').round(4) \
        .to_csv(OUT / 'table_wape_by_segment.csv')
    fig, ax = plt.subplots(figsize=(8, 5.2))
    series = {}
    for m in ['lgbm_median', 'arima', 'ets', 'ma4', 'croston', 'snaive']:
        name, color, mk = STYLE[m]
        g = pw[pw.method.eq(m)].sort_values('horizon')
        ax.plot(g.horizon, g.WAPE, color=color, marker=mk, ms=8)
        series[name] = (g.WAPE.to_numpy(), color)
    g = pw[pw.method.eq('lgbm_point')].sort_values('horizon')
    ax.plot(g.horizon, g.WAPE, color=INK2, ls=':', marker='x', ms=7, lw=1.5)
    series['LightGBM squared-error'] = (g.WAPE.to_numpy(), INK2)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.8, 4.2)
    ax.set_ylim(0.15, 0.48)
    pct(ax)
    ax.set(xlabel='Forecast horizon: total of the next h weeks', ylabel='WAPE (lower is better)')
    ax.set_title('Forecast error by horizon, weighted to the population')
    label_ends(ax, [1, 2, 3, 4], series, lambda y: f'{y:.1%}')
    fig.savefig(OUT / 'fig2_wape_by_horizon.png')
    plt.close(fig)


def fig_coverage():
    """RQ2: LightGBM quantile calibration, nominal vs observed coverage, by segment (h = 1 to 4 pooled)."""
    v = pd.read_csv(ROOT / 'outputs/RQ2/lightgbm_quantile/full/validation_metrics.csv')
    v = v[v.variant.eq('with_ratios') & v.quantile_level.gt(0)]
    c = v.groupby(['segment', 'quantile_level']).apply(
        lambda g: np.average(g.coverage, weights=g.n_obs), include_groups=False).rename('coverage').reset_index()
    c.to_csv(OUT / 'fig3_coverage.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.plot([0.45, 1], [0.45, 1], color=INK2, lw=1, ls='--')
    ax.text(0.52, 0.47, 'perfect calibration', color=INK2, fontsize=9, rotation=38)
    for seg, mk in zip(SEGS, 'os^D'):
        g = c[c.segment.eq(seg)]
        ax.plot(g.quantile_level, g.coverage, color=SEG_COLORS[seg], marker=mk, ms=8, label=seg.title())
    ax.set(xlabel='Quantile asked for', ylabel='Share of weeks actual demand was at or below it',
           xlim=(0.45, 1.01), ylim=(0.45, 1.01))
    pct(ax)
    pct(ax, 'x')
    ax.set_title('LightGBM quantiles are well calibrated')
    ax.legend(loc='upper left')
    fig.savefig(OUT / 'fig3_quantile_coverage.png')
    plt.close(fig)


def fig_inventory():
    """RQ3: stock needed for ~95% fill in the test period, population weighted."""
    pw = pd.read_csv(ROOT / 'outputs/RQ3/final/test_population_weighted.csv')
    pw.to_csv(OUT / 'fig4_cover_popweighted.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={'width_ratios': [1.35, 1]})
    ax = axes[0]
    series = {}
    for m, (name, color, mk) in STYLE.items():
        g = pw[pw.method.eq(m)].sort_values('lead_time')
        ax.plot(g.lead_time, g.weeks_of_cover, color=color, marker=mk, ms=8)
        series[name] = (g.weeks_of_cover.to_numpy(), color)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.8, 4.2)
    ax.set_ylim(0, 5.4)
    ax.set(xlabel='Supplier lead time L (weeks)', ylabel='Average stock, in weeks of demand')
    ax.set_title('Stock needed to reach the 95% fill target (test)')
    label_ends(ax, [1, 2, 3, 4], series, lambda y: f'{y:.2f}')
    ax = axes[1]
    piv = pw.pivot_table(index='method', columns='lead_time', values='fill_rate').reindex(list(STYLE))
    x = np.arange(4)
    width = 0.11
    for i, m in enumerate(STYLE):
        name, color, _ = STYLE[m]
        ax.bar(x + (i - 3) * (width + 0.005), piv.loc[m], width, color=color, label=name)
    ax.axhline(0.95, color=INK, lw=1, ls='--')
    ax.text(-0.45, 0.9503, 'target', fontsize=9, color=INK)
    ax.set_ylim(0.93, 0.965)
    ax.set_xticks(x, [f'L = {L}' for L in range(1, 5)])
    pct(ax, decimals=1)
    ax.set(ylabel='Unit fill rate (test)')
    ax.set_title('Every method reaches about 95% fill')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_inventory_tradeoff.png')
    plt.close(fig)


def fig_perishable():
    """RQ3: perishables, spoiled units as a share of demand at L = 1 and L = 4."""
    t = pd.read_csv(ROOT / 'outputs/RQ3/final/test_chosen_per_series.csv')
    t = t[t.perishable & t.lead_time.isin([1, 4])]
    seg = t.groupby(['lead_time', 'method', 'segment'])[['spoiled', 'demand']].sum().reset_index()
    seg['rate'] = seg.spoiled / seg.demand
    seg['w'] = seg.segment.map(POP)
    p = seg.groupby(['lead_time', 'method']).apply(
        lambda g: np.average(g.rate, weights=g.w), include_groups=False).rename('spoilage_rate').reset_index()
    p.to_csv(OUT / 'fig5_perishable.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 5.6))
    order = list(STYLE)
    y = np.arange(len(order))
    for j, (L, hatch) in enumerate([(1, None), (4, '//')]):
        g = p[p.lead_time.eq(L)].set_index('method').reindex(order)
        bars = ax.barh(y + (j - 0.5) * 0.38, g.spoilage_rate, 0.36,
                       color=[STYLE[m][1] for m in order], hatch=hatch, edgecolor='white', linewidth=2)
        for b, val in zip(bars, g.spoilage_rate):
            ax.text(b.get_width() + 0.02, b.get_y() + b.get_height() / 2, f'{val:.0%}  (L={L})',
                    va='center', fontsize=9, color=INK)
    ax.set_yticks(y, [STYLE[m][0] for m in order])
    ax.invert_yaxis()
    pct(ax, 'x')
    ax.set_xlim(0, max(0.6, p.spoilage_rate.max() * 1.35))
    ax.set(xlabel='Spoiled units as a share of demand (test, perishable families, population-weighted)')
    ax.set_title('Perishables: spoilage at 95% fill, L = 1 (solid) and L = 4 (hatched)')
    fig.savefig(OUT / 'fig5_perishable_spoilage.png')
    plt.close(fig)


def fig_quake():
    """RQ4: WAPE at h = 1, normal vs earthquake weeks, and the hardest-hit provinces."""
    o = pd.read_csv(ROOT / 'outputs/RQ4/wape_by_period_horizon_popweighted.csv')
    r = pd.read_csv(ROOT / 'outputs/RQ4/wape_quake_by_region.csv')
    o, r = o[o.horizon.eq(1)], r[r.horizon.eq(1)]
    order = ['lgbm_median', 'arima', 'ets', 'ma4', 'croston', 'snaive']
    groups = [('Normal weeks', o[o.period.eq('normal')]), ('Earthquake weeks', o[o.period.eq('earthquake')]),
              ('Quake weeks,\nrest of Ecuador', r[r.region.eq('rest of Ecuador')]),
              ('Quake weeks,\nManabi and Esmeraldas', r[r.region.eq('Manabi and Esmeraldas')])]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(groups))
    width = 0.13
    for i, m in enumerate(order):
        name, color, _ = STYLE[m]
        vals = [g.set_index('method').WAPE.get(m) for _, g in groups]
        bars = ax.bar(x + (i - 2.5) * (width + 0.005), vals, width, color=color, label=name)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.008, f'{val:.0%}', ha='center', fontsize=7, color=INK)
    ax.set_xticks(x, [g for g, _ in groups])
    pct(ax)
    ax.set(ylabel='WAPE, next-week forecast')
    ax.set_title('Earthquake: every method gets worse, LightGBM stays most accurate')
    ax.legend(loc='upper left', ncols=6, fontsize=9)
    ax.set_ylim(0, 0.78)
    pd.concat([g.assign(group=n.replace('\n', ' ')) for n, g in groups]).to_csv(OUT / 'fig6_quake.csv', index=False)
    fig.savefig(OUT / 'fig6_earthquake.png')
    plt.close(fig)


if __name__ == '__main__':
    for f in (fig_segments, fig_accuracy, fig_coverage, fig_inventory, fig_perishable, fig_quake):
        f()
        print('done', f.__name__, flush=True)
    sys.exit(0)
