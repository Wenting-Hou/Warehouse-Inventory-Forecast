"""Favorita inventory simulator: DSBA 6156 final project (Goncharov, Hou, Perry)."""
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import business as bz  # noqa: E402
import sim_core as sc  # noqa: E402

try:  # ZeroGPU Spaces refuse to start without at least one @spaces.GPU function; the app itself runs on CPU.
    import spaces

    @spaces.GPU
    def _zero_gpu_placeholder():
        return None
except ImportError:
    pass

FIG = Path(__file__).parent
DATA = Path(__file__).parent
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']
COLORS = {'lgbm_quantile': '#257de0', 'lgbm_median': '#f47230', 'ma4': '#00b894', 'croston': '#f2a600',
          'snaive': '#ee7fac', 'arima': '#008a17', 'ets': '#6a4ce2'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
                     'axes.titleweight': 'bold', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})
METHOD_CHOICES = [(v, k) for k, v in sc.METHODS.items()]
SERIES = sc.SERIES[sc.SERIES.in_results].copy()
SERIES['label'] = ('Store ' + SERIES.store_nbr.astype(str) + ', item ' + SERIES.item_nbr.astype(str)
                   + ' (' + SERIES.family.str.title() + ')')
SERIES['key'] = SERIES.store_nbr.astype(str) + '|' + SERIES.item_nbr.astype(str)


def families(segment):
    fams = sorted(SERIES[SERIES.segment.eq(segment)].family.unique())
    return gr.update(choices=['All families'] + [f.title() for f in fams], value='All families')


def series_choices(segment, family):
    d = SERIES[SERIES.segment.eq(segment)]
    if family and family != 'All families':
        d = d[d.family.eq(family.upper())]
    d = d.sort_values(['store_nbr', 'item_nbr'])
    choices = list(zip(d.label, d.key))
    return gr.update(choices=choices, value=choices[0][1] if choices else None)


def parse(key):
    s, i = key.split('|')
    return int(s), int(i)


def setting_control(method, key, L):
    if not key:
        return gr.update()
    store, item = parse(key)
    tuned, _ = sc.tuned_setting(store, item, int(L), method)
    if method == 'lgbm_quantile':
        return gr.update(choices=list(sc.QUANTILES), value=tuned, label='Quantile ordered up to (tuned value preset)')
    return gr.update(choices=list(sc.Z_GRID), value=tuned, label='Safety multiplier z (tuned value preset)')


def fmt_summary(s):
    lines = [
        f"### {s['method']}: {s['fill_rate']:.1%} fill rate, {s['weeks_of_cover']:.2f} weeks of stock",
        f"Segment **{s['segment']}**, family **{s['family'].title()}**"
        + (f", shelf life **{s['shelf_life']} week(s)**" if s['perishable'] else ', not perishable'),
        '',
        '| Demand | Sold | Lost sales | Spoiled | Ordered | Average stock |',
        '|---|---|---|---|---|---|',
        f"| {s['demand']:,.0f} | {s['demand'] - s['lost']:,.0f} | {s['lost']:,.0f} | {s['spoiled']:,.0f} | "
        f"{s['ordered']:,.0f} | {s['avg_stock']:,.1f} units |",
        '',
        f"Setting used: **{s['setting']:g}** (tuned for this segment and lead time: {s['tuned_setting']:g}"
        + ('' if s['tuned_feasible'] else ', which did not reach 95% in calibration') + ').'
        + (f" Cushion = z × {s['sigma_e']:.1f} units (RMSE of this method's calibration errors)."
           if s['sigma_e'] is not None else ' The quantile is the order-up-to level, no extra cushion.'),
        '',
        f"Test period: Feb 13 to Aug 7, 2017 ({s['scored_weeks']} scored weeks). Weeks flagged as stockouts or long "
        'dry spells are simulated but not scored.',
    ]
    return '\n'.join(lines)


def weekly_plot(out, s, color):
    wk = pd.to_datetime(out.wk)
    n = 3 if s['perishable'] else 2
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.6 * n + 0.4), sharex=True)
    ax = axes[0]
    ax.bar(wk, out.demand, width=5, color='#d9dee3', label='Demand')
    ax.plot(wk, out.fulfilled, color=color, marker='o', ms=4, lw=2, label='Sold')
    lost = out.lost_units > 0
    ax.scatter(wk[lost], out.demand[lost], color='#ec4647', marker='v', s=40, zorder=3, label='Weeks with lost sales')
    ax.set_title('Demand and sales')
    ax.set_ylabel('Units')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1.0), ncols=3, frameon=False, fontsize=9)
    ax = axes[1]
    ax.bar(wk, out.received, width=5, color=color, alpha=0.35, label='Delivery received')
    ax.plot(wk, out.available_stock, color=color, lw=2, label='Stock after delivery')
    ax.plot(wk, out.ending_stock, color=INK2, lw=1.5, ls='--', label='Stock at week end')
    ax.set_title('Stock and deliveries')
    ax.set_ylabel('Units')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1.0), ncols=3, frameon=False, fontsize=9)
    if s['perishable']:
        ax = axes[2]
        ax.bar(wk, out.spoiled_units, width=5, color='#8a5a00', label='Spoiled')
        ax.set_title('Spoiled units')
        ax.set_ylabel('Units')
    fig.tight_layout()
    plt.close(fig)
    return fig


def simulate_one(key, L, method, setting):
    if not key:
        return None, 'Pick a series first.'
    store, item = parse(key)
    out, s = sc.run(store, item, int(L), method, setting)
    fig = weekly_plot(out, s, COLORS[method])
    plt.close(fig)
    return fig, fmt_summary(s)


def compare(key, L):
    if not key:
        return None, None
    store, item = parse(key)
    rows = []
    for m in sc.METHODS:
        _, s = sc.run(store, item, int(L), m)
        rows.append({'Method': s['method'], 'Tuned setting': f"{s['setting']:g}",
                     'Fill rate': f"{s['fill_rate']:.1%}", 'Weeks of stock': round(s['weeks_of_cover'], 2),
                     'Lost sales': round(s['lost']), 'Spoiled': round(s['spoiled']), 'Ordered': round(s['ordered']),
                     '_m': m, '_cover': s['weeks_of_cover'], '_fill': s['fill_rate']})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    d = df.sort_values('_cover')
    bars = ax.barh(d.Method, d._cover, color=[COLORS[m] for m in d._m])
    for b, c, f in zip(bars, d._cover, d._fill):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f'  {c:.2f} wk  ({f:.0%} fill)', va='center',
                fontsize=9, color=INK)
    ax.set_xlabel('Average stock, in weeks of demand (test period)')
    ax.set_title('Stock held by each method at its tuned setting')
    ax.set_xlim(0, d._cover.max() * 1.45 if np.isfinite(d._cover.max()) else 1)
    fig.tight_layout()
    plt.close(fig)
    return fig, df.drop(columns=['_m', '_cover', '_fill'])


ABOUT = """
### The question

A grocery store orders every product every week. Order too little and customers leave empty-handed; order
too much and money sits on the shelf, or fresh food goes in the bin. The better the store can predict next
week's sales, the less extra stock it needs to keep the shelf full.

### What the app does

It takes real weekly sales of 3,000 products in Corporación Favorita stores (Ecuador) and replays
February to August 2017 week by week: a delivery arrives, customers buy (oldest stock first), anyone who
finds an empty shelf is lost, food past its shelf life is thrown out, and a new order is placed that
arrives when the supplier delivers. Every order uses only what was known that week.

- **Today's rule of thumb:** order enough to cover the average of the last 4 weeks, plus a safety buffer.
- **Smart forecast:** a machine learning model (LightGBM) trained on 2014 to 2016 sales, promotions,
  holidays, paydays and store traffic. It predicts not just the expected sales but how high they could
  go, and the store orders up to that level.

Both are tuned to the same fill target: the share of units customers wanted that were on the shelf,
counted over all items together (90%, 95% or 98%). Single items can come out above or below it. The settings were
chosen on August 2016 to February 2017 and then left alone for the replay, like a store would.

### For analysts

The **Analyst** tab shows all seven methods (MA-4, seasonal naive, Croston, ARIMA, ETS, LightGBM median
with an error-based buffer, LightGBM quantile), lets you change their settings, and links each number here
to the project's measures: "units on the shelf when wanted" is the unit fill rate, "days of stock" is average stock
divided by average daily sales, "thrown away" is spoiled units. Shelf lives are assumptions: 1 week for
bread, deli, prepared foods, seafood, meats and poultry, 2 for dairy, 3 for eggs. Weeks flagged as
chain-wide stockouts or long dry spells are replayed but not counted. Chain-level numbers are weighted to
the chain's mix of steady and irregular products.

DSBA 6156 Applied Machine Learning, UNC Charlotte, Fall 2026. Tim Goncharov, Wenting Hou, Wenya Perry.
"""

with gr.Blocks(title='Favorita inventory simulator') as demo:
    gr.HTML(f'<style>{bz.CSS}</style>')
    gr.Markdown('# How much stock does a store really need?\n'
                'Replays real grocery sales from Corporación Favorita (Ecuador, Feb to Aug 2017) week by week and '
                "compares today's rule of thumb with a machine learning forecast.")
    with gr.Tab('Store manager'):
        with gr.Row():
            m_store = gr.Dropdown(bz.STORE_CHOICES, value=45, label='Store')
            m_item = gr.Dropdown(bz.products_for(45), value=370042, label='Product', scale=2)
            m_lead = gr.Radio(list(bz.LEADS), value='1 week', label='Supplier delivers in')
            m_tgt = gr.Radio(list(bz.TARGETS), value='95%', label='Fill target: share of units on the shelf, all items together')
        m_head = gr.HTML()
        m_cards = gr.HTML()
        m_cal = gr.Plot(show_label=False)
        m_stock = gr.Plot(show_label=False)
    with gr.Tab('Leadership'):
        with gr.Row():
            l_state = gr.Dropdown(bz.STATES, value='All of Ecuador', label='Region')
            l_fam = gr.Dropdown(bz.FAMILIES, value='All products', label='Products')
            l_lead = gr.Radio(list(bz.LEADS), value='1 week', label='Supplier delivers in')
            l_tgt = gr.Radio(list(bz.TARGETS), value='95%', label='Fill target: share of units on the shelf, all items together')
            l_sales = gr.Textbox(label='Optional: weekly sales of these products ($)', placeholder='e.g. 2500000')
        l_html = gr.HTML()
        with gr.Row():
            l_cost = gr.Plot(show_label=False)
            l_fam_plot = gr.Plot(show_label=False)
    with gr.Tab('Analyst'):
        with gr.Row():
            seg = gr.Dropdown([s.title() for s in SEGMENTS], value='Smooth', label='Demand segment')
            fam = gr.Dropdown(['All families'], value='All families', label='Product family')
            ser = gr.Dropdown([], label='Store and item', scale=2)
            lead = gr.Radio([1, 2, 3, 4], value=1, label='Lead time L (weeks)')
        with gr.Tab('Simulate'):
            with gr.Row():
                meth = gr.Dropdown(METHOD_CHOICES, value='lgbm_quantile', label='Forecasting method')
                sett = gr.Dropdown(list(sc.QUANTILES), value=0.9, label='Setting')
                run_btn = gr.Button('Run simulation', variant='primary')
            summary = gr.Markdown()
            plot = gr.Plot()
        with gr.Tab('Compare methods'):
            cmp_btn = gr.Button('Compare all seven methods on this item', variant='primary')
            cmp_plot = gr.Plot()
            cmp_table = gr.Dataframe(interactive=False)
        with gr.Tab('Project results'):
            gr.Markdown('### Results on all 3,000 series (test period, weighted to the population)')
            for f, cap in [('fig4_inventory_tradeoff.png', 'Stock needed to reach 95% fill, by lead time'),
                           ('fig2_wape_by_horizon.png', 'Forecast error by horizon (validation)'),
                           ('fig5_perishable_spoilage.png', 'Perishables: spoilage at 95% fill'),
                           ('fig6_earthquake.png', 'April 2016 earthquake: forecast error'),
                           ('fig3_quantile_coverage.png', 'LightGBM quantile calibration'),
                           ('fig1_segments.png', 'Demand segments')]:
                gr.Image(str(FIG / f), label=cap, show_label=True, interactive=False)
    with gr.Tab('How it works'):
        gr.Markdown(ABOUT)

    m_inputs = [m_store, m_item, m_lead, m_tgt]
    m_outputs = [m_head, m_cards, m_cal, m_stock]
    m_store.change(lambda s: gr.update(choices=bz.products_for(s), value=bz.products_for(s)[0][1]), m_store, m_item)
    for comp in (m_item, m_lead, m_tgt):
        comp.change(bz.manager_view, m_inputs, m_outputs)
    l_inputs = [l_state, l_fam, l_lead, l_tgt, l_sales]
    l_outputs = [l_html, l_cost, l_fam_plot]
    for comp in (l_state, l_fam, l_lead, l_tgt):
        comp.change(bz.leadership_view, l_inputs, l_outputs)
    l_sales.submit(bz.leadership_view, l_inputs, l_outputs)
    l_sales.blur(bz.leadership_view, l_inputs, l_outputs)

    seg.change(lambda s: families(s.lower()), seg, fam).then(
        lambda s, f: series_choices(s.lower(), f), [seg, fam], ser)
    fam.change(lambda s, f: series_choices(s.lower(), f), [seg, fam], ser)
    for comp in (ser, lead, meth):
        comp.change(setting_control, [meth, ser, lead], sett)
    run_btn.click(simulate_one, [ser, lead, meth, sett], [plot, summary])
    cmp_btn.click(compare, [ser, lead], [cmp_plot, cmp_table])
    demo.load(bz.manager_view, m_inputs, m_outputs).then(
        bz.leadership_view, l_inputs, l_outputs).then(
        lambda: families('smooth'), None, fam).then(
        lambda: series_choices('smooth', 'All families'), None, ser).then(
        setting_control, [meth, ser, lead], sett).then(
        simulate_one, [ser, lead, meth, sett], [plot, summary])

if __name__ == '__main__':
    demo.launch(ssr_mode=False)
