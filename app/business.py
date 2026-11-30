"""Plain-language views for store managers and leadership. Same simulator and results as the analyst view."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import sim_core as sc

HERE = Path(__file__).parent
TODAY, SMART = 'ma4', 'lgbm_quantile'
NAMES = {TODAY: "Today's rule of thumb", SMART: 'Smart forecast'}
C_TODAY, C_SMART = '#8a94a0', '#257de0'
WEEK_COLORS = {'ok': '#2e9e5b', 'out': '#e0473f', 'waste': '#b7791f', 'skip': '#d9dee3'}
POP = {'smooth': 0.861, 'erratic': 0.084, 'intermittent': 0.032, 'lumpy': 0.023}
TARGETS = {'90 of 100 customers': 0.90, '95 of 100 customers': 0.95, '98 of 100 customers': 0.98}
LEADS = {'1 week': 1, '2 weeks': 2, '3 weeks': 3, '4 weeks': 4}

def nice(family):
    return family.title().replace(' Ii', ' II')


def days_txt(x):
    return f'{x:.1f}' if x < 10 else f'{x:.0f}'


MIN_ITEMS = 5
_fs = pd.read_csv(HERE / 'family_segment_counts.csv')
FAMSEG = {f: dict(zip(g.segment, g.n)) for f, g in _fs.groupby('family')}
CHAIN = pd.read_parquet(HERE / 'chain_results.parquet')
SERIES = sc.SERIES[sc.SERIES.in_results].copy()
SERIES['product'] = SERIES.family.map(lambda f: f.title().replace(' Ii', ' II')) + ' #' + SERIES.item_nbr.astype(str)
STORES = SERIES.drop_duplicates('store_nbr').sort_values('store_nbr')
STORE_CHOICES = [(f'Store {r.store_nbr}, {r.city}', int(r.store_nbr)) for r in STORES.itertuples()]
STATES = ['All of Ecuador'] + sorted(CHAIN.state.unique())
FAMILIES = ['All products'] + sorted(nice(f) for f in CHAIN.family.unique())


def products_for(store):
    d = SERIES[SERIES.store_nbr.eq(int(store))].sort_values(['family', 'item_nbr'])
    return [(r.product, int(r.item_nbr)) for r in d.itertuples()]


def _card(title, today, smart, note='', good_if_lower=False):
    return (f'<div class="kc"><div class="kt">{title}</div>'
            f'<div class="kr"><span class="kl">Today</span><span class="kv kvt">{today}</span></div>'
            f'<div class="kr"><span class="kl">Smart</span><span class="kv kvs">{smart}</span></div>'
            f'<div class="kn">{note}</div></div>')


CSS = """
.kgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:6px 0 4px}
.kc,.big,.lead{color:#1b2631 !important}
.kc *,.big *,.lead *{color:#1b2631 !important}
.kc{background:#ffffff !important;border:1px solid #dfe5ea;border-radius:12px;padding:14px 16px}
.kc .kt,.kc .kl,.kc .kn,.big .bigl{color:#4a5560 !important}
.kt{font-size:13px;margin-bottom:8px;font-weight:600}
.kr{display:flex;justify-content:space-between;align-items:baseline;margin:2px 0}
.kl{font-size:13px}.kv{font-size:24px;font-weight:700}
.kc .kvt{color:#6b7580 !important}.kc .kvs{color:#1d5fb8 !important}
.kn{font-size:12px;margin-top:6px}
.big{background:#ffffff !important;border:1px solid #dfe5ea;border-radius:12px;padding:16px}
.big .bign{font-size:34px;font-weight:800;color:#1d5fb8 !important;line-height:1.1}
.bigl{font-size:14px;margin-top:6px}
.lead{background:#eef5fd !important;border-radius:12px;padding:14px 18px;font-size:16px;line-height:1.5}
"""


def _week_status(out):
    st = []
    for r in out.itertuples():
        if r.exclude_week:
            st.append('skip')
        elif r.lost_units > 0:
            st.append('out')
        elif r.spoiled_units > 0:
            st.append('waste')
        else:
            st.append('ok')
    return st


def _days(summary):
    return summary['weeks_of_cover'] * 7


def manager_view(store, item, lead_label, target_label):
    if store is None or item is None:
        return '', '', None, None
    store, item, L, tgt = int(store), int(item), LEADS[lead_label], TARGETS[target_label]
    out_t, s_t = sc.run(store, item, L, TODAY, target=tgt)
    out_s, s_s = sc.run(store, item, L, SMART, target=tgt)
    perish = s_s['perishable']
    d_t, d_s = _days(s_t), _days(s_s)
    served_t, served_s = s_t['fill_rate'] * 100, s_s['fill_rate'] * 100
    # One-sentence story.
    parts = [f"With the smart forecast, <b>{served_s:.0f} of 100 customers</b> found this item on the shelf "
             f"(today's rule: {served_t:.0f})"]
    if np.isfinite(d_t) and d_t > 0:
        change = 1 - d_s / d_t
        word = 'less' if change >= 0 else 'more'
        parts.append(f"while the shelf held <b>{days_txt(d_s)} days of stock instead of {days_txt(d_t)}</b> "
                     f"({abs(change):.0%} {word})")
    sent = ', '.join(parts) + '.'
    if perish and (s_t['spoiled'] + s_s['spoiled']) > 0:
        diff = s_t['spoiled'] - s_s['spoiled']
        sent += (f" <b>{abs(diff):,.0f} {'fewer' if diff >= 0 else 'more'} units thrown away</b> over the 26 weeks.")
    next_order = out_s.order_qty.iloc[-1]
    sent += (f"<br><br>Smart forecast's order this week: <b>{next_order:,.0f} units</b>, arriving in "
             f"{L} week{'s' if L > 1 else ''}.")
    life = f"keeps {s_s['shelf_life']} week{'s' if s_s['shelf_life'] > 1 else ''}" if perish else "does not spoil"
    head = (f'<div class="lead"><b>{nice(s_s["family"])} #{item}</b> at store {store} '
            f'({s_s["segment"]} demand, {life}). Feb to Aug 2017, replayed week by week.<br><br>{sent}</div>')
    cards = '<div class="kgrid">' + ''.join([
        _card('Customers who found it (of 100)', f'{served_t:.0f}', f'{served_s:.0f}'),
        _card('Days of stock on the shelf', f'{d_t:.1f}', f'{d_s:.1f}', 'average over 26 weeks'),
        _card('Customers turned away (units)', f"{s_t['lost']:,.0f}", f"{s_s['lost']:,.0f}"),
        _card('Thrown away (units)', f"{s_t['spoiled']:,.0f}", f"{s_s['spoiled']:,.0f}",
              '' if perish else 'not a perishable item'),
    ]) + '</div>'
    return head, cards, _calendar(out_t, out_s), _stock_chart(out_t, out_s, s_t, s_s)


def _calendar(out_t, out_s):
    fig, ax = plt.subplots(figsize=(11, 2.3))
    for row, (out, name) in enumerate([(out_s, NAMES[SMART]), (out_t, NAMES[TODAY])]):
        for i, st in enumerate(_week_status(out)):
            ax.add_patch(plt.Rectangle((i, row), 0.88, 0.8, color=WEEK_COLORS[st]))
        ax.text(-0.4, row + 0.4, name, ha='right', va='center', fontsize=10, color='#1b2631')
    wk = pd.to_datetime(out_t.wk)
    for i, w in enumerate(wk):
        if w.day <= 7:
            ax.text(i + 0.44, -0.25, w.strftime('%b'), ha='center', va='top', fontsize=9, color='#5b6770')
    ax.set_xlim(-0.2, len(wk))
    ax.set_ylim(-0.7, 1.9)
    ax.axis('off')
    ax.set_title('Each week on the shelf', loc='left', fontweight='bold', fontsize=11)
    ax.legend(handles=[Patch(color=WEEK_COLORS['ok'], label='In stock all week'),
                       Patch(color=WEEK_COLORS['out'], label='Ran out, customers turned away'),
                       Patch(color=WEEK_COLORS['waste'], label='Some food thrown away'),
                       Patch(color=WEEK_COLORS['skip'], label='Not counted (supply problem)')],
              loc='upper center', bbox_to_anchor=(0.5, -0.05), ncols=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.85, bottom=0.25)
    plt.close(fig)
    return fig


def _stock_chart(out_t, out_s, s_t, s_s):
    wk = pd.to_datetime(out_t.wk)
    daily = s_s['demand'] / max(s_s['scored_weeks'], 1) / 7
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(wk, out_t.average_week_stock / max(daily, 1e-9), color=C_TODAY, lw=2, label=NAMES[TODAY])
    ax.plot(wk, out_s.average_week_stock / max(daily, 1e-9), color=C_SMART, lw=2.5, label=NAMES[SMART])
    ax.set_ylabel('Days of stock')
    ax.set_title('How much is sitting on the shelf', loc='left', fontweight='bold', fontsize=11)
    ax.grid(color='#e6e6e6')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc='upper left', ncols=2)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    plt.close(fig)
    return fig


def _weighted(df, family=None):
    """Pooled within each demand segment, then weighted by the real mix of segments.

    All products: the chain's segment mix (86/8/3/2%, as in the report). One family: that family's own mix,
    counted from all 57,576 series, and a segment needs at least MIN_ITEMS sample items to count, so a couple
    of items cannot swing a family's number.
    """
    if df.empty:
        return None
    n_items = df.groupby('segment')[['store_nbr', 'item_nbr']].apply(lambda g: len(g.drop_duplicates()))
    seg = df.groupby('segment')[['demand', 'fulfilled', 'lost', 'spoiled', 'stock_weeks', 'scored_weeks']].sum()
    if family is not None:
        seg = seg[n_items.reindex(seg.index).fillna(0) >= MIN_ITEMS]
        if seg.empty:
            return None
        mix = FAMSEG.get(family, {})
        w = seg.index.map(lambda x: mix.get(x, 0)).to_numpy(float)
    else:
        w = seg.index.map(POP).to_numpy(float)
    if w.sum() == 0:
        return None
    seg['fill'] = seg.fulfilled / seg.demand
    seg['days'] = 7 * (seg.stock_weeks / seg.scored_weeks) / (seg.demand / seg.scored_weeks)
    seg['waste'] = seg.spoiled / seg.demand
    w = w / w.sum()
    return {k: float(np.nansum(seg[k].to_numpy() * w)) for k in ('fill', 'days', 'waste')}




def leadership_view(state, family, lead_label, target_label, weekly_sales):
    L, tgt = LEADS[lead_label], TARGETS[target_label]
    d = CHAIN[CHAIN.lead_time.eq(L)]
    if state != 'All of Ecuador':
        d = d[d.state.eq(state)]
    if family != 'All products':
        d = d[d.family.eq(family.upper())]
    if d.empty:
        return '<div class="lead">No sample items match this choice.</div>', None, None
    fam_key = None if family == 'All products' else family.upper()
    cur = {m: _weighted(d[d.method.eq(m) & np.isclose(d.target, tgt)], fam_key) for m in (TODAY, SMART)}
    if cur[TODAY] is None or cur[SMART] is None:
        return '<div class="lead">Too few sample items for this choice. Try a wider region or all products.</div>', None, None
    per = d[d.perishable]
    waste = {m: _weighted(per[per.method.eq(m) & np.isclose(per.target, tgt)], fam_key) for m in (TODAY, SMART)}
    freed = 1 - cur[SMART]['days'] / cur[TODAY]['days']
    n_items = d[['store_nbr', 'item_nbr']].drop_duplicates().shape[0]
    blocks = [
        ('Stock freed up', f'{freed:.0%}',
         f"Shelves hold {cur[SMART]['days']:.1f} days of sales instead of {cur[TODAY]['days']:.1f}"),
        ('Customers who find their item', f"{cur[SMART]['fill'] * 100:.0f} of 100",
         f"Today's rule: {cur[TODAY]['fill'] * 100:.0f} of 100. Service stays at the promise."),
    ]
    if waste[TODAY] and waste[SMART] and waste[TODAY]['waste'] > 0:
        cut = 1 - waste[SMART]['waste'] / waste[TODAY]['waste']
        blocks.append(('Fresh food thrown away', f'{abs(cut):.0%} {"less" if cut >= 0 else "more"}',
                       f"{waste[SMART]['waste']:.0%} of fresh-food sales instead of {waste[TODAY]['waste']:.0%}"))
    try:
        sales = float(weekly_sales) if weekly_sales not in (None, '') else 0.0
    except ValueError:
        sales = 0.0
    if sales > 0:
        value = (cur[TODAY]['days'] - cur[SMART]['days']) / 7 * sales
        blocks.append(('Cash freed from shelves', f'${value:,.0f}',
                       f'One-time, based on your ${sales:,.0f} of weekly sales (your figure, not from the data)'))
    html = '<div class="kgrid">' + ''.join(
        f'<div class="big"><div class="bigl"><b>{t}</b></div><div class="bign">{n}</div><div class="bigl">{x}</div></div>'
        for t, n, x in blocks) + '</div>'
    html += (f'<p style="font-size:12px;opacity:.8">Based on {n_items:,} sample items replayed over Feb to Aug 2017, '
             'weighted to the real mix of steady and irregular products' + (' in this family' if fam_key else ' across the chain') + '. Supplier delivers '
             f'{L} week{"s" if L > 1 else ""} after ordering. "Today\'s rule of thumb" orders the last 4 weeks\' '
             'average plus a safety buffer; the "smart forecast" orders up to a machine learning forecast of demand.</p>')
    return html, _cost_of_service(d, fam_key), _by_family(d, tgt)


def _cost_of_service(d, fam_key=None):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m, c in ((TODAY, C_TODAY), (SMART, C_SMART)):
        xs, ys = [], []
        for tgt in (0.90, 0.95, 0.98):
            r = _weighted(d[d.method.eq(m) & np.isclose(d.target, tgt)], fam_key)
            if r is None:
                continue
            xs.append(r['fill'] * 100)
            ys.append(r['days'])
        ax.plot(xs, ys, color=c, marker='o', lw=2.5, ms=8, label=NAMES[m])
        ax.annotate(f'{ys[-1]:.1f} days', (xs[-1], ys[-1]), textcoords='offset points', xytext=(6, 0),
                    fontsize=9, color=c, va='center')
    ax.set_xlabel('Customers who find their item (of 100)')
    ax.set_ylabel('Days of stock on shelves')
    ax.set_title('The price of better service', loc='left', fontweight='bold', fontsize=11)
    ax.grid(color='#e6e6e6')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc='upper left')
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    plt.close(fig)
    return fig


def _by_family(d, tgt):
    rows = []
    for fam, g in d[np.isclose(d.target, tgt)].groupby('family'):
        t, s = _weighted(g[g.method.eq(TODAY)], fam), _weighted(g[g.method.eq(SMART)], fam)
        if t and s and np.isfinite(t['days']) and np.isfinite(s['days']) and t['days'] > 0:
            rows.append((nice(fam), t['days'], s['days'], 1 - s['days'] / t['days'], t['fill'] * 100, s['fill'] * 100))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=['family', 'today', 'smart', 'freed', 'fill_t', 'fill_s']).sort_values('freed')
    # Blue: less stock. Amber: more stock, but it buys at least 1 more customer in 100. Red: more stock, no better service.
    colors = [C_SMART if r.freed >= 0 else ('#f2a600' if round(r.fill_s) > round(r.fill_t) else '#e0473f')
              for r in df.itertuples()]
    fig, ax = plt.subplots(figsize=(7.4, max(2.8, 0.36 * len(df) + 1.4)))
    bars = ax.barh(df.family, df.freed * 100, color=colors)
    for b, r in zip(bars, df.itertuples()):
        ax.text(max(b.get_width(), 0) + 1, b.get_y() + b.get_height() / 2,
                f' {r.freed:.0%} stock ({days_txt(r.today)} → {days_txt(r.smart)} days), '
                f'served {r.fill_t:.0f} → {r.fill_s:.0f} of 100',
                va='center', fontsize=7.5, ha='left', color='#1b2631')
    ax.axvline(0, color='#5b6770', lw=1)
    ax.set_xlabel('Stock freed with the smart forecast (%)')
    ax.set_title('Where the savings are', loc='left', fontweight='bold', fontsize=11)
    ax.set_xlim(min(-5, df.freed.min() * 100 - 5), max(60, df.freed.max() * 100) + 75)
    ax.legend(handles=[Patch(color=C_SMART, label='Less stock'),
                       Patch(color='#f2a600', label='More stock, but more customers served'),
                       Patch(color='#e0473f', label='More stock, same service')],
              loc='upper center', bbox_to_anchor=(0.45, -0.12), ncols=3, frameon=False, fontsize=8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    plt.close(fig)
    return fig
