
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

MODELS = ['Moving Average (4-week)', 'Seasonal Naive (52-week)', 'Croston (alpha=0.1)']
LABELS = ['MA-4', 'Seasonal Naive', 'Croston']
COLORS = ['#3978b8', '#419781', '#d09a45']
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']
KEYS = ['store_nbr', 'item_nbr', 'lead_time']
TARGET = .95

def load():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'n3000_L1-2-3-4_shelf+0')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent / 'figures')
    args = parser.parse_args()
    t = pd.read_csv(args.results_dir / 'test_results.csv')
    if t.empty or not t.policy_version.eq('shelf_life_aware_v2').all():
        raise ValueError('Expected refined RQ3 results')
    if t.shelf_adjustment.nunique() != 1 or t.duplicated(KEYS+['model']).any() or set(t.model) != set(MODELS) or not t.groupby(KEYS).model.nunique().eq(3).all():
        raise ValueError('Expected complete paired model comparisons')
    for col in ['demand_units', 'scored_weeks', 'segment', 'family', 'is_perishable']:
        if not t.groupby(KEYS)[col].nunique(dropna=False).eq(1).all():
            raise ValueError(f'Paired models differ in {col}')
    if not np.isfinite(t.average_stock).all() or not t.scored_weeks.gt(0).all():
        raise ValueError('Invalid inventory or scored weeks')
    t['fill_rate'] = t.fulfilled_units / t.demand_units.replace(0, np.nan)
    t['is_perishable'] = t.is_perishable.astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if t.is_perishable.isna().any():
        raise ValueError('Invalid is_perishable values')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failure_path = args.results_dir / 'failures.csv'
    if failure_path.exists():
        n = len(pd.read_csv(failure_path))
        if n: print(f'WARNING: {n} recorded unsuccessful scenarios excluded; figures describe completed cases only.')
    print(f'{len(t)} model rows; {len(t)//3} completed scenarios; {len(t[["store_nbr", "item_nbr"]].drop_duplicates())} evaluated series')
    return t, args.out_dir

def aggregate(t, dims):
    t = t.assign(stock_weeks=t.average_stock*t.scored_weeks)
    s = t.groupby(dims+['model'], as_index=False).agg(demand=('demand_units','sum'), fulfilled=('fulfilled_units','sum'), stock_weeks=('stock_weeks','sum'), weeks=('scored_weeks','sum'), n=('model','size'))
    s['fill_rate'] = s.fulfilled / s.demand.replace(0, np.nan)
    s['average_stock'] = s.stock_weeks / s.weeks.replace(0, np.nan)
    return s

def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / (name+'.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

def tradeoff(ax, s, title):
    for m, label, color in zip(MODELS, LABELS, COLORS):
        g = s[s.model.eq(m)].sort_values('lead_time')
        ax.plot(g.average_stock, 100*g.fill_rate, 'o-', color=color, label=label)
        for r in g.itertuples():
            if np.isfinite(r.fill_rate):
                ax.annotate(f'L{r.lead_time}', (r.average_stock,100*r.fill_rate), xytext=(4,4), textcoords='offset points', fontsize=8)
    ax.axhline(95, ls='--', color='gray', label='95% target')
    ax.set(title=title, xlabel='Average on-hand inventory (units)', ylabel='Demand-weighted fill rate (%)')
    ax.grid(alpha=.2)

def decision(g):
    valid = g.dropna(subset=['fill_rate','average_stock'])
    feasible = valid[valid.fill_rate.ge(TARGET)]
    if valid.empty: return 4, 'Undefined'
    if feasible.empty: return 3, 'No feasible'
    winners = feasible.loc[np.isclose(feasible.average_stock, feasible.average_stock.min(), rtol=0, atol=1e-8), 'model'].tolist()
    return (MODELS.index(winners[0]) if len(winners)==1 else 6), ' / '.join(LABELS[MODELS.index(m)] for m in winners)

def heatmap(ax, s, rowkey, rows, colkey, cols, title):
    a = np.full((len(rows),len(cols)),5); notes = np.full(a.shape,'Missing',dtype=object)
    for i,r in enumerate(rows):
        for j,c in enumerate(cols):
            g=s[s[rowkey].eq(r)&s[colkey].eq(c)]
            if g.empty: continue
            a[i,j], label=decision(g)
            notes[i,j]=f'{label}\nn={int(g.n.iloc[0])}'
    palette=COLORS+['#b4b4b4','#e7c7a0','#f5f5f5','#8c70a8']
    ax.imshow(a,cmap=ListedColormap(palette),norm=BoundaryNorm(np.arange(-.5,7.5),7),aspect='auto')
    for i,j in np.ndindex(a.shape): ax.text(j,i,notes[i,j],ha='center',va='center',fontsize=7,color='white' if a[i,j] in (0,1,6) else 'black')
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows,title=title)

def plot_overall(t, out):
    s=aggregate(t,['lead_time'])
    fig,ax=plt.subplots(figsize=(9,6))
    tradeoff(ax,s,'Overall service–inventory trade-off')
    ax.legend(); save(fig,out,'01_overall_tradeoff')

def plot_segment(t, out):
    s=aggregate(t,['segment','lead_time'])
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for ax,seg in zip(axes.flat,SEGMENTS): tradeoff(ax,s[s.segment.eq(seg)],seg.title())
    axes.flat[0].legend(); save(fig,out,'02_segment_tradeoff')
    fig,ax=plt.subplots(figsize=(10,5))
    heatmap(ax,s,'segment',SEGMENTS,'lead_time',sorted(t.lead_time.unique()),'Minimum inventory subject to 95% fill rate')
    ax.set_xlabel('Lead time (weeks); n = completed series'); save(fig,out,'04_segment_preferred')

def plot_perishable(t, out):
    s=aggregate(t,['is_perishable','lead_time'])
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,flag,title in zip(axes,[True,False],['Perishable','Nonperishable']): tradeoff(ax,s[s.is_perishable.eq(flag)],title)
    axes[0].legend(); save(fig,out,'03_perishable_tradeoff')

def plot_family_segment(t, out):
    s=aggregate(t,['family','segment','lead_time'])
    families=sorted(t.family.unique()); leads=sorted(t.lead_time.unique())
    fig,axes=plt.subplots(1,len(leads),figsize=(5*len(leads),max(7,len(families)*.55)),squeeze=False)
    for ax,l in zip(axes.flat,leads):
        heatmap(ax,s[s.lead_time.eq(l)],'family',families,'segment',SEGMENTS,f'Lead time {l} week(s)')
        ax.tick_params(axis='x',labelrotation=30)
    fig.suptitle('Minimum inventory subject to 95% fill rate; n = completed series')
    save(fig,out,'05_family_segment_preferred')

def plot_feasibility(t, out):
    rows=[]
    cats=LABELS+['No feasible','Undefined']
    for key,g in t.groupby(KEYS):
        row=dict(lead_time=key[2], **{c:0. for c in cats})
        valid=g.dropna(subset=['fill_rate','average_stock']); feasible=valid[valid.fill_rate.ge(TARGET)]
        if valid.empty: row['Undefined']=1.
        elif feasible.empty: row['No feasible']=1.
        else:
            best=feasible[np.isclose(feasible.average_stock,feasible.average_stock.min(),rtol=0,atol=1e-8)]
            for m in best.model: row[LABELS[MODELS.index(m)]]=1/len(best)
        rows.append(row)
    w=pd.DataFrame(rows); rates=w.groupby('lead_time')[cats].mean()*100
    fig,ax=plt.subplots(figsize=(9,5)); rates.plot.bar(stacked=True,ax=ax,color=COLORS+['#b4b4b4','#e7c7a0'])
    ax.set(title='Retrospective individual feasible model wins',xlabel='Lead time (weeks)',ylabel='Completed scenarios (%)',ylim=(0,100))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3)
    save(fig,out,'06_feasibility_win_rates')

def main():
    t, out = load()
    plot_overall(t, out)
    plot_segment(t, out)
    plot_perishable(t, out)
    plot_family_segment(t, out)
    plot_feasibility(t, out)
    print(f'Six figures saved to {out}')

if __name__ == '__main__':
    main()
