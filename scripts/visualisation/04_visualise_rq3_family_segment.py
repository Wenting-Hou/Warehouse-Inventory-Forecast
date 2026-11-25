"""Family x demand segment aggregate preferred policy, one heatmap per lead time.
RUn: python scripts/visualisation/04_visualise_rq3_family_segment.py \
  --results-dir "outputs/RQ3/n3000_L1-2-3-4_shelf+0"
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

KEY = ['family', 'segment', 'lead_time']
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']
SHORT = {'Moving Average (4-week)': 'MA-4', 'Croston (alpha=0.1)': 'Croston', 'Seasonal Naive (52-week)': 'SN'}
LABELS = ['MA-4', 'Croston', 'SN', 'No feasible', 'Undefined', 'Missing', 'Tie']
COLORS = ['#3978b8', '#d09a45', '#419781', '#b4b4b4', '#e7c7a0', '#f5f5f5', '#8c70a8']

def reconstruct(root):
    # Same demand and scored-week weighting as 04_run_real_series.py.
    t = pd.read_csv(root / 'test_results.csv')
    ids = ['store_nbr', 'item_nbr', 'lead_time']
    if t.duplicated(ids + ['model']).any() or not t.groupby(ids).model.nunique().eq(3).all() or set(t.model) != set(SHORT):
        raise ValueError('Expected exactly three distinct model rows per scenario')
    t['stock_weeks'] = t.average_stock * t.scored_weeks
    s = t.groupby(KEY + ['model'], as_index=False)[['fulfilled_units','demand_units','stock_weeks','scored_weeks']].sum()
    s['fill_rate'] = s.fulfilled_units / s.demand_units.replace(0, np.nan)
    s['average_stock'] = s.stock_weeks / s.scored_weeks.replace(0, np.nan)
    rows = []
    for key, g in s.groupby(KEY):
        valid = g.dropna(subset=['fill_rate','average_stock'])
        feasible = valid[valid.fill_rate >= .95]
        status = 'feasible' if len(feasible) else 'undefined_service' if valid.empty else 'no_feasible_model'
        selected = feasible.loc[np.isclose(feasible.average_stock, feasible.average_stock.min(), rtol=0, atol=1e-8), 'model']
        rows.append(dict(zip(KEY,key)) | {'status':status,'selected_models':' | '.join(selected)})
    return pd.DataFrame(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, required=True)
    p.add_argument('--min-series', type=int, default=30)
    args = p.parse_args()
    if args.min_series < 1: p.error('--min-series must be positive')
    root = args.results_dir
    out = root / 'figures' / 'conditional_family_segment'
    out.mkdir(parents=True, exist_ok=True)
    path = root / 'preferred_family_segment.csv'
    pref = pd.read_csv(path) if path.exists() else reconstruct(root)
    w = pd.read_csv(root / 'series_winners.csv')
    if w.duplicated(['store_nbr','item_nbr','lead_time']).any() or pref.duplicated(KEY).any():
        raise ValueError('Duplicate scenarios or preference rows')
    counts = w.groupby(KEY).size().rename('n_completed').reset_index()
    positive = w[w.status.ne('undefined_service')].groupby(KEY).size().rename('n_evaluable').reset_index()
    data = counts.merge(pref, on=KEY, how='outer', validate='one_to_one', indicator=True)
    if not data['_merge'].eq('both').all(): raise ValueError('Preference and winner group keys differ')
    data = data.drop(columns='_merge').merge(positive,on=KEY,how='left')
    data['n_evaluable'] = data.n_evaluable.fillna(0).astype(int)
    families = sorted(data.family.unique())
    if not set(data.segment) <= set(SEGMENTS): raise ValueError('Unknown demand segment')
    records = []
    for lead in [1,2,3,4]:
        lookup = data[data.lead_time.eq(lead)].set_index(['family','segment'])
        a = np.full((len(families),4),5); notes = np.full(a.shape,'Missing',dtype=object)
        for i,f in enumerate(families):
            for j,s in enumerate(SEGMENTS):
                if (f,s) not in lookup.index:
                    records.append(dict(family=f,segment=s,lead_time=lead,status='missing',preferred='Missing',n_completed=0,n_evaluable=0))
                    continue
                r = lookup.loc[(f,s)]; n = int(r.n_evaluable)
                if r.status == 'feasible':
                    models = [SHORT[m] for m in str(r.selected_models).split(' | ')]
                    label = ' / '.join(models); code = LABELS.index(models[0]) if len(models)==1 else 6
                elif r.status == 'no_feasible_model': label,code = 'No feasible',3
                elif r.status == 'undefined_service': label,code = 'Undefined',4
                else: raise ValueError(f'Unknown status: {r.status}')
                a[i,j] = code; notes[i,j] = f'{label}\nn={n}' + ('*' if n<args.min_series else '')
                records.append(dict(family=f,segment=s,lead_time=lead,status=r.status,preferred=label,n_completed=int(r.n_completed),n_evaluable=n))
        fig,ax = plt.subplots(figsize=(11,max(7,len(families)*.55+2)))
        ax.imshow(a,cmap=ListedColormap(COLORS),norm=BoundaryNorm(np.arange(-.5,7.5),7),aspect='auto')
        for i,j in np.ndindex(a.shape): ax.text(j,i,notes[i,j],ha='center',va='center',fontsize=8,color='white' if a[i,j] in (0,2,6) else '#222222')
        ax.set(xticks=range(4),xticklabels=[s.title() for s in SEGMENTS],yticks=range(len(families)),yticklabels=families,title=f'Aggregate preferred model | Lead time {lead} week(s)',xlabel=f'Demand segment | n = evaluable series; * n < {args.min_series}')
        ax.set_xticks(np.arange(-.5,4,1),minor=True); ax.set_yticks(np.arange(-.5,len(families),1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1); ax.tick_params(which='minor',bottom=False,left=False)
        ax.legend(handles=[Patch(facecolor=c,edgecolor='#cccccc',label=l) for c,l in zip(COLORS,LABELS)],loc='upper center',bbox_to_anchor=(.5,-.07),ncol=4,frameon=False)
        fig.tight_layout(); fig.savefig(out/f'01_aggregate_preferred_L{lead}.png',dpi=300,bbox_inches='tight'); plt.close(fig)
    pd.DataFrame(records).to_csv(out/'family_segment_preferences.csv',index=False)
    print(f'Created four heatmaps in {out}')

if __name__ == '__main__': main()
