"""Visualise held-out RQ3 results. Run from repository root.
python scripts/06_visualise_rq3_results.py --results-dir PATH
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = ['Moving Average (4-week)', 'Seasonal Naive (52-week)', 'Croston (alpha=0.1)']
LABELS = ['MA-4', 'Seasonal Naive', 'Croston']
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']
TARGET = .95
KEYS = ['store_nbr', 'item_nbr', 'lead_time', 'shelf_adjustment']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--shelf-adjustment', type=int, default=0)
    args = p.parse_args()
    out = args.out_dir or args.results_dir / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(args.results_dir / 'test_results.csv')
    t = t[t.shelf_adjustment == args.shelf_adjustment].copy()
    if t.empty or set(t.model) != set(MODELS):
        raise ValueError('Expected three baseline models for selected shelf adjustment')
    if t.duplicated(KEYS + ['model']).any() or not t.groupby(KEYS).size().eq(3).all():
        raise ValueError('Incomplete or duplicate paired scenarios')
    if not t.groupby(KEYS).demand_units.nunique().eq(1).all():
        raise ValueError('Demand differs across paired models')
    t['hit'] = (t.fill_rate >= TARGET).where(t.demand_units > 0)
    t.loc[t.demand_units <= 0, 'fill_rate'] = np.nan
    leads = sorted(t.lead_time.unique())

    def aggregate(keys):
        g = t.groupby(keys, observed=True)
        a = g.agg(demand=('demand_units','sum'), fulfilled=('fulfilled_units','sum'),
                  average_stock=('average_stock','mean'), lost_units=('lost_units','sum'),
                  spoiled_units=('spoiled_units','sum'), share_meeting_95=('hit','mean'))
        a['fill_rate'] = a.fulfilled / a.demand.replace(0, np.nan)
        return a.reset_index()

    overall = aggregate(['lead_time','model'])
    segment = aggregate(['segment','lead_time','model'])
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + '.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)

    def lines(frame, metric, title, ylabel, name, percent=False, target=False):
        fig, ax = plt.subplots(figsize=(8, 5))
        for model, label in zip(MODELS, LABELS):
            s = frame[frame.model == model].sort_values('lead_time')
            ax.plot(s.lead_time, s[metric] * (100 if percent else 1), marker='o', label=label)
        if target:
            ax.axhline(95, linestyle='--', color='gray', label='95% target')
        ax.set(title=title, xlabel='Lead time (weeks)', ylabel=ylabel, xticks=leads)
        ax.grid(alpha=.2); ax.legend(); save(fig, name)

    lines(overall,'fill_rate','Test service level by lead time','Demand-weighted fill rate (%)','01_fill_rate',True,True)
    lines(overall,'average_stock','Test inventory by lead time','Mean stock per series (units)','02_inventory')
    fig, ax = plt.subplots(figsize=(9,6))
    for model,label in zip(MODELS,LABELS):
        s=overall[overall.model==model].sort_values('lead_time')
        ax.plot(s.average_stock,100*s.fill_rate,'o-',label=label)
        for r in s.itertuples():
            ax.annotate(f'L{r.lead_time}',(r.average_stock,100*r.fill_rate),xytext=(4,5),textcoords='offset points',fontsize=8)
    ax.axhline(95,ls='--',color='gray'); ax.set(xlabel='Mean stock per series (units)',ylabel='Demand-weighted fill rate (%)',title='Service–inventory trade-off (upper left preferred)'); ax.legend(); ax.grid(alpha=.2); save(fig,'03_tradeoff')

    def segment_plot(metric, ylabel, name, percent=False):
        fig, axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
        for ax,seg in zip(axes.flat,SEGMENTS):
            for model,label in zip(MODELS,LABELS):
                s=segment[(segment.segment==seg)&(segment.model==model)].sort_values('lead_time')
                ax.plot(s.lead_time,s[metric]*(100 if percent else 1),'o-',label=label)
            if percent: ax.axhline(95,ls='--',color='gray')
            ax.set(title=seg.title(),xlabel='Lead time (weeks)',ylabel=ylabel,xticks=leads); ax.grid(alpha=.2)
        axes.flat[0].legend(); save(fig,name)
    segment_plot('fill_rate','Fill rate (%)','04_segment_fill_rate',True)
    segment_plot('average_stock','Mean stock (units)','05_segment_inventory')
    lines(overall,'share_meeting_95','Share of positive-demand cases meeting target','Cases meeting 95% (%)','06_target_attainment',True)

    # Recompute retrospective winners from raw results; split ties equally.
    winners=[]
    for _,g in t.groupby(KEYS,sort=False):
        row={'segment':g.segment.iloc[0],'lead_time':g.lead_time.iloc[0],**{m:0. for m in MODELS},'No feasible model':0.,'Undefined':0.}
        feasible=g[g.fill_rate>=TARGET]
        if g.fill_rate.isna().all(): row['Undefined']=1.
        elif feasible.empty: row['No feasible model']=1.
        else:
            best=feasible[np.isclose(feasible.average_stock,feasible.average_stock.min(),rtol=0,atol=1e-9)]
            for m in best.model: row[m]=1/len(best)
        winners.append(row)
    w=pd.DataFrame(winners)
    cats=MODELS+['No feasible model','Undefined']
    a=w.groupby('lead_time')[cats].mean()*100
    a.columns=LABELS+['No feasible model','Undefined']
    fig,ax=plt.subplots(figsize=(9,5)); a.plot.bar(stacked=True,ax=ax); ax.set(title='Retrospective policy winners (not deployable selection)',xlabel='Lead time (weeks)',ylabel='All paired cases (%)',ylim=(0,100)); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3); save(fig,'07_win_rates')
    lines(overall,'lost_units','Total simulated lost units','Lost units','08_lost_units')
    lines(overall,'spoiled_units','Total simulated spoiled units','Spoiled units','09_spoiled_units')
    fig,axes=plt.subplots(1,len(leads),figsize=(14,5),sharey=True,squeeze=False)
    for ax,L in zip(axes.flat,leads):
        s=t[t.lead_time==L]; ax.boxplot([100*s.loc[s.model==m,'fill_rate'].dropna() for m in MODELS],showfliers=False); ax.set_xticks([1,2,3],LABELS,rotation=35,ha='right'); ax.axhline(95,ls='--',color='gray'); ax.set_title(f'L={L}'); ax.grid(axis='y',alpha=.2)
    axes.flat[0].set_ylabel('Individual fill rate (%)'); fig.suptitle('Test fill-rate distributions (zero-demand cases omitted; outlier markers hidden)'); save(fig,'10_fill_distributions')
    fam=aggregate(['family','lead_time','model']); L=leads[0]
    a=fam[fam.lead_time==L].pivot(index='family',columns='model',values='fill_rate').reindex(columns=MODELS)*100
    a.columns=LABELS
    fig,ax=plt.subplots(figsize=(10,max(5,len(a)*.45))); a.plot.barh(ax=ax); ax.set(title=f'Product-family fill rates (lead time {L} week(s))',xlabel='Demand-weighted fill rate (%)',ylabel='Product family'); ax.axvline(95,ls='--',color='gray'); save(fig,'11_family_fill_rate')
    # Paired differences, positive fill rate and negative inventory favor MA-4.
    f=t.pivot(index=KEYS,columns='model',values='fill_rate'); stock=t.pivot(index=KEYS,columns='model',values='average_stock')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for m,label in zip(MODELS[1:],LABELS[1:]):
        for ax,d in zip(axes,[(f[MODELS[0]]-f[m])*100,(stock[MODELS[0]]-stock[m]).where(f[MODELS[0]].notna() & f[m].notna())]):
            s=d.groupby('lead_time').mean(); ax.plot(s.index,s.values,'o-',label=f'MA-4 minus {label}')
    for ax,y in zip(axes,['Mean paired fill-rate difference (pp)','Mean paired inventory difference (units)']):
        ax.axhline(0,ls='--',color='gray'); ax.set(xlabel='Lead time (weeks)',ylabel=y,xticks=leads); ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('Paired comparisons on positive-demand test cases'); save(fig,'12_paired_comparison')
    print(f'{len(t):,} test rows; {len(w):,} paired cases; {int(w.Undefined.sum()):,} undefined cases')
    print(f'Saved 12 figures to {out.resolve()}')

if __name__=='__main__':
    main()
