"""Visualise held-out RQ3 segment comparisons.
Run: python scripts/visualisation/02_visualise_rq3_conditional_segment.py \
  --results-dir "outputs/RQ3/n3000_L1-2-3-4_shelf+0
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

MODELS = ['Moving Average (4-week)', 'Croston (alpha=0.1)', 'Seasonal Naive (52-week)']
SHORT = ['MA-4', 'Croston', 'Seasonal Naive']
SEGMENTS = ['smooth', 'erratic', 'intermittent', 'lumpy']
LEADS = [1, 2, 3, 4]
COLORS = ['#3978b8', '#d09a45', '#419781', '#b4b4b4', '#e5e5e5']
LABELS = SHORT + ['No feasible model', 'Undefined service']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, required=True)
    args = parser.parse_args()
    p = args.results_dir
    out = p / 'figures' / 'conditional_segment'
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(p / 'summary_segment.csv')
    pref = pd.read_csv(p / 'preferred_segment.csv')
    w = pd.read_csv(p / 'series_winners.csv')
    assert not w.duplicated(['store_nbr','item_nbr','lead_time']).any()
    assert not s.duplicated(['segment','lead_time','model']).any()
    assert not pref.duplicated(['segment','lead_time']).any()
    assert set(w.status) <= {'feasible','no_feasible_model','undefined_service'}
    assert set(s.model) == set(MODELS)
    for i, m in enumerate(MODELS):
        w[SHORT[i]] = w.apply(lambda r: (1 / len(r.selected_models.split(' | '))) if r.status == 'feasible' and m in r.selected_models.split(' | ') else 0, axis=1)
    w[LABELS[3]] = (w.status == 'no_feasible_model').astype(int)
    w[LABELS[4]] = (w.status == 'undefined_service').astype(int)
    assert np.allclose(w[LABELS].sum(axis=1), 1)
    rates = w.groupby(['segment','lead_time'])[LABELS].mean()*100
    counts = w.groupby(['segment','lead_time']).size()
    overall = w.groupby('segment')[LABELS].mean().reindex(SEGMENTS)*100
    def save(fig, name):
        fig.tight_layout(); fig.savefig(out / (name+'.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    def heatmap(name, title, individual=False):
        fig, ax = plt.subplots(figsize=(10,4.8))
        a = np.full((4,4),4); labels = np.full((4,4),'Missing',dtype=object)
        for i, seg in enumerate(SEGMENTS):
            for j, l in enumerate(LEADS):
                if individual:
                    if (seg,l) not in rates.index: continue
                    r = rates.loc[(seg,l),SHORT]; best = r.max()
                    winners = list(r.index[np.isclose(r,best)]) if best>0 else []
                    a[i,j] = SHORT.index(winners[0]) if len(winners)==1 else 3
                    labels[i,j] = (' / '.join(winners)+f'\n{best:.1f}% each') if winners else 'No feasible winner'
                    if len(winners)==1: labels[i,j]=f'{winners[0]}\n{best:.1f}%'
                else:
                    r = pref[(pref.segment==seg)&(pref.lead_time==l)]
                    if r.empty: continue
                    r=r.iloc[0]
                    if r.status=='feasible':
                        winners=[SHORT[MODELS.index(m)] for m in r.selected_models.split(' | ')]
                        a[i,j]=SHORT.index(winners[0]) if len(winners)==1 else 3
                        labels[i,j]=' / '.join(winners)
                    else:
                        a[i,j]=3 if r.status=='no_feasible_model' else 4
                        labels[i,j]='No feasible model' if a[i,j]==3 else 'Undefined'
        ax.imshow(a,cmap=ListedColormap(COLORS),norm=BoundaryNorm(np.arange(-.5,5.5),5),aspect='auto')
        for i in range(4):
            for j in range(4): ax.text(j,i,labels[i,j],ha='center',va='center',fontsize=9,color='white' if a[i,j] in [0,2] else 'black')
        ax.set(xticks=range(4),xticklabels=LEADS,yticks=range(4),yticklabels=[x.title() for x in SEGMENTS],xlabel='Lead time (weeks)',title=title)
        save(fig,name)
    heatmap('01_aggregate_preferred','Aggregate preferred policy (95% fill-rate constraint)')
    heatmap('02_individual_winner','Most frequent feasible individual winner (% of completed cases)',True)
    def stacked(ax, frame, labels, title):
        bottom=np.zeros(len(frame))
        for k,c in zip(LABELS,COLORS):
            v=frame[k].to_numpy(); ax.bar(labels,v,bottom=bottom,label=k,color=c); bottom+=v
        ax.set(ylim=(0,100),ylabel='% of completed scenarios',title=title)
    fig,ax=plt.subplots(figsize=(9,5)); stacked(ax,overall,[x.title() for x in SEGMENTS],'Individual policy win rates by segment'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3); save(fig,'03_segment_win_rates')
    fig,axs=plt.subplots(2,2,figsize=(11,8),sharey=True)
    for ax,seg in zip(axs.flat,SEGMENTS): stacked(ax,rates.loc[seg].reindex(LEADS),LEADS,seg.title()); ax.set_xlabel('Lead time (weeks)')
    axs[0,0].legend(fontsize=8); save(fig,'04_win_rates_by_lead')
    fig,ax=plt.subplots(figsize=(9,5)); feasible=overall[SHORT].sum(axis=1); ax.bar(overall.index,feasible,label='At least one feasible',color=COLORS[2]); ax.bar(overall.index,overall[LABELS[3]],bottom=feasible,label=LABELS[3],color=COLORS[3]); ax.bar(overall.index,overall[LABELS[4]],bottom=feasible+overall[LABELS[3]],label=LABELS[4],color=COLORS[4]); ax.set(ylabel='% of completed scenarios',ylim=(0,100),title='Feasibility by demand segment'); ax.legend(); save(fig,'05_feasibility')
    fig,axs=plt.subplots(2,2,figsize=(12,9))
    for ax,seg in zip(axs.flat,SEGMENTS):
        for m,short,c in zip(MODELS,SHORT,COLORS):
            r=s[(s.segment==seg)&(s.model==m)].sort_values('lead_time'); ax.plot(r.average_stock,r.fill_rate*100,'o-',label=short,color=c)
            for row in r.itertuples(): ax.annotate(f'L{row.lead_time}',(row.average_stock,row.fill_rate*100),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.axhline(95,ls='--',color='gray'); ax.set(title=seg.title(),xlabel='Average inventory',ylabel='Demand-weighted fill rate (%)')
    axs[0,0].legend(); save(fig,'06_service_inventory_tradeoff')
    fig,axs=plt.subplots(2,2,figsize=(11,8),sharey=True)
    for ax,seg in zip(axs.flat,SEGMENTS):
        for m,short,c in zip(MODELS,SHORT,COLORS):
            r=s[(s.segment==seg)&(s.model==m)].sort_values('lead_time'); ax.plot(r.lead_time,r.share_meeting_95*100,'o-',label=short,color=c)
        ax.set(title=seg.title(),xlabel='Lead time (weeks)',ylabel='Share meeting 95% (%)',xticks=LEADS,ylim=(0,100))
    axs[0,0].legend(); save(fig,'07_target_attainment')
    rates.join(counts.rename('completed_scenarios')).to_csv(out/'segment_lead_win_rates.csv')
    print(f'{len(w):,} completed scenarios; 7 figures saved to {out}')
    print(w.status.value_counts().to_string())

if __name__ == '__main__': main()
