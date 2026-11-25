"""Plot retrospective RQ3 product-family comparisons from held-out results.
python scripts/visualisation/03_visualise_rq3_conditional_family.py \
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

MODELS=['Moving Average (4-week)','Croston (alpha=0.1)','Seasonal Naive (52-week)']
SHORT=['MA-4','Croston','Seasonal Naive']
COLORS=['#3978b8','#d09a45','#419781','#b4b4b4','#e5e5e5','#8c70a8']
LABELS=SHORT+['No feasible model','Undefined']
KEY=['store_nbr','item_nbr','lead_time']
TARGET=.95

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--min-series',type=int,default=30,help='Flag smaller groups; descriptive threshold only')
    args=p.parse_args(); root=args.results_dir
    out=root/'figures'/'conditional_family'; out.mkdir(parents=True,exist_ok=True)
    t=pd.read_csv(root/'test_results.csv'); w=pd.read_csv(root/'series_winners.csv')
    if t.shelf_adjustment.nunique()!=1 or t.duplicated(KEY+['model']).any() or w.duplicated(KEY).any(): raise ValueError('Expected one shelf scenario and unique model/scenario rows')
    if set(t.model)!=set(MODELS) or not t.groupby(KEY).model.nunique().eq(3).all(): raise ValueError('Incomplete model comparisons')
    if set(map(tuple,t[KEY+['family']].drop_duplicates().to_numpy()))!=set(map(tuple,w[KEY+['family']].to_numpy())): raise ValueError('Winner and test scenarios differ')
    if not set(w.status)<= {'feasible','no_feasible_model','undefined_service'}: raise ValueError('Unknown winner status')
    families=sorted(t.family.unique()); leads=sorted(t.lead_time.unique())
    for m,k in zip(MODELS,SHORT):
        w[k]=[1/len(str(v).split(' | ')) if s=='feasible' and m in str(v).split(' | ') else 0 for s,v in zip(w.status,w.selected_models)]
    w[LABELS[3]]=w.status.eq('no_feasible_model').astype(int); w[LABELS[4]]=w.status.eq('undefined_service').astype(int)
    if not np.allclose(w[LABELS].sum(axis=1),1): raise ValueError('Invalid winner credits')
    rates=w.groupby(['family','lead_time'])[LABELS].mean()*100
    counts=w.groupby(['family','lead_time']).size().rename('completed_scenarios')
    overall=w.groupby('family')[LABELS].mean().reindex(families)*100
    rows=[]
    for (f,l,m),g in t.groupby(['family','lead_time','model']):
        valid=g.demand_units.gt(0)&g.fill_rate.notna(); demand=g.demand_units.sum()
        rows.append(dict(family=f,lead_time=l,model=m,n=len(g),positive_demand_cases=valid.sum(),fill_rate=g.fulfilled_units.sum()/demand if demand>0 else np.nan,average_stock=g.average_stock.mean(),share_meeting_95=g.loc[valid,'fill_rate'].ge(TARGET).mean(),spoiled_units=g.spoiled_units.sum()))
    s=pd.DataFrame(rows); s.to_csv(out/'family_metrics.csv',index=False)
    rates.join(counts).to_csv(out/'family_lead_win_rates.csv')
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close(fig)
    decisions=[]
    for individual in [False,True]:
        a=np.full((len(families),len(leads)),4); labels=np.full(a.shape,'Missing',dtype=object)
        for i,f in enumerate(families):
            for j,l in enumerate(leads):
                if (f,l) not in counts.index: continue
                n=counts.loc[f,l]; flag='*' if n<args.min_series else ''; g=s[(s.family==f)&(s.lead_time==l)]
                if individual:
                    r=rates.loc[(f,l),SHORT]; best=r.max(); winners=list(r.index[np.isclose(r,best)]) if best>0 else []
                    status='feasible' if winners else ('undefined' if rates.loc[(f,l),'Undefined']==100 else 'no_feasible_model')
                    detail=f'\n{best:.1f}%' if winners else ''
                else:
                    eligible=g[g.fill_rate.ge(TARGET)]; winners=[]; detail=''
                    if not eligible.empty:
                        winners=[SHORT[MODELS.index(m)] for m in eligible.loc[np.isclose(eligible.average_stock,eligible.average_stock.min()),'model']]; status='feasible'
                    else: status='undefined' if g.fill_rate.isna().all() else 'no_feasible_model'
                a[i,j]=SHORT.index(winners[0]) if len(winners)==1 else 5 if winners else 4 if status=='undefined' else 3
                labels[i,j]=(' / '.join(winners) if winners else 'Undefined' if status=='undefined' else 'No feasible')+detail+f'\nn={n}{flag}'
                decisions.append(dict(family=f,lead_time=l,method='individual' if individual else 'aggregate',status=status,winners=' | '.join(winners),n=n,small_group=n<args.min_series))
        fig,ax=plt.subplots(figsize=(12,max(7,len(families)*.63))); ax.imshow(a,cmap=ListedColormap(COLORS),norm=BoundaryNorm(np.arange(-.5,6.5),6),aspect='auto')
        for i,j in np.ndindex(a.shape): ax.text(j,i,labels[i,j],ha='center',va='center',fontsize=8,color='white' if a[i,j] in [0,2,5] else 'black')
        ax.set(xticks=range(len(leads)),xticklabels=leads,yticks=range(len(families)),yticklabels=families,xlabel=f'Lead time (weeks); * fewer than {args.min_series} series',title='Most frequent feasible individual winner (% of completed cases)' if individual else 'Aggregate preferred policy (95% fill-rate constraint)')
        save(fig,'02_individual_winner' if individual else '01_aggregate_preferred')
    pd.DataFrame(decisions).to_csv(out/'family_preferences.csv',index=False)
    def stacked(frame,name,title):
        fig,ax=plt.subplots(figsize=(11,max(6,len(frame)*.34))); left=np.zeros(len(frame))
        for k,c in zip(frame.columns,COLORS):
            v=frame[k].to_numpy(); ax.barh(range(len(frame)),v,left=left,label=k,color=c); left+=v
        ax.set(yticks=range(len(frame)),yticklabels=frame.index,xlim=(0,100),xlabel='% of completed scenarios',title=title); ax.invert_yaxis(); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.07),ncol=3); save(fig,name)
    stacked(overall,'03_family_win_rates','Individual policy win rates by family (all lead times)')
    for l in leads: stacked(rates.xs(l,level='lead_time').reindex(families).dropna(),'04_win_rates_L'+str(l),f'Individual win rates: lead time {l} weeks')
    feas=pd.DataFrame({'At least one feasible':overall[SHORT].sum(axis=1),'No feasible model':overall[LABELS[3]],'Undefined':overall[LABELS[4]]}); stacked(feas,'05_feasibility','Feasibility by family')
    for kind in ['tradeoff','attainment','spoilage']:
        for f in families:
            if kind=='spoilage' and f not in ['BREAD/BAKERY','DELI','PREPARED FOODS','SEAFOOD','MEATS','POULTRY','DAIRY','EGGS']: continue
            fig,ax=plt.subplots(figsize=(7,4.5))
            for m,k,c in zip(MODELS,SHORT,COLORS):
                g=s[(s.family==f)&(s.model==m)].sort_values('lead_time')
                if kind=='tradeoff':
                    ax.plot(g.average_stock,g.fill_rate*100,'o-',label=k,color=c)
                    for r in g.itertuples(): ax.annotate(f'L{r.lead_time}',(r.average_stock,r.fill_rate*100),xytext=(3,4),textcoords='offset points',fontsize=8)
                else: ax.plot(g.lead_time,g.share_meeting_95*100 if kind=='attainment' else g.spoiled_units/g.n,'o-',label=k,color=c)
            if kind=='tradeoff': ax.axhline(95,ls='--',color='gray'); ax.set(xlabel='Average inventory',ylabel='Demand-weighted fill rate (%)')
            else: ax.set(xlabel='Lead time (weeks)',xticks=leads,ylabel='Positive-demand series meeting 95% (%)' if kind=='attainment' else 'Mean spoiled units per series (test period)')
            if kind=='attainment': ax.set_ylim(0,100)
            ax.set_title(f); ax.legend(); save(fig,{'tradeoff':'06','attainment':'07','spoilage':'08'}[kind]+'_'+kind+'_'+f.replace('/','_').replace(',','_').replace(' ','_'))
    n=w.drop_duplicates(['store_nbr','item_nbr']).groupby('family').size().sort_values(); fig,ax=plt.subplots(figsize=(9,8)); ax.barh(n.index,n); ax.axvline(args.min_series,ls='--',color='gray'); ax.set(xlabel='Unique completed store-item series',title='Benchmark sample size by product family'); save(fig,'09_sample_size')
    print(f'{len(w):,} scenarios; {len(families)} families; figures saved to {out}')

if __name__=='__main__': main()
