"""Inference on the interaction of telemetry age and forecast inclusion, with exact paired denominators."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
d=pd.read_csv(R/'data/quarters.csv.gz',parse_dates=['quarter']).set_index('quarter')
P=pd.read_csv(R/'data/relative_timing.csv.gz',parse_dates=['quarter']).set_index('quarter')
rows=[];point=[]
def ratios(s):
    return (s[...,0]-s[...,2])/s[...,1]-(s[...,3]-s[...,5])/s[...,4]
def replicates(z,unit,estimate):
    rng=np.random.default_rng(25112)
    sums=z.resample('MS' if unit=='month' else 'D').sum().to_numpy()
    n=len(sums)
    if unit=='month':
        w=rng.multinomial(n,np.ones(n)/n,size=4000)
        return estimate(w@sums)
    b=int(unit)
    counts=(n+b-1)//b
    idx=(rng.integers(0,n,(2400,counts))[:,:,None]+np.arange(b))%n
    return estimate(sums[idx.reshape(len(idx),-1)[:,:n]].sum(1))
for year,g in P.groupby(P.index.year):
    for outcome in ['brier','end_brier','rank70','rank70_cap100','rank70_tail100','cost5','cost10','cost15','cost20','cost40']:
        h=g.copy()
        if outcome=='end_brier':
            h=h.loc[d.end_si.reindex(h.index).notna()]
            h['short']=(d.end_si.loc[h.index]<=0).astype(float)
        nums=[]
        for t in [8,10]:
            vals=[]
            for k in [0,10]:
                tag=f't{t}f{k}'
                if outcome.endswith('brier'):
                    val=(h['p_'+tag]-h.short)**2; den=pd.Series(1,index=h.index)
                elif outcome.startswith('rank'):
                    loss=h.loss.clip(upper=100) if outcome.endswith('cap100') else ((h.loss>100).astype(float) if outcome.endswith('tail100') else h.loss)
                    den=h['k_'+tag].astype(int)
                    val=den*loss
                else:
                    threshold=int(outcome[4:])
                    val=pd.Series(np.where(h['r_'+tag]<=threshold,h.loss,threshold),index=h.index); den=pd.Series(1,index=h.index)
                vals.append(val)
                point.append(dict(year=year,metric=outcome,telemetry=t,forecast=k,n=len(h),den=den.sum(),metric_value=val.sum()/den.sum()))
                if k==0: base_den=den
            nums.extend([vals[0],base_den,vals[1]])
        z=pd.concat(nums,axis=1)
        z.columns=list('abcdef')
        # For rank risk, each action may retain a different number within resampled days.
        # Exact ratios for all four policies, using the corresponding four denominators.
        if outcome.startswith('rank'):
            def exact(draw):
                return draw[...,0]/draw[...,1]-draw[...,2]/draw[...,6]-draw[...,3]/draw[...,4]+draw[...,5]/draw[...,7]
            z['g']=h.k_t8f10.astype(int);z['h']=h.k_t10f10.astype(int)
        else:exact=ratios
        full=exact(z.sum().to_numpy())
        month=z.resample('MS').sum()
        loo=exact(z.sum().to_numpy()-month.to_numpy())
        item=dict(year=year,metric=outcome,n=len(h),interaction=full,loo_low=min(loo),loo_high=max(loo))
        for unit in [7,14,'month']:
            q=np.quantile(replicates(z,unit,exact),[.025,.975])
            item[f'lo_{unit}'],item[f'hi_{unit}']=q
        rows.append(item)
pd.DataFrame(rows).to_csv(R/'results/interaction_robustness.csv',index=False)
pd.DataFrame(point).to_csv(R/'results/interaction_levels.csv',index=False)
# No learning on May outcomes. Project the recent two-minute mean through quarter-end.
# Pool the resulting binary sign and official short probability at equal weights as a fixed sensitivity.
may=d[d.index.strftime('%Y-%m')=='2024-05'].dropna(subset=['si8','si10','momentum8','momentum10','short10','final_si','price8','final_price','gap8']).copy()
M=pd.DataFrame(index=may.index)
M['short']=(may.final_si<=0).astype(int);M['loss']=(may.price8-may.final_price).abs()
results=[]
for t in [8,10]:
    final_si=may[f'si{t}']+(15-t)/15*may[f'momentum{t}']
    base=(final_si<=0).astype(float)
    for method,p in [('physical',base),('equal_pool',(base+may.short10)/2),('official',may.short10)]:
        score=np.where(may.si8<=0,1-p,p)*may.gap8
        ix=np.lexsort((-may.index.asi8,score))[:round(.7*len(may))]
        keep=np.zeros(len(may),bool);keep[ix]=True
        M[f'p_{t}_{method}']=p;M[f'keep_{t}_{method}']=keep
        results.append(dict(telemetry=t,method=method,n=len(may),accepted=keep.sum(),brier=((p-M.short)**2).mean(),mae=M.loss[keep].mean(),tail=(M.loss[keep]>100).sum()))
pd.DataFrame(results).to_csv(R/'results/unused_may_timing.csv',index=False)
M.to_csv(R/'data/unused_may_timing.csv.gz',compression={'method':'gzip','mtime':0})
print('interactions',len(rows),'untuned May quarters',len(M))

