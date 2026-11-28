"""Joint bands over coverage and a budget-matched acquisition comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
from exchanges import mask,blocks
R=Path(__file__).resolve().parents[1]
A=pd.read_csv(R/'results/archive_frontier_months.csv')
bands=[]
for fam,g in A[A.cover!='native'].groupby('family'):
    counts=g.pivot(index='month',columns='cover',values='retained')
    nums=counts*g.pivot(index='month',columns='cover',values='delta')
    rng=np.random.default_rng(2441)
    w=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),size=10000)
    rep=w@nums.to_numpy()/(w@counts.to_numpy())
    mean=nums.sum()/counts.sum()
    sd=rep.std(axis=0,ddof=1)
    critical=np.quantile(np.max(abs(rep-mean.to_numpy())/sd,axis=1),.95)
    for i,k in enumerate(counts.columns):
        loo=(nums[k].sum()-nums[k])/(counts[k].sum()-counts[k])
        bands.append(dict(family=fam,coverage=k,delta=mean[k],lo=mean[k]-critical*sd[i],hi=mean[k]+critical*sd[i],loo_min=loo.min(),loo_max=loo.max()))
pd.DataFrame(bands).to_csv(R/'results/joint_frontier_bands.csv',index=False)
# Evaluate the stored allocation and reconstruct the near-boundary calls and both retained masks.
x=pd.read_csv(R/'data/d10_i10_f10.csv.gz',parse_dates=['quarter']).set_index('quarter')
P=pd.read_csv(R/'data/acquisition_masks.csv.gz',parse_dates=['quarter']).set_index('quarter')
rows=[]
for m,g0 in x.groupby('month'):
    g=g0.dropna(subset=['loss']).copy(); s=P.loc[g.index]
    g['distance']=(g.path_all-15).abs()
    assert np.array_equal(mask(g,'distance',.5),s.calls_near)
    assert s.calls_near.sum()==s.calls_hash.sum()==round(.5*len(g))
    for label in ['near','hash']:
        call=s['calls_'+label];g['score']=np.where(call&g.usable,g.path1,g.path_all)
        keep=mask(g,'score',.7)
        assert np.array_equal(keep,s['keep_'+label])
        cost=np.where(g.score<=15,g.loss,15)
        np.testing.assert_allclose(cost,s['cost_'+label],rtol=1e-10,atol=1e-10)
        rows.append(dict(month=m,gate=label,n=len(g),calls=call.sum(),retained=keep.sum(),mae=g.loss[keep].mean(),tail=(g.loss[keep]>100).sum(),cost15=cost.mean()))
pd.DataFrame(rows).to_csv(R/'results/acquisition_months.csv',index=False)
Q=[]
for year,g in P.groupby(P.index.year):
    for typ in ['rank','cost15']:
        if typ=='rank':
            delta=(g.keep_hash.astype(int)-g.keep_near.astype(int))*g.loss
            n=g.keep_hash.astype(int)
        else:
            delta=g.cost_hash-g.cost_near
            n=pd.Series(1,index=g.index)
        lo,hi=blocks(pd.DataFrame({'d':delta,'n':n}))
        Q.append(dict(year=year,rule=typ,n=len(g),calls=g.calls_hash.sum(),retained=g.keep_near.sum(),gain_near_over_hash=delta.sum()/n.sum(),lo=lo,hi=hi))
pd.DataFrame(Q).to_csv(R/'results/acquisition_equal_budget.csv',index=False)

