"""Reanalyse archived original masks and scores; moving-block inference conditional on fitted policies."""
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np

R=Path(__file__).resolve().parents[1]
@lru_cache(maxsize=8)
def block_indexes(n, days, reps):
    # Each comparison uses the same seed; equal settings have identical draws.
    rng=np.random.default_rng(1979+days)
    starts=rng.integers(0,n,(reps,int(np.ceil(n/days))))
    indexes=((starts[:,:,None]+np.arange(days))%n).reshape(reps,-1)[:,:n]
    indexes.flags.writeable=False
    return indexes

def blocks(frame, days=7, reps=3000):
    # Joint circular moving day blocks. Ratio of summed contributions to original retained-base indicators.
    daily=frame.resample('D').sum()
    arr=daily.to_numpy()
    indexes=block_indexes(len(arr),days,reps)
    sums=arr[indexes].sum(axis=1)
    return np.quantile(sums[:,0]/sums[:,1],[.025,.975])
def mask(g,s,coverage):
    n=round(len(g)*coverage)
    # Original convention: earlier ties rejected first.
    order=np.lexsort((g.index.asi8,-g[s].to_numpy()))
    a=np.ones(len(g),dtype=bool)
    a[order[:len(g)-n]]=False
    return a

def archive_pairs():
    src=pd.read_csv(R/'data/archive_decisions.csv.gz',parse_dates=['quarterhour']).set_index('quarterhour')
    for family,s in src[src.cover=='native'].groupby('family'):
        yield family,s[['base','plus','loss','month','flip']],s.base_keep,s.plus_keep,{}

def execute():
    stats=[]; months=[]; cases=[]; sensitivity=[]
    for family,merged,base_native,plus_native,known in archive_pairs():
        for cover in ['native']+list(np.round(np.arange(.30,.951,.05),2)):
            pieces=[]
            for m,g in merged.groupby('month'):
                if cover=='native':
                    mb=base_native.loc[g.index].to_numpy(); mf=plus_native.loc[g.index].to_numpy()
                else:
                    mb=mask(g,'base',cover); mf=mask(g,'plus',cover)
                    if cover in known:
                        aa,ff=known[cover]
                        assert np.array_equal(mb,aa.loc[g.index]) and np.array_equal(mf,ff.loc[g.index])
                assert mb.sum()==mf.sum()
                s=g.copy();s['base_keep']=mb;s['plus_keep']=mf;s['net']=(mb.astype(int)-mf.astype(int))*s.loss
                pieces.append(s)
                months.append([family,cover,m,len(s),mb.sum(),(mb&~mf).sum(),s.net.sum()/mb.sum(),(s.loss[mb]>100).sum()-(s.loss[mf]>100).sum()])
            s=pd.concat(pieces);mb=s.base_keep;mf=s.plus_keep
            den=int(mb.sum());b_only=mb&~mf;f_only=mf&~mb
            daily=s.net.resample('D').sum()
            base_loss=s.loss[mb].mean();plus_loss=s.loss[mf].mean()
            ci=blocks(s[['net','base_keep']]);ci14=blocks(s[['net','base_keep']],14)
            pos=s.net.nlargest(10).sum();neg=-s.net.nsmallest(10).sum()
            stats.append(dict(family=family,cover=cover,n=len(s),retained=den,exchanged_each=b_only.sum(),both=(mb&mf).sum(),
                              base_mae=base_loss,plus_mae=plus_loss,delta=s.net.sum()/den,lo7=ci[0],hi7=ci[1],lo14=ci14[0],hi14=ci14[1],
                              dropped_mae=s.loss[b_only].mean(),added_mae=s.loss[f_only].mean(),drop_tail=(s.loss[b_only]>100).sum(),add_tail=(s.loss[f_only]>100).sum(),
                              dropped_flip=s.flip[b_only].mean(),added_flip=s.flip[f_only].mean(),gross_saved=s.net.clip(lower=0).sum(),gross_added=-s.net.clip(upper=0).sum(),
                              top10_saved_share=pos/s.net.clip(lower=0).sum(),top10_added_share=neg/-s.net.clip(upper=0).sum(),
                              favorable_months=sum(x[6]>0 for x in months if x[0]==family and x[1]==cover)))
            for cap in [50,100,250,500,np.inf]:
                delta=((mb.astype(int)-mf.astype(int))*s.loss.clip(upper=cap)).sum()/den
                sensitivity.append([family,cover,'cap',cap,delta])
            for k in [1,3,10]:
                excluded=daily.abs().nlargest(k).index
                keep=~s.index.normalize().isin(excluded)
                sensitivity.append([family,cover,'omit_abs_net_days',k,s.net[keep].sum()/mb[keep].sum()])
            if cover=='native' or cover==.7:
                cases.append(s.assign(family=family,cover=cover))
    pd.DataFrame(stats).to_csv(R/'results/archive_frontier.csv',index=False)
    pd.DataFrame(months,columns=['family','cover','month','n','retained','exchanged_each','delta','net_tail_avoided']).to_csv(R/'results/archive_frontier_months.csv',index=False)
    pd.DataFrame(sensitivity,columns=['family','cover','test','parameter','delta']).to_csv(R/'results/archive_influence.csv',index=False)
    print('Paired frontier cells',len(stats),'monthly cells',len(months))
if __name__=='__main__':execute()

