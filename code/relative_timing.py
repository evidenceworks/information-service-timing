"""Factorial relative-timing experiment. Hold decision clock, indicative price, features, quarters and labels fixed."""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from exchanges import blocks, mask
R=Path(__file__).resolve().parents[1]
d=pd.read_csv(R/'data/quarters.csv.gz',parse_dates=['quarter']).set_index('quarter')
d['short']=(d.final_si<=0).astype(float).where(d.final_si.notna())
d['loss']=(d.price8-d.final_price).abs()
d['absp']=d.price8.abs()
# Both forecasts, both local-telemetry vintages, identical quarter for every cell.
for h in [8,10]:
    d['l'+str(h)]=np.log(d['short'+str(h)].clip(.001,.999)/(1-d['short'+str(h)].clip(.001,.999)))
    for field in ['si','momentum','ace']:
        d['t'+field+str(h)]=np.arcsinh(d[field+str(h)]/50)
needed=['loss','short','range8','absp','gap8']+[c for h in [8,10] for c in ['l'+str(h),'tsi'+str(h),'tmomentum'+str(h),'tace'+str(h)]]
d=d.dropna(subset=needed)
results=[]; monthly=[]; intervals=[]
for m in ['2024-10','2024-11','2024-12']+list(pd.period_range('2025-07','2026-10',freq='M').astype(str)):
    first=pd.Timestamp(m+'-01',tz='UTC');cut=first-pd.DateOffset(months=1)
    tr=d[(d.index>=cut-pd.Timedelta(days=180))&(d.index<cut-pd.Timedelta(days=30))]
    te=d[(d.index>=first)&(d.index<first+pd.DateOffset(months=1))]
    x=te[['short','loss']].copy()
    for h in [8,10]:
        for k in [0,8,10]:
            label=f't{h}f{k}'
            cols=['tsi'+str(h),'tmomentum'+str(h),'tace'+str(h)]
            if k:cols+=['l'+str(k)]
            physical=LogisticRegression(max_iter=150).fit(tr[cols],tr.short)
            x['p_'+label]=physical.predict_proba(te[cols])[:,1]
            cc=cols+['gap8','range8','absp']
            model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,learning_rate=.06,early_stopping=False,random_state=2511).fit(tr[cc],tr.loss)
            x['r_'+label]=model.predict(te[cc])
            x['k_'+label]=mask(x,'r_'+label,.7)
    x['month']=m
    results.append(x)
P=pd.concat(results).sort_index()
P.to_csv(R/'data/relative_timing.csv.gz',compression={'method':'gzip','mtime':0,'compresslevel':5})
for year,g in P.groupby(P.index.year):
    gains={}
    for h in [8,10]:
        for k in [8,10]:
            a=f't{h}f0';b=f't{h}f{k}'
            for metric in ['brier','cost15','rank70']:
                if metric=='brier':
                    v=(g['p_'+a]-g.short)**2-(g['p_'+b]-g.short)**2
                    n=pd.Series(1,index=g.index)
                elif metric=='cost15':
                    v=((g['r_'+a]<=15).astype(int)-(g['r_'+b]<=15).astype(int))*(g.loss-15)
                    n=pd.Series(1,index=g.index)
                else:
                    v=(g['k_'+a].astype(int)-g['k_'+b].astype(int))*g.loss
                    n=g['k_'+a].astype(int)
                gains[h,k,metric]=(v,n)
                diff=v.groupby(g.month).sum()
                for m,s in diff.items():monthly.append(dict(month=m,h=h,k=k,metric=metric,delta=s/n[g.month==m].sum()))
                lo,hi=blocks(pd.DataFrame({'v':v,'n':n}),reps=2200)
                intervals.append(dict(year=year,telemetry=h,forecast=k,metric=metric,contrast='added_feed',n=len(g),delta=v.sum()/n.sum(),lo=lo,hi=hi,wins=(diff>0).sum(),months=len(diff)))
    for metric in ['brier','cost15','rank70']:
        for lbl,one,two in [('update_feed_with_stale_local',(8,10),(8,8)),('update_feed_with_fresh_local',(10,10),(10,8)),('extra_feed_value_if_stale_local',(8,10),(10,10))]:
            v,n=gains[*one,metric]; w,_=gains[*two,metric]
            # Rank counts identical at month level, use first reference count in block resamples.
            delta=v-w
            lo,hi=blocks(pd.DataFrame({'v':delta,'n':n}),reps=2200)
            dif=delta.groupby(g.month).sum()
            intervals.append(dict(year=year,telemetry=one[0],forecast=one[1],metric=metric,contrast=lbl,n=len(g),delta=delta.sum()/n.sum(),lo=lo,hi=hi,wins=(dif>0).sum(),months=len(dif)))
pd.DataFrame(monthly).to_csv(R/'results/relative_timing_months.csv',index=False)
pd.DataFrame(intervals).to_csv(R/'results/relative_timing.csv',index=False)
print('factorial rows',len(P))

