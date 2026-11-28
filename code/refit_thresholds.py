"""Re-fit retrospective 2026 factorial from the supplied panel and test prior-calibrated thresholds.
No original or frozen estimator loaded or altered. No evaluation data after October 2026.
Usage: python code/refit_thresholds.py default [output_dir]
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,zipfile
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
R=Path(__file__).resolve().parents[1]
variant=sys.argv[1] if len(sys.argv)>1 else 'default'
assert variant in ('default','roundtrip')
out=Path(sys.argv[2]) if len(sys.argv)>2 else R/'refit'/variant
out.mkdir(parents=True,exist_ok=True)
kw={'float_precision':'round_trip'} if variant=='roundtrip' else {}
d=pd.read_csv(R/'data/quarters.csv.gz',**kw)
P=pd.read_csv(R/'data/relative_timing.csv.gz',**kw)
for x in [d,P]:x['quarter']=pd.to_datetime(x.quarter,utc=True);x.set_index('quarter',inplace=True)
d['y']=(d.final_si<=0).astype(float).where(d.final_si.notna());d['loss']=(d.price8-d.final_price).abs();d['absprice8']=d.price8.abs()
for h in [8,10]:
    for c in ['si','momentum','ace']:d[f'x_{c}{h}']=np.arcsinh(d[f'{c}{h}']/50)
    p=d[f'short{h}'].clip(.001,.999);d[f'logodds{h}']=np.log(p/(1-p))
needed=['y','loss','absprice8','range8','gap8']+[f'x_{c}{h}' for h in [8,10] for c in ['si','momentum','ace']]+['logodds8','logodds10']
d=d.dropna(subset=needed);rows=[];all_scores=[];stats=[];tags=['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
for m in pd.period_range('2026-01','2026-10',freq='M').astype(str):
    T=pd.Timestamp(m+'-01',tz='UTC');C=T-pd.DateOffset(months=1);tr=d[(d.index>=C-pd.Timedelta(days=180))&(d.index<C-pd.Timedelta(days=30))];cal=d[(d.index>=C-pd.Timedelta(days=30))&(d.index<C)];te=d[(d.index>=T)&(d.index<T+pd.DateOffset(months=1))];old=P.loc[te.index]
    assert old.index.equals(te.index) and tr.index.max()<cal.index.min()<cal.index.max()<te.index.min()
    scores=te[['loss','y']].copy();scores['month']=m
    for h in [8,10]:
        for k in [0,8,10]:
            t=f't{h}f{k}';cols=[f'x_{c}{h}' for c in ['si','momentum','ace']]+([f'logodds{k}'] if k else []);a=cols+['gap8','range8','absprice8']
            lr=LogisticRegression(max_iter=150).fit(tr[cols],tr.y)
            gb=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,learning_rate=.06,early_stopping=False,random_state=2511).fit(tr[a],tr.loss)
            p=lr.predict_proba(te[cols])[:,1];r=gb.predict(te[a]);calr=gb.predict(cal[a]);th=float(np.quantile(calr,.7));keep=r<=th;rank=np.zeros(len(te),bool);order=np.lexsort((-te.index.asi8,r));rank[order[:round(.7*len(te))]]=True
            scores[f'p_{t}']=p;scores[f'r_{t}']=r;scores[f'prior_{t}']=keep;scores[f'rank_{t}']=rank
            rows.append(dict(month=m,tag=t,train_n=len(tr),cal_n=len(cal),test_n=len(te),train_end=str(tr.index.max()),cal_end=str(cal.index.max()),threshold=th,prior_kept=int(keep.sum()),prior_mae=te.loss[keep].mean(),prior_tail100=int((te.loss[keep]>100).sum()),prior_cost15=np.where(keep,te.loss,15).mean(),rank_kept=int(rank.sum()),rank_mae=te.loss[rank].mean(),rank_mask_disagreements=int((rank!=old[f'k_{t}'].to_numpy()).sum()),risk_max_abs_diff=float(np.max(np.abs(r-old[f'r_{t}']))),prob_max_abs_diff=float(np.max(np.abs(p-old[f'p_{t}']))),sklearn_version=sklearn.__version__))
    all_scores.append(scores);print(m,flush=True)
S=pd.concat(all_scores);rows=pd.DataFrame(rows);rows.to_csv(out/'refit_monthly.csv',index=False);S.to_csv(out/'refit_predictions_2026.csv.gz',compression={'method':'gzip','mtime':0,'compresslevel':5})
for t in tags:
    for policy in ['prior','rank','cost15']:
        keep=S[f'{policy}_{t}'].to_numpy() if policy!='cost15' else S[f'r_{t}'].to_numpy()<=15
        stats.append(dict(tag=t,policy=policy,n=len(S),kept=int(keep.sum()),coverage=keep.mean(),mae=S.loss[keep].mean(),tail100=int((S.loss[keep]>100).sum()),cost15=np.where(keep,S.loss,15).mean()))
a=pd.DataFrame(stats);a.to_csv(out/'refit_policy_levels.csv',index=False)
# Paired exact denominator inference for calibrated policy. Coverage is not matched on test data.
from numpy.random import default_rng
outrows=[]
for policy in ['prior','rank','cost15']:
    for metric in ['retained_mae','cost15','coverage']:
        nums=[];dens=[]
        for t in tags:
            keep=S[f'{policy}_{t}'].to_numpy() if policy!='cost15' else S[f'r_{t}'].to_numpy()<=15
            if metric=='retained_mae':num=keep*S.loss;den=keep
            elif metric=='cost15':num=np.where(keep,S.loss,15);den=np.ones(len(S))
            else:num=keep;den=np.ones(len(S))
            nums.append(num);dens.append(den)
        frame=pd.DataFrame(np.column_stack(nums+dens),index=S.index);ar=frame.resample('D').sum().to_numpy();n=len(ar);rng=default_rng(74151);starts=rng.integers(0,n,(12000,(n+6)//7));ix=((starts[...,None]+np.arange(7))%n).reshape(12000,-1)[:,:n];w=np.zeros((12000,n),dtype=np.int16);np.add.at(w,(np.arange(12000)[:,None],ix),1)
        def get(a):
            A,B,C,D,E,F=np.moveaxis(a[...,:6]/a[...,6:],-1,0);return {'add_stale':A-C,'add_fresh':D-F,'interaction':A-C-D+F,'update_interaction':B-C-E+F,'local_refresh_vs_forecast':C-D}
        p=get(ar.sum(0));q=get(w@ar)
        for c,x in p.items():lo,hi=np.quantile(q[c],[.025,.975]);outrows.append(dict(policy=policy,metric=metric,contrast=c,point=x,lo7=lo,hi7=hi,reps=12000))
pd.DataFrame(outrows).to_csv(out/'refit_policy_contrasts.csv',index=False)
print('max risk drift',rows.risk_max_abs_diff.max(),'max probability drift',rows.prob_max_abs_diff.max(),'mask mismatches',rows.rank_mask_disagreements.sum());print(a.to_string(index=False));print(pd.DataFrame(outrows).query('policy=="prior"').to_string(index=False))
