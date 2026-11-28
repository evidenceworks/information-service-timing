"""Transparent counterfactual on information timing. Same labeled quarters, same response and same fits."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from exchanges import blocks,mask

root=Path(__file__).resolve().parents[1]
Q=pd.read_csv(root/'data/quarters.csv.gz',parse_dates=['quarter']).set_index('quarter')
out=[];summ=[];strata=[]
for deadline in [5,10,14]:
    d=pd.DataFrame(index=Q.index)
    d['short']=(Q.final_si<=0).astype(float).where(Q.final_si.notna())
    d['now']=Q[f'si{deadline}']
    d['gap']=Q[f'gap{deadline}']
    d['loss']=(Q[f'price{deadline}']-Q.final_price).abs()
    d['si']=np.arcsinh(d.now/50)
    d['trend']=np.arcsinh(Q[f'momentum{deadline}']/50)
    d['ace']=np.arcsinh(Q[f'ace{deadline}']/50)
    d['p_raw']=Q[f'short{deadline}']
    # Only the logit transform is clipped; input validation precedes this.
    p=d.p_raw.clip(.001,.999)
    d['logodds']=np.log(p/(1-p))
    d=d.dropna().copy()
    for m in list(pd.period_range('2025-07','2026-10',freq='M').astype(str))+['2024-10','2024-11','2024-12']:
        first=pd.Timestamp(m+'-01',tz='UTC')
        cut=first-pd.DateOffset(months=1)
        tr=d[(d.index>=cut-pd.Timedelta(days=180))&(d.index<cut-pd.Timedelta(days=30))]
        te=d[(d.index>=first)&(d.index<first+pd.DateOffset(months=1))].copy()
        assert tr.index.max()<te.index.min()
        for key,cols in [('level',['si']),('trajectory',['si','trend','ace']),('official',['logodds']),('joint',['si','trend','ace','logodds'])]:
            model=LogisticRegression(C=1,max_iter=150).fit(tr[cols],tr.short)
            te[key]=model.predict_proba(te[cols])[:,1]
        te['deadline']=deadline;te['month']=m
        for k in ['level','trajectory','official','joint','p_raw']:
            te['money_'+k]=np.where(te.now<=0,1-te[k],te[k])*te.gap
            te['keep_'+k]=mask(te,'money_'+k,.7)
        out.append(te)
P=pd.concat(out).sort_index()
P[['deadline','month','short','gap','loss','p_raw','level','trajectory','official','joint']+[c for c in P if c.startswith('keep_')]].to_csv(root/'data/physical_scores.csv.gz',compression={'method':'gzip','mtime':0,'compresslevel':5})
print('physical rows',len(P))
