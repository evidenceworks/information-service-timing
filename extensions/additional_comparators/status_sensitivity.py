"""Quality-flag sensitivity for the same P10 task, without selecting a favorable fit."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from full_product_matched import load,rank

def run(root,prev,out):
 out.mkdir(parents=True,exist_ok=True);days=pd.date_range('2026-01-01','2026-10-31',tz='UTC');N=len(days);B=12000;rng=np.random.default_rng(263304);starts=rng.integers(0,N,(B,(N+6)//7));ix=((starts[...,None]+np.arange(7))%N).reshape(B,-1)[:,:N];W=np.zeros((B,N),np.int16);np.add.at(W,(np.arange(B)[:,None],ix),1)
 levels=[]; contrasts=[]; thresholds=[]
 for v in ['default','round_trip']:
  d=load(root/'data/quarters.csv.gz',v=='round_trip');s=load(prev/(v+'_predictions.csv.gz'),True)
  for h in [8,10]:
   d[f'loss{h}']=(d[f'price{h}']-d.final_price).abs();d[f'absprice{h}']=d[f'price{h}'].abs();p=d[f'short{h}'].clip(.001,.999);d[f'logodds{h}']=np.log(p/(1-p))
   for c in ('si','momentum','ace'):d[f'x_{c}{h}']=np.arcsinh(d[f'{c}{h}']/50)
  needed=['final_si','loss8','loss10','absprice8','absprice10','range8','range10','gap8','gap10']+[f'x_{c}{h}' for h in [8,10] for c in ('si','momentum','ace')]+['logodds8','logodds10'];d=d.dropna(subset=needed)
  # The flag at the evaluated price's minute is common to every configuration. Unknown statuses are retained as a separate code; test period has exactly two labels.
  d['flag_issue']=d.status10.eq('dataissue').astype(float);d['flag_other']=(~d.status10.isin(['dataissue','notvalidated'])).astype(float)
  assert d.loc['2026'].index.equals(s.index);s['status10']=d.loc[s.index,'status10'];assert set(s.status10)=={'dataissue','notvalidated'}
  price=['gap10','range10','absprice10','flag_issue','flag_other'];full=[f'bin{j}' for j in range(6)]+['point_si'];tags=['t8short_flag','t8full_flag','t10local_flag']
  for m in s.month.unique():
   T=pd.Timestamp(m+'-01',tz='UTC');C=T-pd.DateOffset(months=1);tr=d.loc[(d.index>=C-pd.Timedelta(days=180))&(d.index<C-pd.Timedelta(days=30))];ca=d.loc[(d.index>=C-pd.Timedelta(days=30))&(d.index<C)];te=d.loc[(d.index>=T)&(d.index<T+pd.DateOffset(months=1))];assert te.index.equals(s[s.month==m].index)
   for tag in tags:
    h=10 if tag=='t10local_flag' else 8
    cols=[f'x_{c}{h}' for c in ('si','momentum','ace')]+price+(['logodds10'] if h==8 else [])+(full if tag=='t8full_flag' else [])
    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,learning_rate=.06,early_stopping=False,random_state=2511);model.fit(tr[cols],tr.loss10);r=model.predict(te[cols]);q=float(np.quantile(model.predict(ca[cols]),.7));s.loc[te.index,'r10_'+tag]=r
    for pol,k in [('rank',rank(r,te.index)),('prior',r<=q),('risk15',r<=15)]:s.loc[te.index,pol+'10_'+tag]=k
    thresholds.append(dict(variant=v,month=m,tag=tag,threshold=q,train_n=len(tr),cal_n=len(ca),test_n=len(te)))
  for status in ['all','notvalidated','dataissue']:
   z=s if status=='all' else s[s.status10==status].copy()
   # Restricted-cohort rankings recompute the same monthly quotas within each observed source status, from archived scores. This is not a refit on the status stratum.
   policies=['rank','prior','risk15'] if status=='all' else ['rank']
   group=['t8f10','t8full','t10f0']+tags
   for pol in policies:
    met={}
    for tag in group:
     if pol=='rank' and status!='all':
      keep=pd.Series(False,index=z.index)
      for m,g in z.groupby('month'):keep.loc[g.index]=rank(g['r10_'+tag].to_numpy(),g.index)
      k=keep.to_numpy()
     else:k=z[pol+'10_'+tag].astype(bool).to_numpy()
     loss=z.loss10.to_numpy();levels.append(dict(variant=v,status=status,policy=pol,tag=tag,n=len(z),retained=int(k.sum()),mae=loss[k].mean(),cost15=np.where(k,loss,15).mean(),tail100=int((loss[k]>100).sum())))
     for metric,num,den in [('mae',loss*k,k.astype(int)),('cost15',np.where(k,loss,15),np.ones(len(k)))]:
      a=pd.DataFrame({'num':num,'den':den},index=z.index).resample('D').sum().reindex(days,fill_value=0).to_numpy();b=W@a;assert (b[:,1]>0).all();met[tag,metric]=(num.sum()/den.sum(),b[:,0]/b[:,1])
    for name,a,b in [('refresh_over_short','t8f10','t10f0'),('refresh_over_full','t8full','t10f0'),('refresh_over_short_flag','t8short_flag','t10local_flag'),('refresh_over_full_flag','t8full_flag','t10local_flag')]:
     for metric in ['mae','cost15']:
      x,xb=met[a,metric];y,yb=met[b,metric];l,u=np.quantile(xb-yb,[.025,.975]);contrasts.append(dict(variant=v,status=status,policy=pol,metric=metric,contrast=name,estimate=x-y,lo=l,hi=u))
  s[['month','loss10','status10']+[f'{p}10_{t}' for t in tags for p in ['r','rank','prior','risk15']]].to_csv(out/(v+'_status_predictions.csv.gz'),compression={'method':'gzip','mtime':0,'compresslevel':5});print(v,'complete',flush=True)
 for k,v in [('status_levels',levels),('status_contrasts',contrasts),('status_thresholds',thresholds)]:pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False)
 print(pd.DataFrame(contrasts).query('policy=="rank" and metric=="mae"').to_string(index=False));print(pd.DataFrame(contrasts).query('status=="all" and policy!="rank" and metric=="cost15"').to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('previous',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.root,a.previous,a.output)
