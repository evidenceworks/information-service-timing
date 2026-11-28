"""Targeted full-product and price-only checks, matched current-price task."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

def rank(s,idx):
 a=np.zeros(len(s),bool);a[np.lexsort((-idx.asi8,s))[:round(.7*len(s))]]=True;return a

def load(path,rt=False):
 d=pd.read_csv(path,float_precision='round_trip' if rt else None); d['quarter']=pd.to_datetime(d.quarter,utc=True);return d.set_index('quarter').sort_index()

def run(root,out):
 out.mkdir(parents=True,exist_ok=True)
 dirs={'default':root/'extensions/current_reference/data/matched_target_predictions_2026.csv.gz','round_trip':next((root/'extensions/parser_sensitivity').rglob('*predictions*2026*.csv.gz'))}
 print(dirs,flush=True)
 rng=np.random.default_rng(263303);days=pd.date_range('2026-01-01','2026-10-31',tz='UTC');N=len(days);nrep=12000
 starts=rng.integers(0,N,(nrep,(N+6)//7));idx=((starts[...,None]+np.arange(7))%N).reshape(nrep,-1)[:,:N];weights=np.zeros((nrep,N),dtype=np.int16);np.add.at(weights,(np.arange(nrep)[:,None],idx),1)
 all_levels=[];all_contrasts=[];all_months=[];all_windows=[]
 for v,source in dirs.items():
  d=load(root/'data/quarters.csv.gz',v=='round_trip'); s=load(source,True);assert len(s)==28202 and s.index.max()<pd.Timestamp('2026-11-01',tz='UTC')
  d['y']=(d.final_si<=0).astype(float).where(d.final_si.notna())
  for h in (8,10):
   d[f'loss{h}']=(d[f'price{h}']-d.final_price).abs();d[f'absprice{h}']=d[f'price{h}'].abs()
   for c in ('si','momentum','ace'):d[f'x_{c}{h}']=np.arcsinh(d[f'{c}{h}']/50)
   p=d[f'short{h}'].clip(.001,.999); d[f'logodds{h}']=np.log(p/(1-p))
  needed=['y','loss8','loss10','absprice8','absprice10','range8','range10','gap8','gap10']+[f'x_{c}{h}' for h in (8,10) for c in ('si','momentum','ace')]+['logodds8','logodds10']
  d=d.dropna(subset=needed);assert d.state8.eq('valid').all() and d.state10.eq('valid').all()
  assert d.loc['2026'].index.equals(s.index)
  assert np.allclose(d.loc[s.index,'loss10'],s.loss10,rtol=0,atol=1e-9)
  full=[f'bin{i}' for i in range(6)]+['point_si']; price=['gap10','range10','absprice10']
  new=['price_only','t8full','t10full']; base=['t8f0','t8f10','t10f0','t10f10']; tags=base+new
  for m in s.month.unique():
   T=pd.Timestamp(m+'-01',tz='UTC');C=T-pd.DateOffset(months=1)
   tr=d.loc[(d.index>=C-pd.Timedelta(days=180))&(d.index<C-pd.Timedelta(days=30))];cal=d.loc[(d.index>=C-pd.Timedelta(days=30))&(d.index<C)];te=d.loc[(d.index>=T)&(d.index<T+pd.DateOffset(months=1))]
   assert all(np.isfinite(x[full].to_numpy()).all() for x in [tr,cal,te]);assert te.index.equals(s[s.month==m].index)
   for tag in new:
    h=8 if tag=='t8full' else 10
    cols=price if tag=='price_only' else [f'x_{c}{h}' for c in ('si','momentum','ace')]+['logodds10']+price+full
    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,learning_rate=.06,early_stopping=False,random_state=2511)
    model.fit(tr[cols],tr.loss10);r=model.predict(te[cols]);q=float(np.quantile(model.predict(cal[cols]),.7))
    s.loc[te.index,'r10_'+tag]=r
    for pol,keep in [('rank',rank(r,te.index)),('prior',r<=q),('risk15',r<=15)]:s.loc[te.index,pol+'10_'+tag]=keep
    all_windows.append(dict(variant=v,month=m,tag=tag,train_n=len(tr),cal_n=len(cal),test_n=len(te),prior_threshold=q))
   print(v,m,len(te),flush=True)
  # Reuse original baseline actions and predictions unchanged. Recompute new actions before comparing.
  for pol in ('rank','prior','risk15'):
   metrics={}
   for tag in tags:
    k=s[pol+'10_'+tag].astype(bool).to_numpy();loss=s.loss10.to_numpy()
    if pol=='rank':assert k.sum()==19741
    for met,num,den in [('mae',k*loss,k.astype(int)),('cost15',np.where(k,loss,15),np.ones(len(k)))]:
     a=pd.DataFrame({'num':num,'den':den},index=s.index).resample('D').sum().reindex(days,fill_value=0).to_numpy(); b=weights@a; metrics[tag,met]=(num.sum()/den.sum(),b[:,0]/b[:,1])
    all_levels.append(dict(variant=v,policy=pol,tag=tag,n=len(k),retained=int(k.sum()),mae=loss[k].mean(),cost15=np.where(k,loss,15).mean(),tail100=int((loss[k]>100).sum())))
    for m,g in s.groupby('month'):
     j=g[pol+'10_'+tag].astype(bool); e=g.loss10;all_months.append(dict(variant=v,month=m,policy=pol,tag=tag,n=len(g),retained=int(j.sum()),mae=e[j].mean(),cost15=np.where(j,e,15).mean(),tail100=int((e[j]>100).sum())))
   comparisons={'refresh_over_full_old':('t8full','t10f0'),'full_over_short_old':('t8f10','t8full'),'full_over_short_current':('t10f10','t10full'),'refresh_over_short_old':('t8f10','t10f0'),'refresh_over_price_only':('price_only','t10f0'),'full_old_over_price_only':('price_only','t8full'),'refresh_over_full_current':('t10full','t10f0')}
   for name,(a,b) in comparisons.items():
    for met in ('mae','cost15'):
     p1,b1=metrics[a,met];p2,b2=metrics[b,met];lo,hi=np.quantile(b1-b2,[.025,.975]);all_contrasts.append(dict(variant=v,policy=pol,metric=met,contrast=name,estimate=p1-p2,lo=lo,hi=hi))
  cols=['month','loss10']+[f'{p}10_{t}' for p in ('r','rank','prior','risk15') for t in tags]
  s[cols].to_csv(out/(v+'_predictions.csv.gz'),compression={'method':'gzip','mtime':0,'compresslevel':5})
 for name,records in [('levels',all_levels),('contrasts',all_contrasts),('monthly',all_months),('thresholds',all_windows)]:pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
 (out/'metadata.json').write_text(json.dumps({'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'n':28202,'fits':60,'draws':nrep,'seed':263303,'source_predictions':{v:hashlib.sha256(p.read_bytes()).hexdigest() for v,p in dirs.items()},'panel_sha256':hashlib.sha256((root/'data/quarters.csv.gz').read_bytes()).hexdigest()},indent=2))
 print(pd.DataFrame(all_contrasts).query("policy=='rank' and metric=='mae'").to_string(index=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.root,a.out)
