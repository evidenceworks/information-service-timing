"""Fixed-score uncertainty sensitivity for the matched two-task experiment.

No fitting, model selection or new outcomes. Usage:
python extension_block_sensitivity.py PREDICTIONS_CSV_GZ OUTPUT_CSV
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def run(source,out):
 s=pd.read_csv(source,float_precision='round_trip');s['quarter']=pd.to_datetime(s.quarter,utc=True);s=s.set_index('quarter').sort_index()
 assert len(s)==28202 and s.index.is_unique
 day=pd.date_range('2026-01-01','2026-10-31',tz='UTC');n=len(day);draws=12000
 tags=['t8f0','t8f10','t10f0','t10f10'];cs={'interaction':np.array([1,-1,-1,1]),'refresh_vs_augmentation':np.array([0,1,-1,0])}
 records=[]
 for policy,metric in [('rank','mae'),('prior','cost15'),('risk15','cost15')]:
  series={};point={}
  for t in [8,10]:
   cells=[]
   for tag in tags:
    k=s[f'{policy}{t}_{tag}'].to_numpy();loss=s[f'loss{t}'].to_numpy()
    num=k*loss if metric=='mae' else np.where(k,loss,15)
    den=k.astype(int) if metric=='mae' else np.ones(len(k))
    a=pd.DataFrame({'num':num,'den':den},index=s.index).groupby(s.index.normalize()).sum().reindex(day,fill_value=0).to_numpy();cells.append(a)
   series[t]=np.stack(cells,axis=1);z=series[t].sum(axis=0);point[t]=z[:,0]/z[:,1]
  for kind,seed in [('14day',260114),('month',260110)]:
   rng=np.random.default_rng(seed)
   if kind=='14day':
    ix=((rng.integers(0,n,(draws,(n+13)//14))[...,None]+np.arange(14))%n).reshape(draws,-1)[:,:n]
    arrays=series
   else:
    arrays={t:np.stack([series[t][day.month==m].sum(axis=0) for m in range(1,11)]) for t in [8,10]}
    ix=rng.integers(0,10,(draws,10))
   boot={}
   for t in [8,10]:
    bb=[]
    for pos in range(0,draws,500):
     z=arrays[t][ix[pos:pos+500]].sum(axis=1);assert (z[:,:,1]>0).all();bb.append(z[:,:,0]/z[:,:,1])
    boot[t]=np.concatenate(bb)
    for name,v in cs.items():
     lo,hi=np.quantile(boot[t]@v,[.025,.975]);records.append(dict(target=str(t),policy=policy,metric=metric,contrast=name,resampling=kind,estimate=float(point[t]@v),lo=lo,hi=hi,draws=draws,seed=seed))
   for name,v in cs.items():
    lo,hi=np.quantile((boot[10]-boot[8])@v,[.025,.975]);records.append(dict(target='10_minus_8',policy=policy,metric=metric,contrast=name,resampling=kind,estimate=float((point[10]-point[8])@v),lo=lo,hi=hi,draws=draws,seed=seed))
 result=pd.DataFrame(records);out.parent.mkdir(parents=True,exist_ok=True);result.to_csv(out,index=False)
 print(result.query('target=="10"').to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.source,a.output)
