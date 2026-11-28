"""Paired target-transport sensitivity for the original fixed-P8 policies.

This preserves every source prediction and rank-70 action. It rescales neither
features nor targets and fits no estimator. It asks whether the P8-trained
selections have the same addition interaction when assessed on P10 discrepancy.
The new estimand is diagnostic policy transport, not an optimized P10 factorial.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

TAGS = ['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
SEED = 825110
DRAWS = 12000
BLOCK = 7
CONTRASTS = {
 'forecast_addition_older': {'t8f0':1,'t8f10':-1},
 'forecast_addition_current': {'t10f0':1,'t10f10':-1},
 'addition_interaction': {'t8f0':1,'t8f10':-1,'t10f0':-1,'t10f10':1},
 'forecast_update_older': {'t8f8':1,'t8f10':-1},
 'forecast_update_current': {'t10f8':1,'t10f10':-1},
 'update_interaction': {'t8f8':1,'t8f10':-1,'t10f8':-1,'t10f10':1},
 'local_refresh_only': {'t8f0':1,'t10f0':-1},
 'refresh_advantage_over_augmentation': {'t8f10':1,'t10f0':-1},
}

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(p):
 d=pd.read_csv(p,float_precision='round_trip')
 d['quarter']=pd.to_datetime(d.quarter,utc=True)
 d=d.set_index('quarter').sort_index()
 assert d.index.is_unique
 return d

def run(root,out):
 out.mkdir(parents=True,exist_ok=True)
 pred=load(root/'data/relative_timing.csv.gz')
 pred=pred.loc[pred.index.year==2026]
 panel=load(root/'data/quarters.csv.gz').loc[pred.index]
 assert len(pred)==28204
 assert pred.index.min()==pd.Timestamp('2026-01-01',tz='UTC')
 assert pred.index.max()<pd.Timestamp('2026-11-01',tz='UTC')
 assert panel[['price8','price10','final_price']].notna().all().all()
 e={ref:(panel[column]-panel.final_price).abs() for ref,column in [('P8','price8'),('P10','price10')]}
 np.testing.assert_allclose(e['P8'],pred.loss,atol=1e-10,rtol=1e-12)
 masks={}
 for tag in TAGS:
  saved=pred['k_'+tag].astype(bool)
  rebuilt=pd.Series(False,index=pred.index)
  for _,g in pred.groupby('month',sort=True):
   order=np.lexsort((-g.index.asi8,g['r_'+tag].to_numpy()))
   rebuilt.loc[g.index[order[:round(.7*len(g))]]]=True
  assert saved.equals(rebuilt),(tag,int((saved!=rebuilt).sum()))
  assert int(saved.sum())==19743
  masks[tag]=saved
 daily={}
 for tag,m in masks.items():
  daily[tag+'_n']=m.astype(int)
  for ref in e:daily[tag+'_'+ref+'_sum']=m*e[ref]
 days=pd.DataFrame(daily).resample('D').sum()
 assert len(days)==304 and days.index.min()==pd.Timestamp('2026-01-01',tz='UTC')
 rng=np.random.default_rng(SEED)
 starts=rng.integers(0,len(days),(DRAWS,(len(days)+BLOCK-1)//BLOCK))
 sampled=((starts[...,None]+np.arange(BLOCK))%len(days)).reshape(DRAWS,-1)[:,:len(days)]
 weights=np.zeros((DRAWS,len(days)),dtype=np.int16)
 np.add.at(weights,(np.arange(DRAWS)[:,None],sampled),1)
 assert np.all(weights.sum(axis=1)==len(days))
 boot=weights@days.to_numpy()
 col={n:i for i,n in enumerate(days.columns)}
 cell=[];means={};bootmeans={}
 for ref in e:
  means[ref]={};bootmeans[ref]={}
  for tag,m in masks.items():
   means[ref][tag]=float(e[ref][m].mean())
   bootmeans[ref][tag]=boot[:,col[tag+'_'+ref+'_sum']]/boot[:,col[tag+'_n']]
   cell.append(dict(reference=ref,tag=tag,n=len(pred),retained=int(m.sum()),mae=means[ref][tag],tail100=int((e[ref][m]>100).sum())))
 result=[];point={};draws={}
 for ref in ['P8','P10']:
  point[ref]={};draws[ref]={}
  for name,c in CONTRASTS.items():
   value=sum(v*means[ref][t] for t,v in c.items())
   sim=sum(v*bootmeans[ref][t] for t,v in c.items())
   point[ref][name]=value;draws[ref][name]=sim
   lo,hi=np.quantile(sim,[.025,.975])
   result.append(dict(reference=ref,contrast=name,estimate=value,lo7=lo,hi7=hi,draws=DRAWS,seed=SEED,block_days=BLOCK))
 for name in CONTRASTS:
  value=point['P10'][name]-point['P8'][name]
  sim=draws['P10'][name]-draws['P8'][name]
  lo,hi=np.quantile(sim,[.025,.975])
  result.append(dict(reference='P10_minus_P8',contrast=name,estimate=value,lo7=lo,hi7=hi,draws=DRAWS,seed=SEED,block_days=BLOCK))
 pd.DataFrame(cell).to_csv(out/'transport_cells.csv',index=False)
 pd.DataFrame(result).to_csv(out/'transport_contrasts.csv',index=False)
 days.rename_axis('day').to_csv(out/'transport_daily.csv')
 np.testing.assert_allclose(point['P8']['addition_interaction'],.15909380539938933,atol=1e-12,rtol=1e-12)
 # Independent equality to each previously reported reference-substitution point.
 old=pd.read_csv(root/'reference/reference_substitution.csv').set_index('tag')
 for tag in TAGS:
  np.testing.assert_allclose(means['P8'][tag]-means['P10'][tag],old.loc[tag,'substitution_gain'],atol=1e-12,rtol=1e-12)
 metadata=dict(estimand='Target transport of unchanged P8-trained rank-70 masks',new_target='Absolute discrepancy of P10 against the same validated settlement outcome',original_target='Absolute discrepancy of P8 against that outcome',date_bounds=[str(pred.index.min()),str(pred.index.max())],n=len(pred),days=len(days),retained_per_cell=19743,seed=SEED,draws=DRAWS,block_days=BLOCK,resampling='Common circular calendar-day block weights; cell-specific selected denominators recomputed in every draw',scope='Exploratory, conditional on fitted scores, fixed actions and existing selected specification; no retraining, re-ranking or post-October outcomes',pointwise_intervals=True,sources={p:sha(root/p) for p in ['data/relative_timing.csv.gz','data/quarters.csv.gz','reference/reference_substitution.csv']},code_sha256=sha(Path(__file__)))
 (out/'transport_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
 print(pd.DataFrame(result).to_string(index=False))

if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--output',type=Path)
 a=ap.parse_args();run(a.root,a.output or a.root/'results')
