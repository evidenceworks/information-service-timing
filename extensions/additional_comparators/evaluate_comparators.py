"""Reconstruct complete-product and quality-status comparisons from saved scores.
No fitting or network. Positive estimates favor the named alternative.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
DAYS=pd.date_range('2026-01-01','2026-10-31',tz='UTC'); B=12000

def read(p):
 a=pd.read_csv(p,float_precision='round_trip');a['quarter']=pd.to_datetime(a.quarter,utc=True);return a.set_index('quarter').sort_index()
def boot(seed):
 n=len(DAYS);rng=np.random.default_rng(seed);s=rng.integers(0,n,(B,(n+6)//7));i=((s[...,None]+np.arange(7))%n).reshape(B,-1)[:,:n];w=np.zeros((B,n),np.int16);np.add.at(w,(np.arange(B)[:,None],i),1);return w
def ranked(z,tag):
 mask=pd.Series(False,index=z.index)
 for _,g in z.groupby('month'):
  ordered=g.sort_index(ascending=False).sort_values('r10_'+tag,kind='stable');mask.loc[ordered.index[:round(.7*len(g))]]=True
 return mask.to_numpy()
def compare(actual,reference,keys):
 a=actual.sort_values(keys).reset_index(drop=True);b=reference.sort_values(keys).reset_index(drop=True)
 assert list(a)==list(b) and a.shape==b.shape
 mx=0
 for c in a.columns:
  if pd.api.types.is_numeric_dtype(b[c]):
   v=np.asarray(a[c],float);w=np.asarray(b[c],float);assert np.allclose(v,w,rtol=0,atol=1e-10,equal_nan=True),(c, np.nanmax(abs(v-w)));mx=max(mx,float(np.nanmax(abs(v-w))))
  else:assert a[c].astype(str).equals(b[c].astype(str)),c
 return {'rows':len(a),'maximum_absolute_difference':mx}
def run(root,out):
 out.mkdir(parents=True,exist_ok=True);ext=root/'extensions/additional_comparators';p=ext/'product';q=ext/'status';panel=read(root/'data/quarters.csv.gz')
 P=['t8f0','t8f10','t10f0','t10f10','price_only','t8full','t10full']; S=['t8f10','t8full','t10f0','t8short_flag','t8full_flag','t10local_flag']; newp=P[4:];news=S[3:]
 PC={'refresh_over_full_old':('t8full','t10f0'),'full_over_short_old':('t8f10','t8full'),'full_over_short_current':('t10f10','t10full'),'refresh_over_short_old':('t8f10','t10f0'),'refresh_over_price_only':('price_only','t10f0'),'full_old_over_price_only':('price_only','t8full'),'refresh_over_full_current':('t10full','t10f0')}
 SC={'refresh_over_short':('t8f10','t10f0'),'refresh_over_full':('t8full','t10f0'),'refresh_over_short_flag':('t8short_flag','t10local_flag'),'refresh_over_full_flag':('t8full_flag','t10local_flag')}
 outputs={}; masks=0
 for kind,folder,tags,added,comps,seed in [('product',p,P,newp,PC,263303),('status',q,S,news,SC,263304)]:
  w=boot(seed);lev=[];ctr=[];mon=[];thr=pd.read_csv(folder/('thresholds.csv' if kind=='product' else 'status_thresholds.csv'),float_precision='round_trip');tc='prior_threshold' if kind=='product' else 'threshold'
  for v in ['default','round_trip']:
   base=read(p/(v+'_predictions.csv.gz'));d=base if kind=='product' else base.join(read(q/(v+'_status_predictions.csv.gz')).drop(columns=['month','loss10']))
   assert len(d)==28202 and d.index.is_unique;assert np.allclose(d.loss10,(panel.loc[d.index,'price10']-panel.loc[d.index,'final_price']).abs(),rtol=0,atol=1e-9)
   if kind=='status':assert d.status10.equals(panel.loc[d.index,'status10'])
   for tag in added:
    s=d['r10_'+tag];qv=d.month.map(thr[(thr.variant==v)&(thr.tag==tag)].set_index('month')[tc]);assert qv.notna().all();assert np.array_equal(ranked(d,tag),d['rank10_'+tag].to_numpy());assert np.array_equal((s<=qv).to_numpy(),d['prior10_'+tag].to_numpy());assert np.array_equal((s<=15).to_numpy(),d['risk1510_'+tag].to_numpy());masks+=3
   for status in (['all'] if kind=='product' else ['all','notvalidated','dataissue']):
    z=d if status=='all' else d[d.status10==status];
    for pol in (['rank','prior','risk15'] if status=='all' else ['rank']):
     m={}
     for tag in tags:
      k=ranked(z,tag) if status!='all' else z[pol+'10_'+tag].to_numpy().astype(bool);loss=z.loss10.to_numpy(); rec=dict(variant=v,policy=pol,tag=tag,n=len(z),retained=int(k.sum()),mae=loss[k].mean(),cost15=np.where(k,loss,15).mean(),tail100=int((loss[k]>100).sum()));
      if kind=='status':rec={'variant':v,'status':status,**{a:b for a,b in rec.items() if a!='variant'}}
      lev.append(rec)
      for metric,num,den in [('mae',loss*k,k.astype(int)),('cost15',np.where(k,loss,15),np.ones(len(k)))]:
       daily=pd.DataFrame({'num':num,'den':den},index=z.index).groupby(z.index.normalize()).sum().reindex(DAYS,fill_value=0).to_numpy();draw=w@daily;assert (draw[:,1]>0).all();m[tag,metric]=(num.sum()/den.sum(),draw[:,0]/draw[:,1])
      if kind=='product':
       for month,g in z.groupby('month'):
        a=g[pol+'10_'+tag].astype(bool);e=g.loss10;mon.append(dict(variant=v,month=month,policy=pol,tag=tag,n=len(g),retained=int(a.sum()),mae=e[a].mean(),cost15=np.where(a,e,15).mean(),tail100=int((e[a]>100).sum())))
     for name,(a,b) in comps.items():
      for metric in ['mae','cost15']:
       u,ub=m[a,metric];v0,vb=m[b,metric];l,h=np.quantile(ub-vb,[.025,.975]);rec=dict(variant=v,policy=pol,metric=metric,contrast=name,estimate=u-v0,lo=l,hi=h)
       if kind=='status':rec={'variant':v,'status':status,**{a:b for a,b in rec.items() if a!='variant'}}
       ctr.append(rec)
  if kind=='product': pairs=[('levels',lev,['variant','policy','tag']),('contrasts',ctr,['variant','policy','metric','contrast']),('monthly',mon,['variant','month','policy','tag'])]
  else:pairs=[('status_levels',lev,['variant','status','policy','tag']),('status_contrasts',ctr,['variant','status','policy','metric','contrast'])]
  for name,rows,keys in pairs:
   a=pd.DataFrame(rows);b=pd.read_csv(folder/(name+'.csv'),float_precision='round_trip');a=a[b.columns];outputs[name]=compare(a,b,keys);a.to_csv(out/(name+'.csv'),index=False)
 summary={'tables':len(outputs),'rows':sum(x['rows'] for x in outputs.values()),'mask_checks':masks,'comparisons':outputs};(out/'verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.repository,a.output)
