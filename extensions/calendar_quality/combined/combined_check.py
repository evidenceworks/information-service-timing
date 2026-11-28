"""Joint sensitivity to quality-flagged signs and missing-reading non-reception.
Flagged finite readings remain received, either side. Missing readings may be 0,1 or skipped.
All known signs and validated labels fixed. No use of post-period outcomes.
"""
from pathlib import Path
import hashlib,json,lzma
from functools import lru_cache
from fractions import Fraction
import numpy as np,pandas as pd
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repository',type=Path,required=True)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
R=args.repository.resolve()
O=args.output_dir.resolve()
if O == R or (O.is_relative_to(R) and O.relative_to(R).parts[0] != 'outputs'):
 parser.error('Repository outputs must be under outputs/')
if O.exists() and any(O.iterdir()):
 parser.error('Choose an empty output directory')
O.mkdir(parents=True,exist_ok=True)
ledger=pd.read_csv(R/'provenance/source_snapshots.csv'); raw=[]; fin=[]
for dataset,months in [('ods133',['2025-12']+[f'2026-{m:02d}' for m in range(1,11)]),('ods134',[f'2026-{m:02d}' for m in range(1,11)])]:
 for m in months:
  b=lzma.decompress((R/'source_snapshots'/f'{dataset}_{m}.json.xz').read_bytes()); meta=ledger.query('dataset==@dataset and month==@m').iloc[0]; assert hashlib.sha256(b).hexdigest()==meta.body_sha256
  d=pd.DataFrame(json.loads(b));assert len(d)==meta.rows; t=pd.to_datetime(d.datetime,utc=True)
  if dataset=='ods133':raw.append(pd.DataFrame({'quarter':pd.to_datetime(d.quarterhour,utc=True),'bin':t.dt.minute%15+1,'price':d.imbalanceprice,'status':d.qualitystatus}))
  else:fin.append(pd.DataFrame({'quarter':t,'price':d.imbalanceprice,'status':d.qualitystatus}))
grid=pd.date_range('2026-01-01','2026-11-01',freq='15min',inclusive='left',tz='UTC'); raw=pd.concat(raw);fin=pd.concat(fin).set_index('quarter').reindex(grid)
price=raw.pivot(index='quarter',columns='bin',values='price'); quality=raw.pivot(index='quarter',columns='bin',values='status'); known=fin.status.str.lower().eq('validated').to_numpy()&np.isfinite(fin.price.to_numpy());assert known.sum()==29180
# local transition set, distinguish -2 absent (optional receipt) from -1 flagged finite.
# state at previous quarter last readable slot: sign and minutes since last receipt.
@lru_cache(maxsize=250000)
def paths(pat,lab,cut,entry,lag):
 states={(entry[0],entry[1],0)} # first =0 none, 1 early, 2 reachable
 for j,val in enumerate(pat,1):
  dt=(2+lag if j==1 else 1); nxt=set()
  for side,age,first in states:
   a=min(21,age+dt)
   if val==-2:nxt.add((side,a,first))
   for s in (range(2) if val<0 else (val,)):
    f=first or ((1 if j<cut else 2) if side==0 and s==1 and a<=20 else 0)
    nxt.add((s,0,f))
  states=nxt
 ans=set()
 for s,a,f in states:
  for y in (range(2) if lab<0 else (lab,)):
   ans.add((s,a,int(y==1 and f!=0),int(y==0 and f==1)))
 return tuple(ans)
# one forward pass tracks both extrema via separate Bellman objectives, and joint feasibility via lexicographic optimization.
def solve(pats,labels,cut,initial,lag):
 states={e:((0,0),0) for e in initial} # lexicographic (max P, min E), independent min E
 for pat,lab in zip(pats,labels):
  nxt={}
  for incoming,((P,negE),minE) in states.items():
   for s,a,p,e in paths(pat,int(lab),cut,incoming,lag):
    k=(s,a);new=(P+p,negE-e);newmin=minE+e
    if k not in nxt:nxt[k]=(new,newmin)
    else:
     old,oe=nxt[k];nxt[k]=(max(old,new),min(oe,newmin))
  states=nxt
 best=max(pair for pair,_ in states.values());E=min(v for _,v in states.values());return best[0],E,-best[1]==E
ref=pd.read_csv(R/'extensions/calendar_quality/reference/calendar_quality_sensitivity.csv');rows=[]
for threshold in [0,100,150,200,300,500,1000]:
 for lag in (0,1):
  last=14-lag; v=price.reindex(grid).loc[:,1:last].to_numpy(float);flag=quality.reindex(grid).loc[:,1:last].eq('DataIssue').to_numpy()&np.isfinite(v)
  side=(v<0) if threshold==0 else (v>threshold)
  pats=list(map(tuple,np.where(~np.isfinite(v),-2,np.where(flag,-1,side)).astype(int)))
  labels=np.where(known,fin.price.to_numpy()<0 if threshold==0 else fin.price.to_numpy()>threshold,-1).astype(int)
  prev=grid[0]-pd.Timedelta(minutes=15);pv=price.loc[prev,last];ps=int(pv<0 if threshold==0 else pv>threshold);pf=quality.loc[prev,last]=='DataIssue';initial=[(s,0)for s in (range(2)if pf else (ps,))]
  for d in (5,10):
   for order in ('score_first','event_first'):
    P,E,joint=solve(pats,labels,d+int(order=='event_first'),initial,lag)
    q=ref.query('scenario=="DataIssue_unresolved" and threshold==@threshold and receipt_lag==@lag and input_cutoff==@d and ordering==@order').iloc[0]
    assert P>=q.maximum_persistent and E<=q.minimum_early_transient
    row=dict(threshold=threshold,lag=lag,cutoff=d,ordering=order,P=P,E=E,joint=joint,ratio=str(Fraction(P,E)) if E else 'undefined',same_as_quality_only=bool(P==q.maximum_persistent and E==q.minimum_early_transient));rows.append(row);print(row,flush=True)
  paths.cache_clear()
print('TOTAL',len(rows),'same',sum(x['same_as_quality_only']for x in rows),'joint',sum(x['joint']for x in rows))

# Compare every key, integer count, rational ratio and joint-attainment flag.
assert len(rows) == 56 and all(x['same_as_quality_only'] and x['joint'] for x in rows)
result = pd.DataFrame(rows)
reference = pd.read_csv(R/'extensions/calendar_quality/combined/combined_results.csv')
pd.testing.assert_frame_equal(result, reference, check_dtype=True)
result.to_csv(O/'combined_results.csv', index=False)
print('PASS: 56 joint-sensitivity settings match the reference')
