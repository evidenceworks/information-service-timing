"""Sharp exclusion sensitivity to quality-flagged prices and absent receptions.
All source records are archived through October 2026. No model fitting.
"""
from pathlib import Path
import argparse, hashlib, json, lzma
from functools import lru_cache
from fractions import Fraction
from itertools import product
import pandas as pd
import numpy as np

@lru_cache(maxsize=200000)
def local(pattern, label, cutoff, incoming, age, allow_skip):
    # State: last received sign, age at current bin, first emission category.
    # At quarter boundary the first step includes the skipped terminal bins.
    states={(incoming,age,0)}
    for i, val in enumerate(pattern,1):
        dt=16-len(pattern) if i==1 else 1
        nxt=set()
        for old, oldage, first in states:
            a=min(21,oldage+dt)
            if val==-1 and allow_skip: nxt.add((old,a,first))
            for new in ((0,1) if val==-1 else (val,)):
                event=first
                if not first and old==0 and new==1 and a<=20:
                    event=1 if i<cutoff else 2
                nxt.add((new,0,event))
        states=nxt
    return tuple(sorted(set((s,a,int(f!=0 and y==1),int(f==1 and y==0)) for s,a,f in states for y in ((0,1) if label==-1 else (label,)))))

def optimum(patterns,labels,cutoff,initial,allow_skip,wP,wE):
    states={s:(0,0) for s in initial}
    score=lambda z:(wP*z[0]+wE*z[1],z[0],-z[1])
    for pattern,label in zip(patterns,labels):
        nxt={}
        for (incoming,age),(P,E) in states.items():
            for outgoing,newage,p,e in local(pattern,int(label),cutoff,incoming,age,allow_skip):
                k=(outgoing,newage); z=(P+p,E+e)
                if k not in nxt or score(z)>score(nxt[k]): nxt[k]=z
        states=nxt
    return max(states.values(),key=score)

def run(repo,out):
    out.mkdir(parents=True,exist_ok=True)
    ledger=pd.read_csv(repo/'provenance/source_snapshots.csv'); sources=[]; frames={}
    for dataset,months in [('ods133',['2025-12']+[f'2026-{m:02d}' for m in range(1,11)]),('ods134',[f'2026-{m:02d}' for m in range(1,11)])]:
        parts=[]
        for month in months:
            p=repo/'source_snapshots'/f'{dataset}_{month}.json.xz'; body=lzma.decompress(p.read_bytes()); sha=hashlib.sha256(body).hexdigest(); df=pd.DataFrame(json.loads(body)); r=ledger.query('dataset==@dataset and month==@month').iloc[0]; assert sha==r.body_sha256 and len(df)==r['rows']; sources.append(dict(dataset=dataset,month=month,rows=len(df),body_sha256=sha))
            dt=pd.to_datetime(df.datetime,utc=True)
            if dataset=='ods133':
                q=pd.to_datetime(df.quarterhour,utc=True); assert dt.is_unique and dt.dt.floor('15min').equals(q)
                parts.append(pd.DataFrame({'quarter':q,'bin':dt.dt.minute%15+1,'price':df.imbalanceprice,'status':df.qualitystatus}))
            else: parts.append(pd.DataFrame({'quarter':dt,'price':df.imbalanceprice,'status':df.qualitystatus}))
        frames[dataset]=pd.concat(parts,ignore_index=True)
    g=pd.date_range('2026-01-01','2026-11-01',freq='15min',inclusive='left',tz='UTC'); raw=frames['ods133']; assert not raw.duplicated(['quarter','bin']).any(); price=raw.pivot(index='quarter',columns='bin',values='price'); status=raw.pivot(index='quarter',columns='bin',values='status'); final=frames['ods134'].set_index('quarter').reindex(g); valid=final.status.str.lower().eq('validated').to_numpy()&np.isfinite(final.price.to_numpy()); assert valid.sum()==29180
    base=pd.read_csv(repo/'extensions/decision_timing/reference_threshold_calendar/threshold_calendar_bounds.csv'); rows=[]; counts={}
    for threshold,lag in product((0,100,150,200,300,500,1000),(0,1)):
        last=14-lag; cols=list(range(1,last+1)); v=price.reindex(g)[cols].to_numpy(float); flags=status.reindex(g)[cols].eq('DataIssue').to_numpy()&np.isfinite(v); counts[str(lag)]=int(flags.sum()); side=v<0 if threshold==0 else v>threshold; prev=g[0]-pd.Timedelta(minutes=15); pv=price.loc[prev,last]; assert np.isfinite(pv); ps=int(pv<0 if threshold==0 else pv>threshold); pf=status.loc[prev,last]=='DataIssue'; labels=np.where(valid,final.price.to_numpy()<0 if threshold==0 else final.price.to_numpy()>threshold,-1).astype(int)
        for mode in ('archived_signs','missing_reception','DataIssue_unresolved'):
            mask=~np.isfinite(v) | (flags if mode=='DataIssue_unresolved' else False); pats=[tuple(x) for x in np.where(mask,-1,side).astype(int)]; initial=[(x,0) for x in ((0,1) if mode=='DataIssue_unresolved' and pf else (ps,))]; skip=mode=='missing_reception'
            for d,order in product((5,10),('score_first','event_first')):
                cut=d+int(order=='event_first'); pairP=optimum(pats,labels,cut,initial,skip,1,0); pairE=optimum(pats,labels,cut,initial,skip,0,-1); P=pairP[0]; E=pairE[1]; assert E>0
                assert pairP==pairE==(P,E), (threshold,lag,d,order,mode,pairP,pairE)
                assert optimum(pats,labels,cut,initial,skip,E,-P)==(P,E)
                frac=Fraction(P,E); row=dict(scenario=mode,threshold=threshold,receipt_lag=lag,input_cutoff=d,ordering=order,maximum_persistent=P,minimum_early_transient=E,exact_ratio=str(frac),exclusion_ratio=float(frac),jointly_attained=True,optimality_residual=0)
                old=base.query('threshold==@threshold and receipt_lag==@lag and input_cutoff==@d and ordering==@order').iloc[0]
                if mode!='DataIssue_unresolved': assert (P,E)==(int(old.maximum_persistent),int(old.minimum_early_transient)),row
                else: assert float(frac)>old.exclusion_ratio,row
                rows.append(row); print(mode,threshold,lag,d,order,frac,flush=True)
    a=pd.DataFrame(rows); assert len(a)==168; a.to_csv(out/'calendar_quality_sensitivity.csv',index=False)
    maxima=a.groupby(['scenario','threshold','input_cutoff'],as_index=False).exclusion_ratio.max(); maxima.to_csv(out/'calendar_quality_maxima.csv',index=False)
    (out/'calendar_quality_receipt.json').write_text(json.dumps({'status':'PASS','settings':168,'baseline_and_missing_reception_agree':True,'all_jointly_attained':True,'quality_flag_counts':counts,'sources':sources,'prospective_protocol_executed':False},indent=2)+'\n')
    print(maxima.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repository',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args();run(args.repository.resolve(),args.output_dir.resolve())
