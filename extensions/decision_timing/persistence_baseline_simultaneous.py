"""Exploratory broad simultaneous baseline comparisons for persistence gates.

This extends the original declared 192-comparison price-only family without
altering it.  The added family includes forwarding, clock-only suppression,
earlier-event frequency and price-only prediction.  Fits and actions are fixed.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd

ARMS=['price_only','t8f0','t8f10','t8full','t10f0','t10f10','t10full']
DAYS=pd.date_range('2026-01-01','2026-11-01',freq='D',inclusive='left',tz='UTC')

def draw_weights(block):
    rng=np.random.default_rng(261126430+block)
    start=rng.integers(len(DAYS),size=(12000,(len(DAYS)+block-1)//block))
    ix=((start[:,:,None]+np.arange(block))%len(DAYS)).reshape(12000,-1)[:,:len(DAYS)]
    w=np.zeros((12000,len(DAYS)),float)
    np.add.at(w,(np.arange(12000)[:,None],ix),1)
    return w

def run(predictions,historyfile,out):
    out.mkdir(parents=True,exist_ok=True)
    daily=pd.read_csv(predictions/'persistence_daily_actions.csv.gz',parse_dates=['day'])
    counts=pd.read_csv(predictions/'persistence_action_counts.csv')
    history=pd.read_csv(historyfile,parse_dates=['quarter'])
    history=history.loc[history.original_matched]
    prior=pd.read_csv(predictions/'persistence_contrasts.csv')
    prior=prior.set_index(['lag','ordering','variant','learner','ratio','arm','comparator'],verify_integrity=True)
    outputs=[];original_intervals_verified=0
    for block in (7,14):
        w=draw_weights(block);keys=[];values=[];points=[];groups=[];intervals=[]
        for (lag,order),data in daily.groupby(['lag','ordering'],sort=True):
            h=history.loc[history.lag.eq(lag)]
            den=h.groupby(h.quarter.dt.normalize()).size().reindex(DAYS,fill_value=0).to_numpy()
            assert den.sum()==(28163 if lag==0 else 28161)
            names=['variant','learner','ratio','arm']
            d=data.pivot(index='day',columns=names,values='net_gain').reindex(DAYS)
            assert np.isfinite(d).all().all()
            totals=d.sum().to_numpy()*1000/den.sum()
            resamples=(w@d.to_numpy())*1000/(w@den)[:,None]
            lookup={tuple(k):j for j,k in enumerate(d.columns)}
            local=[]
            for key,j in lookup.items():
                variant,learner,ratio,arm=key
                if arm not in ARMS:continue
                for comparator in ['raw','timing_only','history','price_only']:
                    if arm==comparator:continue
                    k=lookup[(variant,learner,ratio,comparator)]
                    record=dict(block_days=block,lag=int(lag),ordering=order,variant=variant,
                        learner=learner,ratio=int(ratio),arm=arm,comparator=comparator)
                    point=totals[j]-totals[k]
                    delta=resamples[:,j]-resamples[:,k]
                    lo,hi=np.quantile(delta,[.025,.975])
                    old=prior.loc[(lag,order,variant,learner,ratio,arm,comparator)]
                    assert abs(point-old.advantage_per1000)<1e-12
                    assert abs(lo-old[f'lo_block{block}'])<1e-10
                    assert abs(hi-old[f'hi_block{block}'])<1e-10
                    original_intervals_verified+=1
                    keys.append(record);points.append(point);values.append(delta);groups.append((lag,order))
                    intervals.append((lo,hi))
                    local.append(len(keys)-1)
            assert len(local)==864
        assert len(keys)==3456
        result=np.array(values).T;point=np.asarray(points)
        sd=result.std(axis=0,ddof=1);live=sd>1e-14
        standardized=np.zeros_like(result)
        standardized[:,live]=(result[:,live]-point[live])/sd[live]
        globalcritical=float(np.quantile(np.abs(standardized).max(axis=1),.95))
        for ctx in sorted(set(groups)):
            ix=[j for j,g in enumerate(groups) if g==ctx]
            critical=float(np.quantile(np.abs(standardized[:,ix]).max(axis=1),.95))
            for j in ix:
                lo,hi=intervals[j]
                outputs.append({**keys[j],'advantage_per1000':point[j],
                    'pointwise_lo':lo,'pointwise_hi':hi,'resample_sd':sd[j],
                    'context_family_size':864,'context_critical':critical,
                    'context_lo':point[j]-critical*sd[j],'context_hi':point[j]+critical*sd[j],
                    'global_family_size':3456,'global_critical':globalcritical,
                    'global_lo':point[j]-globalcritical*sd[j],'global_hi':point[j]+globalcritical*sd[j]})
    frame=pd.DataFrame(outputs)
    decisions=[]
    for key,g in frame.groupby(['block_days','lag','ordering','variant','learner','ratio','arm'],sort=True):
        decisions.append(dict(zip(['block_days','lag','ordering','variant','learner','ratio','arm'],key))|
            dict(comparators=';'.join(sorted(g.comparator)),
                 all_point_estimates_positive=bool((g.advantage_per1000>0).all()),
                 all_pointwise_intervals_positive=bool((g.pointwise_lo>0).all()),
                 all_context_intervals_positive=bool((g.context_lo>0).all()),
                 all_global_intervals_positive=bool((g.global_lo>0).all())))
    frame.to_csv(out/'persistence_broad_simultaneous.csv',index=False)
    pd.DataFrame(decisions).to_csv(out/'persistence_broad_joint_decisions.csv',index=False)
    receipt=dict(status='PASS',draws=12000,block_days=[7,14],seeds={'7':261126437,'14':261126444},
        comparisons_per_context=864,global_comparison_family=3456,
        original_pointwise_interval_rows_exact=original_intervals_verified,
        rows={'persistence_broad_simultaneous.csv':len(frame),'persistence_broad_joint_decisions.csv':len(decisions)},
        scope='Additional exploratory family; original192-comparison price-only families retained unchanged. Conditional on fitted scores and ratio-specific actions; no model-fitting or specification uncertainty.',
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [predictions/'persistence_daily_actions.csv.gz',predictions/'persistence_contrasts.csv',historyfile]})
    (out/'persistence_broad_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    print(pd.DataFrame(decisions).groupby('block_days')[['all_point_estimates_positive','all_pointwise_intervals_positive','all_context_intervals_positive','all_global_intervals_positive']].sum().to_string())

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--predictions',type=Path,required=True)
    cli.add_argument('--histories',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();run(a.predictions.resolve(),a.histories.resolve(),a.output.resolve())
