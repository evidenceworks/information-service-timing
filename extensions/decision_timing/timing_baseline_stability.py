"""Paired historical stability of the expanded nine-action comparison.

All fits and actions stay fixed.  The cost grid was declared before this
analysis.  Simultaneous intervals cover all 448 fitted-gate versus elementary
action comparisons over eight ratios, two event orderings and two parsers.
Resample winner shares describe historical ranking sensitivity, not posterior
probabilities or independent validation of a selected investment.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd

ARMS=['raw','price_only','t8f0','t8f10','t8full','t10f0','t10f10','t10full','timing_only']
RATIOS=[1,4,10,14,16,20,25,50]
DAYS=pd.date_range('2026-01-01','2026-11-01',freq='D',inclusive='left',tz='UTC')

def weights(block):
    rng=np.random.default_rng(26112648+block-7)
    starts=rng.integers(len(DAYS),size=(12000,(len(DAYS)+block-1)//block))
    ids=((starts[:,:,None]+np.arange(block))%len(DAYS)).reshape(12000,-1)[:,:len(DAYS)]
    w=np.zeros((12000,len(DAYS)),np.float64)
    np.add.at(w,(np.arange(12000)[:,None],ids),1)
    return w

def run(source,histories,out):
    out.mkdir(parents=True,exist_ok=True)
    daily=pd.read_csv(source/'timing_baseline_daily.csv.gz',parse_dates=['date'])
    daily=daily.query('lag==0 and threshold==100 and arm in @ARMS').copy()
    hist=pd.read_csv(histories/'event_histories_2025_2026.csv.gz',parse_dates=['quarter'])
    hist=hist.loc[hist.lag.eq(0)&hist.original_matched]
    denominator=hist.groupby(hist.quarter.dt.normalize()).size().reindex(DAYS,fill_value=0).to_numpy()
    assert denominator.sum()==28163
    rows=[];winners=[];bestgap=[]
    for block in (7,14):
        w=weights(block);den=w@denominator
        keys=[];points=[];draws=[]
        for order in ('score_first','event_first'):
            for variant in ('default','round_trip'):
                d=daily.loc[daily.ordering.eq(order)&daily.variant.eq(variant)]
                tt=d.pivot(index='date',columns='arm',values='blocked_transient').reindex(index=DAYS,columns=ARMS).to_numpy(float)
                pp=d.pivot(index='date',columns='arm',values='blocked_persistent').reindex(index=DAYS,columns=ARMS).to_numpy(float)
                assert np.isfinite(tt).all() and np.isfinite(pp).all()
                tdraw=w@tt;pdraw=w@pp
                for r in RATIOS:
                    g=(r*tt.sum(axis=0)-pp.sum(axis=0))*1000/denominator.sum()
                    gd=(r*tdraw-pdraw)*1000/den[:,None]
                    val=r*tdraw-pdraw
                    maxima=val.max(axis=1,keepdims=True)
                    tied=val==maxima
                    for j,a in enumerate(ARMS):
                        winners.append(dict(block_days=block,ordering=order,variant=variant,ratio=r,arm=a,
                            gain_per1000=g[j],winner_in_full_history=bool(g[j]==g.max()),
                            resample_best_including_ties=tied[:,j].mean(),
                            resample_unique_best=(tied[:,j]&(tied.sum(axis=1)==1)).mean(),
                            resample_equal_share_credit=(tied[:,j]/tied.sum(axis=1)).mean()))
                        if a in ARMS[1:-1]:
                            bd=gd[:,j]-np.maximum(gd[:,0],gd[:,-1])
                            lo,hi=np.quantile(bd,[.025,.975])
                            bestgap.append(dict(block_days=block,ordering=order,variant=variant,ratio=r,arm=a,
                                gain_over_better_elementary_per1000=g[j]-max(g[0],g[-1]),
                                pointwise_percentile_lo=lo,pointwise_percentile_hi=hi,
                                resample_strictly_above_both=(bd>0).mean()))
                            for comparator,k in [('raw',0),('timing_only',8)]:
                                keys.append(dict(block_days=block,ordering=order,variant=variant,ratio=r,
                                    arm=a,comparator=comparator))
                                points.append(g[j]-g[k]);draws.append(gd[:,j]-gd[:,k])
        values=np.array(draws).T;point=np.array(points)
        sd=values.std(axis=0,ddof=1)
        use=sd>1e-12
        crit=np.quantile(np.max(np.abs((values[:,use]-point[use])/sd[use]),axis=1),.95)
        for j,key in enumerate(keys):
            lo,hi=np.quantile(values[:,j],[.025,.975])
            rows.append({**key,'gain_difference_per1000':point[j],
                'pointwise_lo':lo,'pointwise_hi':hi,'resample_sd':sd[j],
                'simultaneous_lo':point[j]-crit*sd[j],'simultaneous_hi':point[j]+crit*sd[j],
                'simultaneous_critical':crit,'family_size':len(keys)})
    # A positive advantage over the elementary envelope requires positive
    # gain against BOTH actions.  Use the joint family rather than selecting
    # whichever comparison looks favorable after examining the results.
    intervals=pd.DataFrame(rows)
    result=[]
    for key,f in intervals.groupby(['block_days','ordering','variant','ratio','arm']):
        result.append(dict(zip(['block_days','ordering','variant','ratio','arm'],key))|
            {'beats_both_point_estimates':bool((f.gain_difference_per1000>0).all()),
             'beats_both_pointwise_intervals':bool((f.pointwise_lo>0).all()),
             'beats_both_simultaneous_intervals':bool((f.simultaneous_lo>0).all())})
    lo=pd.read_csv(source/'timing_baseline_leave_month_frontiers.csv')
    lo=lo.query('lag==0 and threshold==100')
    counts=[]
    for (order,variant),f in lo.groupby(['ordering','variant']):
        for a in ARMS:
            n=sum(any(a in value.split(';') for value in part.best_arms)
                  for _,part in f.groupby('excluded_month'))
            counts.append(dict(ordering=order,variant=variant,arm=a,
                               leave_month_histories_on_frontier=n,histories=10))
    frames={'timing_stability_intervals.csv':intervals,
        'timing_stability_winner_shares.csv':pd.DataFrame(winners),
        'timing_stability_elementary_envelope.csv':pd.DataFrame(bestgap),
        'timing_stability_joint_decisions.csv':pd.DataFrame(result),
        'timing_stability_leave_month_presence.csv':pd.DataFrame(counts)}
    for name,f in frames.items():f.to_csv(out/name,index=False)
    receipt=dict(status='PASS',threshold=100,lag=0,ratios=RATIOS,draws=12000,
        block_days=[7,14],seeds={'7':26112648,'14':26112655},n=28163,
        simultaneous_family=448,rows={k:len(v) for k,v in frames.items()},
        scope='Exploratory fixed-action historical sensitivity. Two parsers and both orderings; no re-fitting. Winner frequency is not a probability of population optimality. Envelope percentile diagnostics are descriptive; formal gate comparisons retain both elementary actions in one simultaneous family.',
        input_sha256={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in
          [source/'timing_baseline_daily.csv.gz',source/'timing_baseline_leave_month_frontiers.csv',histories/'event_histories_2025_2026.csv.gz']})
    (out/'timing_stability_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    print(frames['timing_stability_joint_decisions.csv'].groupby('block_days')[['beats_both_point_estimates','beats_both_pointwise_intervals','beats_both_simultaneous_intervals']].sum())
    print(frames['timing_stability_leave_month_presence.csv'].query('variant=="default"').to_string(index=False))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,required=True);cli.add_argument('--histories',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();run(a.source.resolve(),a.histories.resolve(),a.output.resolve())
