"""Evaluate service-wide elementary alternatives using the unchanged saved fits.

The amendment is exploratory. No model is fitted, no future outcome is read and
the original fitted scores remain unchanged. See specifications/service_choices.md.
"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from early_deadline import bootstrap_weights, DAYS, RATIOS, VARIANTS, LEARNERS, ORDERINGS

POLICIES = ('raw','off','timing5','timing10','history5','history10','price5','local5','price10','local10')
ELEMENTARY = ('raw','off','timing5','timing10')
FITTED = ('price5','local5','price10','local10')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(x,p): x.to_csv(p,index=False,compression={'method':'gzip','mtime':0} if str(p).endswith('.gz') else None)

def clock_frontier(events):
    nt=int(events.persistent.eq(0).sum()); np_=int(events.persistent.eq(1).sum())
    rows=[]
    for order in ORDERINGS:
        for name,deadline in [('raw',None),('off',0)]+[(f'clock{d}',d) for d in range(1,15)]:
            blocked=np.zeros(len(events),bool) if deadline is None else np.ones(len(events),bool) if deadline==0 else (events.first_bin.to_numpy() >= deadline if order=='score_first' else events.first_bin.to_numpy()>deadline)
            t=int((blocked & events.persistent.eq(0)).sum()); p=int((blocked & events.persistent.eq(1)).sum())
            # Exact maximum advantage over the zero-cost raw/off envelope for
            # a fixed action, including all nonnegative consequence ratios.
            margin=Fraction(np_*t,nt)-p
            assert margin<=0, (order,name,margin)
            rows.append(dict(ordering=order,policy=name,deadline=deadline,
                blocked_transient=t,blocked_persistent=p,
                maximum_gain_over_raw_off=float(margin),maximum_gain_exact=str(margin),
                maximum_at_ratio=float(Fraction(np_,nt)),dominated_for_all_nonnegative_ratios=True))
    return pd.DataFrame(rows)

def score_curves(events,scores):
    """Every constant-action interval of the recorded probability policy.

    The p cutoff is r/(1+r), with equality forwarded. A segment's low endpoint
    is an open limit when an event changes action there. Summary suprema are
    descriptive and selected on the evaluation outcomes; no CI is attached.
    """
    nt=int(events.persistent.eq(0).sum()); np_=int(events.persistent.eq(1).sum())
    base_cross=np_/nt
    rows=[]; summary=[]
    for variant,learner,order,d,arm in itertools.product(VARIANTS,LEARNERS,ORDERINGS,(5,10),('history','price','local')):
        sc=scores.loc[(scores.variant==variant)&(scores.learner==learner)&(scores.deadline==d)].set_index('quarter').loc[events.index]
        eligible=events.first_bin.ge(d) if order=='score_first' else events.first_bin.gt(d)
        prob=sc.loc[eligible,'p_'+arm].to_numpy(float)
        y=events.loc[eligible,'persistent'].to_numpy(bool)
        assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
        odds=np.divide(prob,1-prob,out=np.full_like(prob,np.inf),where=prob<1)
        changes=pd.DataFrame({'ratio':odds,'t':(~y).astype(int),'p':y.astype(int)}).groupby('ratio',sort=True)[['t','p']].sum()
        changes=changes.loc[np.isfinite(changes.index)]
        # At r=0 every nonnegative probability is forwarded, including p=0.
        # Retain this isolated exact-tie action if a zero score creates a jump.
        bt=bp=0; low=0.; best=0.; best_r=0.; positive=[]
        def record(high):
            nonlocal best,best_r
            cut=[low]+([base_cross] if low<base_cross<high else [])+([high] if np.isfinite(high) else [])
            vals=[r*bt-bp-max(0,r*nt-np_) for r in cut]
            candidate=max(vals); r_star=cut[int(np.argmax(vals))]
            if candidate>best: best,best_r=candidate,r_star
            row=dict(variant=variant,learner=learner,ordering=order,deadline=d,arm=arm,
                ratio_low=low,ratio_high=high if np.isfinite(high) else np.nan,
                blocked_transient=bt,blocked_persistent=bp,
                supremum_gain_over_raw_off=candidate,supremum_ratio=r_star)
            rows.append(row)
            if candidate>1e-10: positive.append((low,high))
        for high,delta in changes.iterrows():
            high=float(high)
            if high>low: record(high)
            bt+=int(delta.t); bp+=int(delta.p); low=high
        record(np.inf)
        summary.append(dict(variant=variant,learner=learner,ordering=order,deadline=d,arm=arm,
            descriptive_supremum_gain=best,descriptive_supremum_per1000=1000*best/29003,
            supremum_ratio=best_r,positive_segment_count=len(positive),
            selection_scope='entire fixed-score ratio curve; outcome-selected description'))
    return pd.DataFrame(rows),pd.DataFrame(summary)

def run(repo,out):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    ref=repo/'extensions/decision_timing/reference_early_deadline'
    source_files=[ref/n for n in ('early_cohort_quarters.csv.gz','early_action_counts.csv','early_daily_actions.csv.gz','early_predictions.csv.gz')]
    sources={p.name:sha(p) for p in source_files}
    cohort=pd.read_csv(source_files[0],parse_dates=['quarter']).set_index('quarter')
    events=cohort.loc[cohort.first_bin.gt(0)].copy()
    nt=int(events.persistent.eq(0).sum()); np_=int(events.persistent.eq(1).sum()); n=len(cohort)
    assert (n,nt,np_)==(29003,1558,3634)
    old=pd.read_csv(source_files[1],float_precision='round_trip')
    daily=pd.read_csv(source_files[2],parse_dates=['day'])
    day_den=np.bincount((cohort.index.normalize()-DAYS[0]).days,minlength=len(DAYS))
    dt=np.bincount((events.index[events.persistent.eq(0)].normalize()-DAYS[0]).days,minlength=len(DAYS))
    dp=np.bincount((events.index[events.persistent.eq(1)].normalize()-DAYS[0]).days,minlength=len(DAYS))
    more=[]; daily_more=[]
    for variant,learner,order,r in itertools.product(VARIANTS,LEARNERS,ORDERINGS,RATIOS):
        row=old.loc[(old.variant==variant)&(old.learner==learner)&(old.ordering==order)&(old.ratio==r)&(old.policy=='raw')].iloc[0].to_dict()
        row.update(policy='off',deadline=0,blocked_transient=nt,blocked_persistent=np_,
            delivered_transient=0,delivered_persistent=0,loss=np_,
            net_gain_over_forwarding=r*nt-np_,net_gain_per1000=1000*(r*nt-np_)/n)
        more.append(row)
        daily_more.append(pd.DataFrame({'day':DAYS,'blocked_transient':dt,'blocked_persistent':dp,
            'net_gain':r*dt-dp,'variant':variant,'learner':learner,'ordering':order,'ratio':r,'policy':'off'}))
    counts=pd.concat([old,pd.DataFrame(more)],ignore_index=True)
    # Retain old restricted-envelope fields explicitly, then calculate the
    # expanded comparator rather than silently changing historical references.
    restricted=[c for c in old.columns if c.startswith(('elementary_','simple_','gain_over_elementary','gain_over_simple'))]
    counts=counts.rename(columns={c:'restricted_'+c for c in restricted})
    keys=['variant','learner','ordering','ratio']
    expanded=counts.loc[counts.policy.isin(ELEMENTARY)].groupby(keys).net_gain_over_forwarding.max().rename('service_elementary_gain')
    counts=counts.merge(expanded.reset_index(),on=keys,validate='many_to_one')
    counts['gain_over_service_elementary']=counts.net_gain_over_forwarding-counts.service_elementary_gain
    counts['gain_over_service_elementary_per1000']=1000*counts.gain_over_service_elementary/n
    assert (counts.loc[counts.policy.isin(FITTED),'gain_over_service_elementary']<=0).all()
    # The earlier restricted comparison omitted withdrawal; its restricted fields are not defined.
    counts.loc[counts.policy.eq('off'),['restricted_'+c for c in restricted]]=np.nan
    save(counts,out/'service_action_counts.csv')
    clocks=clock_frontier(events);save(clocks,out/'service_clock_baselines.csv')
    frontier=pd.DataFrame([dict(ratio_low=0,ratio_high=np_/nt,ratio_high_exact=str(Fraction(np_,nt)),policy='raw'),
        dict(ratio_low=np_/nt,ratio_high=np.nan,ratio_high_exact='',policy='off')])
    save(frontier,out/'service_elementary_frontier.csv')
    both=pd.concat([daily,*daily_more],ignore_index=True)
    cols=keys+['policy']
    data=both.pivot(index='day',columns=cols,values='net_gain').reindex(DAYS)
    lookup={tuple(k):i for i,k in enumerate(data.columns)}
    values=data.to_numpy(); point=values.sum(axis=0)*1000/n
    pairs=[]; indices=[]
    for variant,learner,order,r in itertools.product(VARIANTS,LEARNERS,ORDERINGS,RATIOS):
        for a,b in itertools.combinations(POLICIES,2):
            ia,ib=[lookup[(variant,learner,order,r,z)] for z in (a,b)]
            pairs.append(dict(variant=variant,learner=learner,ordering=order,ratio=r,
                policy_a=a,policy_b=b,gain_a_minus_b_per1000=point[ia]-point[ib]))
            indices.append((ia,ib))
    assert len(pairs)==2880
    indices=np.array(indices);center=np.array([x['gain_a_minus_b_per1000'] for x in pairs])
    result=[];critical_values={}
    for block in (7,14):
        weights=bootstrap_weights(block,12000)
        den=weights@day_den;assert (den>0).all()
        sample=1000*(weights@values)/den[:,None]
        sd=np.zeros(len(pairs));low=sd.copy();high=sd.copy();mx=np.zeros(len(weights))
        for start in range(0,len(pairs),128):
            end=min(start+128,len(pairs));a,b=indices[start:end].T
            diff=sample[:,a]-sample[:,b];sd[start:end]=diff.std(axis=0,ddof=1)
            low[start:end],high[start:end]=np.quantile(diff,[.025,.975],axis=0)
            live=sd[start:end]>1e-14
            if live.any():mx=np.maximum(mx,np.max(abs((diff[:,live]-center[start:end][live])/sd[start:end][live]),axis=1))
        critical=float(np.quantile(mx,.95));critical_values[block]=critical
        for i,row in enumerate(pairs):
            result.append(dict(**row,block_days=block,draws=12000,pointwise_lo=low[i],pointwise_hi=high[i],
                bootstrap_sd=sd[i],simultaneous_lo=center[i]-critical*sd[i],simultaneous_hi=center[i]+critical*sd[i],
                simultaneous_critical=critical,family_size=len(pairs)))
        print('Expanded comparison family',block,critical,flush=True)
    contrasts=pd.DataFrame(result);save(contrasts,out/'service_contrasts.csv')
    ceilings=[]
    for order,d in itertools.product(ORDERINGS,(5,10)):
        opened=events.first_bin.ge(d) if order=='score_first' else events.first_bin.gt(d)
        at=int((opened&events.persistent.eq(0)).sum());ap=int((opened&events.persistent.eq(1)).sum())
        for r in RATIOS:
            elementary=max(0,r*nt-np_)
            ceilings.append(dict(ordering=order,deadline=d,ratio=r,total_transient=nt,total_persistent=np_,
                open_transient=at,open_persistent=ap,early_transient=nt-at,
                elementary_gain=elementary,oracle_gain_over_elementary=r*at-elementary,
                exclusion_ratio=np_/(nt-at),exclusion_ratio_exact=str(Fraction(np_,nt-at))))
    save(pd.DataFrame(ceilings),out/'service_oracle_ceilings.csv')
    scores=pd.read_csv(source_files[3],parse_dates=['quarter'],float_precision='round_trip')
    curve,curve_summary=score_curves(events,scores)
    save(curve,out/'service_score_curve.csv.gz');save(curve_summary,out/'service_score_curve_summary.csv')
    display=counts.loc[(counts.variant=='default')&(counts.ordering=='score_first')&counts.policy.isin(FITTED)]
    save(display[['learner','ratio','policy','net_gain_over_forwarding','service_elementary_gain','gain_over_service_elementary']],out/'Table_S60_Service_Comparisons.csv')
    for p in source_files:assert sha(p)==sources[p.name]
    receipt=dict(status='PASS',source_sha256=sources,eligible_quarters=n,first_events=len(events),
        total_transient=nt,total_persistent=np_,family_size=2880,interval_rows=len(contrasts),
        draws=12000,critical_values=critical_values,action_rows=len(counts),
        clock_baseline_rows=len(clocks),curve_segments=len(curve),curve_contexts=len(curve_summary),
        unchanged_fits=True,new_fits=0,all_eight_ratio_fitted_point_gains_nonpositive=True,
        entire_ratio_curve_is_descriptive=True,seconds=round(time.monotonic()-started,3))
    (out/'service_menu_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repository',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();run(args.repository.resolve(),args.output_dir.resolve())
