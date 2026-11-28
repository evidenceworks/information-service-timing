"""Add elementary clock-only suppression comparators to fixed alert actions.

All model scores and all observed events remain unchanged.  The primary new
action suppresses every first event still unissued when the original gate is
usable.  A sensitivity includes every later minute cutoff.  Frontiers compare
recorded fixed actions at zero incremental cost and positive persistent-event
penalty.  They are descriptive, not learned or prospectively validated rules.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

KEYS = ['lag', 'threshold', 'ordering', 'variant']
ARMS = ['raw','price_only','t8f0','t8f10','t8full','t10f0','t10f10','t10full']
DAYS = pd.date_range('2026-01-01','2026-11-01',freq='D',inclusive='left',tz='UTC')


def envelope(counts):
    """Direct exact comparisons on every rational crossing interval."""
    lines = {str(r.arm):(int(r.blocked_transient),int(r.blocked_persistent))
             for r in counts.itertuples()}
    def best(x):
        values = {a:t*x-p for a,(t,p) in lines.items()}
        m = max(values.values())
        return tuple(a for a,v in values.items() if v == m),m
    cuts = {Fraction(0)}
    pairs = list(lines.values())
    for i,(t,p) in enumerate(pairs):
        for u,q in pairs[i+1:]:
            if t != u:
                x = Fraction(p-q,t-u)
                if x>0: cuts.add(x)
    cuts = sorted(cuts)
    segments=[]
    for i,lo in enumerate(cuts):
        hi=cuts[i+1] if i+1<len(cuts) else None
        winners,_=best((lo+hi)/2 if hi is not None else lo+1)
        if segments and segments[-1]['best_arms']==';'.join(winners):
            segments[-1]['ratio_upper']=float(hi) if hi is not None else np.nan
            segments[-1]['upper_exact']=str(hi) if hi is not None else 'infinity'
        else:
            t,p=lines[winners[0]]
            segments.append(dict(ratio_lower=float(lo),ratio_upper=float(hi) if hi is not None else np.nan,
                lower_exact=str(lo),upper_exact=str(hi) if hi is not None else 'infinity',
                best_arms=';'.join(winners),blocked_transient=t,blocked_persistent=p))
    points=[Fraction(s['lower_exact']) for s in segments]
    boundaries=[]
    for x in points:
        w,m=best(x)
        boundaries.append(dict(ratio=float(x),ratio_exact=str(x),best_arms=';'.join(w),gain_exact=str(m)))
    # Independent arithmetic check: each winner must dominate every line at
    # both endpoints; on the unbounded segment it also has maximal slope.
    for s in segments:
        lo=Fraction(s['lower_exact'])
        hi=None if s['upper_exact']=='infinity' else Fraction(s['upper_exact'])
        for a in s['best_arms'].split(';'):
            t,p=lines[a]
            for u,q in lines.values():
                assert (t-u)*lo-(p-q)>=0
                if hi is None: assert t>=u
                else: assert (t-u)*hi-(p-q)>=0
    return segments,boundaries


def run(repo,out):
    out.mkdir(parents=True,exist_ok=True)
    ref=repo/'extensions/decision_timing/reference'
    old=pd.read_csv(ref/'fixed_gates.csv')
    events=pd.read_csv(ref/'first_events.csv.gz',parse_dates=['quarter'])
    events=events.loc[events.cohort.eq('matched')].copy()
    assert not events.duplicated(['quarter','lag','threshold']).any()
    preds={v:pd.read_csv(repo/f'extensions/additional_comparators/product/{v}_predictions.csv.gz',
                    parse_dates=['quarter']).set_index('quarter') for v in ('default','round_trip')}
    countrows=[];dailies=[];individual=[];diagnostics=[]
    frows=[];brows=[];loo=[];loocount=[]
    old_f=pd.read_csv(repo/'extensions/decision_timing/reference_valuation/valuation_frontier.csv')
    all_original_verified=0
    for key,prior in old.groupby(KEYS,sort=True):
        c=dict(zip(KEYS,key));lag,threshold,order,variant=key
        ev=events.loc[events.lag.eq(lag)&events.threshold.eq(threshold)].sort_values('quarter').copy()
        ix=pd.DatetimeIndex(ev.quarter)
        first=ev.first_bin.to_numpy()
        trans=~ev.persistent.to_numpy(bool)
        minimum=10 if order=='score_first' else 11
        opening=first>=minimum
        ap=int((opening&~trans).sum());at=int((opening&trans).sum())
        n=int(prior.n.iloc[0]);nt=int(prior.transient.iloc[0])
        assert nt==trans.sum()
        actions={a:(opening&~preds[variant].loc[ix,'prior10_'+a].to_numpy(bool)) for a in ARMS[1:]}
        actions={'raw':np.zeros(len(ev),bool),**actions,'timing_only':opening}
        # Every later nominal minute is retained, including the empty final
        # cutoff, which must tie forwarding.  This is a complete small family.
        for cutoff in range(minimum+1,16-lag):
            actions[f'timing_from_bin_{cutoff}']=first>=cutoff
        mats={}; rows=[]
        wide=ev[['quarter','first_bin','persistent']].copy()
        for a,blocked in actions.items():
            bt=blocked&trans;bp=blocked&~trans
            tt,pp=int(bt.sum()),int(bp.sum())
            row={**c,'arm':a,'n':n,'events':len(ev),'transient':nt,
                'open_transient':at,'open_persistent':ap,'blocked_transient':tt,
                'blocked_persistent':pp,'delivered_transient':nt-tt,
                'incremental_equal_weight_loss':pp-tt,
                'break_even_F_over_M':pp/tt if tt else np.nan,
                'loss_per1000':1000*(nt-tt+pp)/n,
                'action_type':'fitted' if a in ARMS[1:] else 'clock_only'}
            rows.append(row)
            if a in ARMS:
                r=prior.loc[prior.arm.eq(a)].iloc[0]
                for field in ('n','events','transient','blocked_transient','blocked_persistent','delivered_transient','incremental_equal_weight_loss'):
                    assert row[field]==r[field],(c,a,field)
                all_original_verified+=1
            day=(ix.normalize()-DAYS[0]).days.to_numpy()
            btday=np.bincount(day,weights=bt,minlength=len(DAYS)).astype(int)
            bpday=np.bincount(day,weights=bp,minlength=len(DAYS)).astype(int)
            mats[a]=np.column_stack([btday,bpday])
            dailies.append(pd.DataFrame({'date':DAYS,'blocked_transient':btday,'blocked_persistent':bpday}).assign(**c,arm=a))
            wide[a]=blocked.astype(int)
            if a in ARMS[1:] and at>0 and ap>0:
                disc=Fraction(tt,at)-Fraction(pp,ap)
                lower=Fraction(pp,tt) if tt>0 else None
                upper=Fraction(ap-pp,at-tt) if tt<at else None
                # Strict gain over both elementary actions is possible iff
                # the suppressed fraction is higher among transient events.
                possible=tt>0 and pp<ap and (tt==at or lower<upper)
                assert possible==(disc>0)
                diagnostics.append({**c,'arm':a,'open_transient':at,'open_persistent':ap,
                    'blocked_transient':tt,'blocked_persistent':pp,
                    'transient_suppression_rate':tt/at,'persistent_suppression_rate':pp/ap,
                    'discrimination_difference':float(disc),'difference_exact':str(disc),
                    'can_strictly_beat_both_elementary_actions':possible,
                    'ratio_lower':float(lower) if lower is not None else np.nan,
                    'lower_exact':str(lower) if lower is not None else 'undefined',
                    'ratio_upper':float(upper) if upper is not None else np.nan,
                    'upper_exact':str(upper) if upper is not None else 'infinity',
                    'cost_premium_over_timing_intercept':ap-pp,
                    'cost_premium_over_timing_slope':tt-at})
        individual.append(wide.assign(**c))
        frame=pd.DataFrame(rows);countrows.extend(rows)
        # Validate original envelope before adding any new comparator.
        orig_segments,_=envelope(frame.loc[frame.arm.isin(ARMS)])
        expected=old_f
        for k,v in c.items(): expected=expected.loc[expected[k].eq(v)]
        assert len(orig_segments)==len(expected)
        for actual,(_,ex) in zip(orig_segments,expected.iterrows()):
            for field in ('lower_exact','upper_exact','best_arms','blocked_transient','blocked_persistent'):
                assert str(actual[field])==str(ex[field]),(c,field,actual[field],ex[field])
        for family,arms in [('nine_actions',ARMS+['timing_only']),('all_suffix_actions',list(actions))]:
            f,b=envelope(frame.loc[frame.arm.isin(arms)])
            frows.extend([{**c,'family':family,'segment':j+1,**s} for j,s in enumerate(f)])
            brows.extend([{**c,'family':family,**s} for s in b])
            if family=='nine_actions':
                for month in range(1,11):
                    left=DAYS.month!=month
                    removed=frame.loc[frame.arm.isin(arms)].copy()
                    for j,r in removed.iterrows():
                        t,p=mats[r.arm][left].sum(axis=0)
                        removed.loc[j,['blocked_transient','blocked_persistent']]=[t,p]
                    f2,b2=envelope(removed)
                    loo.extend([{**c,'excluded_month':f'2026-{month:02d}','segment':j+1,**s} for j,s in enumerate(f2)])
                    loocount.extend([{**c,'excluded_month':f'2026-{month:02d}','arm':r.arm,
                                      'blocked_transient':int(r.blocked_transient),'blocked_persistent':int(r.blocked_persistent)}
                                     for r in removed.itertuples()])
    frames={'timing_baseline_counts.csv':pd.DataFrame(countrows),
        'timing_baseline_frontiers.csv':pd.DataFrame(frows),
        'timing_baseline_boundaries.csv':pd.DataFrame(brows),
        'timing_baseline_discrimination.csv':pd.DataFrame(diagnostics),
        'timing_baseline_leave_month_frontiers.csv':pd.DataFrame(loo),
        'timing_baseline_leave_month_counts.csv':pd.DataFrame(loocount),
        'timing_baseline_daily.csv.gz':pd.concat(dailies,ignore_index=True),
        'timing_baseline_individual.csv.gz':pd.concat(individual,ignore_index=True)}
    for name,f in frames.items():
        f.to_csv(out/name,index=False,compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
    inputs=[ref/'fixed_gates.csv',ref/'first_events.csv.gz',
        repo/'extensions/decision_timing/reference_valuation/valuation_frontier.csv']
    inputs += [repo/f'extensions/additional_comparators/product/{v}_predictions.csv.gz' for v in ('default','round_trip')]
    receipt=dict(status='PASS',contexts=56,original_action_rows_exact=all_original_verified,
        original_frontier_rows_exact=len(old_f),rows={name:len(f) for name,f in frames.items()},
        inputs_sha256={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        assumptions='Recorded fixed actions; positive persistent penalty; zero incremental costs; every threshold, clock, ordering and numerical variant retained; all suffix cutoffs reported.',
        scope='No new outcomes, no new fits, original numerical results preserved. Leave-month frontiers diagnose concentration and are not independent validation.')
    (out/'timing_baseline_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    print(frames['timing_baseline_frontiers.csv'].query('lag==0 and threshold==100 and variant=="default"').to_string(index=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repository',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();run(a.repository.resolve(),a.output.resolve())
