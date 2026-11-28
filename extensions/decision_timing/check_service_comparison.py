"""Independent direct-count and finite-action checks for the new comparison."""
from pathlib import Path
from fractions import Fraction
import itertools,json,hashlib
import numpy as np
import pandas as pd
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
EXT=args.repository.resolve()/'extensions/decision_timing'
OUT=args.output_dir.resolve();OUT.mkdir(parents=True,exist_ok=True)
scores=pd.read_csv(EXT/'reference_early_deadline/early_calculator_events.csv',float_precision='round_trip')
actions=pd.read_csv(EXT/'reference_service_menu/service_action_counts.csv',float_precision='round_trip')
checked=0
for row in actions.itertuples(index=False):
    sc=scores.loc[(scores.variant==row.variant)&(scores.learner==row.learner)]
    y=sc.persistent.to_numpy(bool)
    if row.policy=='raw':block=np.zeros(len(sc),bool)
    elif row.policy=='off':block=np.ones(len(sc),bool)
    else:
        deadline=int(row.policy[-2:] if row.policy.endswith('10') else row.policy[-1])
        block=sc.first_bin.to_numpy()>=deadline+(row.ordering=='event_first')
        if not row.policy.startswith('timing'):block &= sc['p_'+row.policy].to_numpy()<row.ratio/(row.ratio+1)
    bt=int((block&~y).sum());bp=int((block&y).sum())
    gain=row.ratio*bt-bp;best=max(0,row.ratio*1558-3634)
    assert (bt,bp)==(row.blocked_transient,row.blocked_persistent)
    assert gain==row.net_gain_over_forwarding
    assert gain-best==row.gain_over_service_elementary
    assert np.isclose(1000*(gain-best)/29003,row.gain_over_service_elementary_per1000,rtol=0,atol=2e-12)
    checked+=1
contrasts=pd.read_csv(EXT/'reference_service_menu/service_contrasts.csv',float_precision='round_trip')
gain_lookup={tuple(getattr(x,k) for k in ('variant','learner','ordering','ratio','policy')):x.net_gain_over_forwarding for x in actions.itertuples(index=False)}
for row in contrasts.itertuples(index=False):
    key=(row.variant,row.learner,row.ordering,row.ratio)
    delta=(gain_lookup[key+(row.policy_a,)]-gain_lookup[key+(row.policy_b,)])*1000/29003
    assert abs(delta-row.gain_a_minus_b_per1000)<2e-12
    assert row.simultaneous_lo<=row.gain_a_minus_b_per1000+1e-12<=row.simultaneous_hi+1e-12
    assert np.isclose(row.simultaneous_hi-row.gain_a_minus_b_per1000,row.simultaneous_critical*row.bootstrap_sd,rtol=1e-12,atol=1e-12)
curve=pd.read_csv(EXT/'reference_service_menu/service_score_curve.csv.gz',float_precision='round_trip')
summary=pd.read_csv(EXT/'reference_service_menu/service_score_curve_summary.csv',float_precision='round_trip')
contexts=['variant','learner','ordering','deadline','arm'];curve_checked=0;fraction_checks=0
for key,part in curve.groupby(contexts,sort=False):
    variant,learner,order,deadline,arm=key
    sc=scores.loc[(scores.variant==variant)&(scores.learner==learner)]
    eligible=sc.first_bin.to_numpy()>=deadline+(order=='event_first')
    prob=sc.loc[eligible,'p_'+arm+str(deadline)].to_numpy();y=sc.loc[eligible,'persistent'].to_numpy(bool)
    endpoint_max=0.
    for row in part.itertuples(index=False):
        lo=row.ratio_low;hi=row.ratio_high
        r=(lo+hi)/2 if np.isfinite(hi) else lo+max(1,abs(lo))
        cutoff=r/(r+1)
        block=prob<cutoff
        bt=int((block&~y).sum());bp=int((block&y).sum())
        if (bt,bp)!=(row.blocked_transient,row.blocked_persistent):
            # Exact arithmetic disambiguates nearly adjacent float breakpoints.
            flo=Fraction(lo);fhi=Fraction(hi) if np.isfinite(hi) else flo+max(1,abs(flo))
            rr=(flo+fhi)/2;block=np.array([Fraction(float(p))<rr/(rr+1) for p in prob]);bt=int((block&~y).sum());bp=int((block&y).sum());fraction_checks+=1
        assert (bt,bp)==(row.blocked_transient,row.blocked_persistent),(key,lo,hi,bt,bp,row)
        candidates=[lo]+([3634/1558] if lo<3634/1558 and (not np.isfinite(hi) or hi>3634/1558) else [])+([hi] if np.isfinite(hi) else [])
        values=[r*bt-bp-max(0,r*1558-3634) for r in candidates]
        mx=max(values);assert abs(mx-row.supremum_gain_over_raw_off)<2e-9
        endpoint_max=max(endpoint_max,mx);curve_checked+=1
    match=np.ones(len(summary),bool)
    for k,v in zip(contexts,key):match&=summary[k].eq(v).to_numpy()
    value=summary.loc[match].iloc[0]
    assert abs(endpoint_max-value.descriptive_supremum_gain)<2e-9
    assert abs(1000*endpoint_max/29003-value.descriptive_supremum_per1000)<1e-11

# An independent finite-action exhaustive check of the attainable bound,
# including zero penalties and nonzero costs for both competing actions.
theorem_checks=0
for nt,np_,at,ap in itertools.product(range(4),repeat=4):
    if at>nt or ap>np_:continue
    for ct,cp,coff,cj in itertools.product((0,Fraction(1,3),1,4,20),(0,1),(0,Fraction(7,10)),(0,Fraction(6,5))):
        baseline=max(0,ct*nt-cp*np_-coff)
        attained=max(ct*bt-cp*bp-cj-baseline for bt in range(at+1) for bp in range(ap+1))
        bound=min(ct*at,cp*np_-ct*(nt-at)+coff)-cj
        assert attained==bound
        theorem_checks+=1
bounds=pd.read_csv(EXT/'reference_service_calendar/service_calendar_bounds.csv')
for x in bounds.itertuples(index=False):
    assert (x.witness_persistent,x.witness_early_transient)==(x.maximum_persistent,x.minimum_early_transient)
    assert Fraction(x.maximum_persistent,x.minimum_early_transient)==Fraction(x.exact_exclusion_ratio)
receipt={'status':'PASS','direct_action_count_checks':checked,'contrast_point_and_interval_identity_checks':len(contrasts),'direct_curve_segment_checks':curve_checked,'curve_context_maximum_checks':len(summary),'near_breakpoint_exact_arithmetic_checks':fraction_checks,'exhaustive_fixed_history_bound_cases':theorem_checks,'joint_attainment_rows':len(bounds),'scope':'Saved probabilities and observed-history conditional choices; no claims about unobserved future performance.'}
(OUT/'independent_service_checks.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
